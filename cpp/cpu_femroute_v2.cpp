/*
 * cpu_femroute_v2.cpp - Multi-Architecture OpenMP CPU Reference & Verifier for FEMRoute (FEM1/FEM2)
 *
 * Uses the exact same FEM2 binary loader, multi-architecture is_accessible() rules
 * (UltraScale VCU108, UltraScale+ 1-SLR ZCU106 & Multi-SLR Laguna Alveo U50/U280, Versal V80),
 * Laguna-column A* heuristic adjust_slr_delta(), exact topological STA, mean-field FEM sweep,
 * and discrete residual polish as cuda/gpu_femroute.cu.
 *
 * Build:
 *   g++ -O3 -std=c++17 -fopenmp -march=native cpu_femroute_v2.cpp -o cpu_femroute_v2
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <queue>
#include <unordered_map>
#include <vector>

static double now_s() {
    using clk = std::chrono::steady_clock;
    static auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

static constexpr int POOL_MAX = 6;

struct Params {
    int rounds = 28;
    int batchDiv = 16;
    int minBatch = 1024;
    int maxBatch = 16384;
    float T0 = 0.4f;
    float Tend = 0.01f;
    float damping = 0.75f;
    float lambda0 = 0.5f;
    float lambdaGrow = 1.65f;
    float lambdaMax = 20000.0f;
    float congCap = 35.0f;
    float eta = 1.0f;
    float muMax = 12.0f;
    float dlyBoost = 1.5f;
    float congPower = 1.25f;
    float wBaseFloor = 0.02f;
    float priceTh = 0.25f;
    float lazyRatio = 0.15f;
    float wlWeight = 0.8f;
    float timingWeight = 0.35f;
    float shareExp = 2.0f;
    float critExp = 3.0f;
    float maxCrit = 0.99f;
    float critRerouteMin = 0.85f;
    float critReroutePct = 3.0f;
    int critTemp = 1;
    int mixture = 1;
    int critFirst = 1;
    int useBias = 1;
    int preSweeps = 1;
};

struct Problem {
    int N, E, C, M, A, V, TE, CTE;
    float timingReqPs;
    int superSrcId, superSnkId;
    int32_t archFlags = 0, maxColX = 0, sllLength = 60;
    std::vector<int32_t> nextLagunaCol, prevLagunaCol;

    std::vector<int32_t> rowPtr, colIdx;
    std::vector<float> baseCost, delay;
    std::vector<int16_t> endX, endY, begX, begY, length;
    std::vector<int32_t> tileAddr;
    std::vector<uint8_t> nodeType, nodeFlags;
    std::vector<int32_t> ownerNet;
    std::vector<int8_t>  nodeSLR;
    std::vector<int16_t> nodeTileX, nodeTileY;

    std::vector<float> netXCenter, netYCenter;
    std::vector<int32_t> netFanout, netDoubleHpwl;

    std::vector<int32_t> connNet, connSrc, connSink, connAltStart, connAltCount;
    std::vector<int16_t> bbXMin, bbXMax, bbYMin, bbYMax;
    std::vector<int32_t> connAltSinks;
    std::vector<int8_t>  connSLRFlags;

    std::vector<int32_t> teSrc, teDst, teConn;
    std::vector<float> teFixedDelay;
    std::vector<int32_t> connTEStart, connTECount, connTEList;
    std::vector<int32_t> tvOutPtr, tvOutEdge;

    bool isVersal() const { return (archFlags & 1) != 0; }
    bool isMultiSLR() const { return (archFlags & 2) != 0; }
    bool isTimingDriven() const { return (V > 0); }

    void load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) { perror(path); exit(1); }
        auto rd = [&](void* ptr, size_t sz, size_t cnt) {
            if (cnt > 0 && fread(ptr, sz, cnt, f) != cnt) {
                fprintf(stderr, "Unexpected EOF reading %s\n", path);
                exit(1);
            }
        };
        int32_t magic;
        rd(&magic, 4, 1);
        if (magic != 0x46454D31 && magic != 0x46454D32) { fprintf(stderr, "Bad magic 0x%x\n", magic); exit(1); }
        bool isV2 = (magic == 0x46454D32);
        rd(&N, 4, 1); rd(&E, 4, 1); rd(&C, 4, 1); rd(&M, 4, 1); rd(&A, 4, 1);
        rd(&V, 4, 1); rd(&TE, 4, 1); rd(&CTE, 4, 1);
        rd(&timingReqPs, 4, 1); rd(&superSrcId, 4, 1); rd(&superSnkId, 4, 1);
        if (isV2) {
            rd(&archFlags, 4, 1); rd(&maxColX, 4, 1); rd(&sllLength, 4, 1);
            nextLagunaCol.resize(maxColX); prevLagunaCol.resize(maxColX);
            if (maxColX > 0) {
                rd(nextLagunaCol.data(), 4, maxColX);
                rd(prevLagunaCol.data(), 4, maxColX);
            }
        } else {
            archFlags = (V > 0) ? 4 : 0; maxColX = 0; sllLength = 60;
        }
        rowPtr.resize(N + 1); colIdx.resize(E);
        baseCost.resize(N); delay.resize(N);
        endX.resize(N); endY.resize(N); begX.resize(N); begY.resize(N); length.resize(N);
        tileAddr.resize(N); nodeType.resize(N); nodeFlags.resize(N); ownerNet.resize(N);
        rd(rowPtr.data(), 4, N + 1); rd(colIdx.data(), 4, E);
        rd(baseCost.data(), 4, N); rd(delay.data(), 4, N);
        rd(endX.data(), 2, N); rd(endY.data(), 2, N);
        rd(begX.data(), 2, N); rd(begY.data(), 2, N); rd(length.data(), 2, N);
        rd(tileAddr.data(), 4, N);
        rd(nodeType.data(), 1, N); rd(nodeFlags.data(), 1, N); rd(ownerNet.data(), 4, N);

        netXCenter.resize(M); netYCenter.resize(M);
        netFanout.resize(M); netDoubleHpwl.resize(M);
        rd(netXCenter.data(), 4, M); rd(netYCenter.data(), 4, M);
        rd(netFanout.data(), 4, M); rd(netDoubleHpwl.data(), 4, M);

        connNet.resize(C); connSrc.resize(C); connSink.resize(C);
        connAltStart.resize(C); connAltCount.resize(C);
        bbXMin.resize(C); bbXMax.resize(C); bbYMin.resize(C); bbYMax.resize(C);
        connAltSinks.resize(A);
        rd(connNet.data(), 4, C); rd(connSrc.data(), 4, C); rd(connSink.data(), 4, C);
        rd(connAltStart.data(), 4, C); rd(connAltCount.data(), 4, C);
        rd(bbXMin.data(), 2, C); rd(bbXMax.data(), 2, C);
        rd(bbYMin.data(), 2, C); rd(bbYMax.data(), 2, C);
        rd(connAltSinks.data(), 4, A);

        teSrc.resize(TE); teDst.resize(TE); teFixedDelay.resize(TE); teConn.resize(TE);
        connTEStart.resize(C); connTECount.resize(C); connTEList.resize(CTE);
        rd(teSrc.data(), 4, TE); rd(teDst.data(), 4, TE);
        rd(teFixedDelay.data(), 4, TE); rd(teConn.data(), 4, TE);
        rd(connTEStart.data(), 4, C); rd(connTECount.data(), 4, C);
        rd(connTEList.data(), 4, CTE);

        if (isV2) {
            nodeSLR.resize(N); nodeTileX.resize(N); nodeTileY.resize(N); connSLRFlags.resize(C);
            rd(nodeSLR.data(), 1, N); rd(nodeTileX.data(), 2, N);
            rd(nodeTileY.data(), 2, N); rd(connSLRFlags.data(), 1, C);
        } else {
            nodeSLR.assign(N, 0); nodeTileX = endX; nodeTileY = endY; connSLRFlags.assign(C, 0);
        }
        fclose(f);

        tvOutPtr.assign(V + 1, 0);
        for (int i = 0; i < TE; i++) tvOutPtr[teSrc[i] + 1]++;
        for (int i = 0; i < V; i++) tvOutPtr[i + 1] += tvOutPtr[i];
        tvOutEdge.resize(TE);
        std::vector<int32_t> cur = tvOutPtr;
        for (int i = 0; i < TE; i++) tvOutEdge[cur[teSrc[i]]++] = i;
    }
};

static inline bool is_local_type(uint8_t t) { return (t >= 1 && t <= 4) || (t >= 12 && t <= 15); }
static inline bool is_east_local_type(uint8_t t) { return (t == 2) || (t == 12) || (t == 13); }
static inline bool is_west_local_type(uint8_t t) { return (t == 3) || (t == 14) || (t == 15); }

static inline bool is_accessible_host(
    const Problem& P, int32_t ch, uint8_t parentType, int32_t grandParentTile,
    int32_t netId, int8_t connSLR, int8_t sinkSLR,
    uint8_t sinkType, int32_t sinkTile, int16_t sinkTileX, int16_t sinkTileY,
    int16_t sinkBegX, int16_t sinkBegY,
    int xMin, int xMax, int yMin, int yMax)
{
    int cx = P.endX[ch], cy = P.endY[ch];
    if (cx < xMin || cx > xMax || cy < yMin || cy > yMax) return false;
    uint8_t ct = P.nodeType[ch];
    uint8_t cfl = P.nodeFlags[ch];
    if (ct == 0 || ct == 9 || ct == 10 || ct == 11) {
        if (ct == 0) {
            if (is_local_type(parentType)) {
                if ((cfl & 4) == 0) return false;
                if (connSLR == 0 || P.nodeSLR[ch] == sinkSLR) return false;
            } else if (parentType == 9 && grandParentTile >= 0 && P.tileAddr[ch] == grandParentTile) {
                return false;
            }
        }
        return true;
    }
    if (ct >= 5 && ct <= 8) return ((cfl & 2) != 0) && (P.ownerNet[ch] == netId);
    if (connSLR != 0 && ct >= 12 && ct <= 15 && P.nodeSLR[ch] != sinkSLR) {
        bool north = (ct == 12 || ct == 14);
        bool south = (ct == 13 || ct == 15);
        return (north && connSLR > 0) || (south && connSLR < 0);
    }
    if (sinkType == 5 || sinkType == 2) {
        if (is_west_local_type(ct) || ct == 4) return false;
    } else if (sinkType == 6 || sinkType == 3) {
        if (is_east_local_type(ct) || ct == 4) return false;
    } else if (sinkType == 7) {
        if (P.isVersal()) {
            if (P.tileAddr[ch] == sinkTile) return (ct == 4);
            if ((cfl & 8) == 0) return false;
            return (P.nodeTileY[ch] == sinkTileY) && (std::abs((int)P.nodeTileX[ch] - (int)sinkTileX) <= 1);
        } else {
            return (P.tileAddr[ch] == sinkTile) && (ct == 1);
        }
    } else if (sinkType == 8) {
        return false;
    }
    if (P.tileAddr[ch] == sinkTile) return true;
    if (P.isVersal()) {
        uint8_t vTag = (cfl >> 4) & 3;
        if (vTag == 2) return (P.nodeTileY[ch] == sinkTileY) && (cx == sinkTileX);
        return false;
    }
    return (cx == sinkBegX) && (std::abs(cy - (int)sinkBegY) <= 1);
}

static inline void adjust_slr_delta(
    int& dx, int& dy, int16_t cx, int16_t sinkBegX, int8_t childSLR, int8_t sinkSLR,
    int16_t xMin, int16_t xMax, int32_t maxColX, int32_t sllLength,
    const int32_t* nextLagunaCol, const int32_t* prevLagunaCol)
{
    int dSLR = std::abs((int)sinkSLR - (int)childSLR);
    if (dSLR == 0 || maxColX <= 0) return;
    if (dSLR == 1) {
        int overY = dy - sllLength;
        if (overY < 0) dy = sllLength - overY;
    }
    int cxi = (cx < 0) ? 0 : ((cx >= maxColX) ? (maxColX - 1) : (int)cx);
    int nextCol = nextLagunaCol[cxi];
    int prevCol = prevLagunaCol[cxi];
    if (nextCol == prevCol) return;
    constexpr int INF = 1000000000;
    int dNext = INF, totNext = INF, dPrev = INF, totPrev = INF;
    if (nextCol < INF && nextCol < xMax) { dNext = std::abs(nextCol - (int)cx); totNext = dNext + std::abs((int)sinkBegX - nextCol); }
    if (prevCol > -INF && prevCol > xMin) { dPrev = std::abs(prevCol - (int)cx); totPrev = dPrev + std::abs((int)sinkBegX - prevCol); }
    if (dNext == dPrev) {
        int mn = std::min(totNext, totPrev);
        if (mn < INF) dx = mn;
    } else if (dNext < dPrev && totNext <= totPrev + 4) {
        if (totNext < INF) dx = totNext;
    } else if (dPrev < dNext && totPrev <= totNext + 4) {
        if (totPrev < INF) dx = totPrev;
    } else {
        int pick = std::min(totNext, totPrev);
        if (pick < INF) dx = pick;
    }
}

static inline uint32_t mix64_host(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return (uint32_t)k;
}

struct MeanFieldTable {
    uint32_t mask = 0;
    int32_t ep = 0;
    std::vector<uint64_t> key;
    std::vector<int32_t> slotEp, active;
    std::vector<float> L, S, Q;
    std::vector<float> sumQ, G, mu;
    std::vector<int32_t> occ;

    void init(int N, int C) {
        uint32_t cap = 1u << 21;
        uint32_t lim = 1u << 26;
        while (cap < (uint32_t)C * 24u && cap < lim) cap <<= 1;
        mask = cap - 1;
        key.assign(cap, 0); slotEp.assign(cap, 0);
        L.assign(cap, 0.0f); S.assign(cap, 0.0f); Q.assign(cap, 0.0f);
        active.reserve(cap / 4);
        sumQ.assign(N, 0.0f); G.assign(N, 0.0f); mu.assign(N, 0.0f); occ.assign(N, 0);
    }

    inline int32_t get_or_insert(int32_t netId, int32_t v) {
        uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
        uint32_t s = mix64_host(k) & mask;
        for (int step = 0; step < 64; step++) {
            if (slotEp[s] != ep) {
                slotEp[s] = ep; key[s] = k; L[s] = 0.0f; S[s] = 0.0f; Q[s] = 0.0f;
                active.push_back((int32_t)s);
                return (int32_t)s;
            }
            if (key[s] == k) return (int32_t)s;
            s = (s + 1) & mask;
        }
        return -1;
    }

    inline void lookup(int32_t netId, int32_t v, float& qiv, float& Siv) const {
        uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
        uint32_t s = mix64_host(k) & mask;
        for (int step = 0; step < 64; step++) {
            if (slotEp[s] != ep) { qiv = 0.0f; Siv = 0.0f; return; }
            if (key[s] == k) { qiv = Q[s]; Siv = S[s]; return; }
            s = (s + 1) & mask;
        }
        qiv = 0.0f; Siv = 0.0f;
    }
};

struct HostPool {
    int C;
    std::vector<int32_t> count, off, len;
    std::vector<float> delay, prob;
    std::vector<uint64_t> hash;
    std::vector<int32_t> arena;
    explicit HostPool(int C_) : C(C_), count(C_, 0), off(C_ * POOL_MAX, 0),
        len(C_ * POOL_MAX, 0), delay(C_ * POOL_MAX, 0.0f),
        prob(C_ * POOL_MAX, 0.0f), hash(C_ * POOL_MAX, 0) { arena.reserve((size_t)C_ * 64); }

    static uint64_t path_hash(const int32_t* p, int l) {
        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i < l; i++) { h ^= (uint64_t)(uint32_t)p[i]; h *= 1099511628211ULL; }
        return h;
    }

    bool add_path(int c, const int32_t* p, int l, float d, int appliedCol) {
        if (l <= 0) return false;
        uint64_t h = path_hash(p, l);
        int base = c * POOL_MAX, n = count[c];
        for (int k = 0; k < n; k++) {
            if (hash[base + k] == h && len[base + k] == l &&
                memcmp(&arena[off[base + k]], p, l * sizeof(int32_t)) == 0) return false;
        }
        int dstSlot;
        if (n < POOL_MAX) {
            dstSlot = n; count[c] = n + 1;
            prob[base + dstSlot] = (n == 0) ? 1.0f : 0.0f;
        } else {
            int drop = -1;
            for (int k = 0; k < n; k++) {
                if (k == appliedCol) continue;
                if (drop < 0 || prob[base + k] < prob[base + drop]) drop = k;
            }
            dstSlot = drop; prob[base + dstSlot] = 0.0f;
            float z = 0.0f;
            for (int k = 0; k < n; k++) z += prob[base + k];
            if (z > 0.0f) for (int k = 0; k < n; k++) prob[base + k] /= z;
            else for (int k = 0; k < n; k++) prob[base + k] = 1.0f / n;
        }
        int32_t newOff = (int32_t)arena.size();
        arena.insert(arena.end(), p, p + l);
        off[base + dstSlot] = newOff; len[base + dstSlot] = l;
        delay[base + dstSlot] = d; hash[base + dstSlot] = h;
        return true;
    }
};

struct CpuAStarScratch {
    std::vector<int32_t> vis, prev;
    std::vector<float> g;
    int32_t seq = 1;
    void init(int N) { if ((int)vis.size() < N) { vis.assign(N, 0); prev.assign(N, -1); g.assign(N, 0.0f); } }
};

static float run_sta(const Problem& P, const std::vector<float>& connDelay, const Params& par, std::vector<float>& crit) {
    if (P.V <= 0) { crit.assign(P.C, 0.0f); return 0.0f; }
    std::vector<float> arr(P.V, 0.0f), req(P.V, 1e9f);
    for (int u = 0; u < P.V; u++) {
        float au = arr[u];
        for (int p = P.tvOutPtr[u]; p < P.tvOutPtr[u + 1]; p++) {
            int e = P.tvOutEdge[p], ci = P.teConn[e];
            float cand = au + P.teFixedDelay[e] + (ci >= 0 ? connDelay[ci] : 0.0f);
            int v = P.teDst[e];
            if (cand > arr[v]) arr[v] = cand;
        }
    }
    float maxArr = arr[P.superSnkId];
    float normReq = std::max(maxArr, P.timingReqPs);
    if (normReq <= 1e-3f) { crit.assign(P.C, 0.0f); return 0.0f; }
    req[P.superSnkId] = normReq;
    for (int u = P.V - 1; u >= 0; u--) {
        float ru = req[u];
        for (int p = P.tvOutPtr[u]; p < P.tvOutPtr[u + 1]; p++) {
            int e = P.tvOutEdge[p], ci = P.teConn[e];
            float cand = req[P.teDst[e]] - (P.teFixedDelay[e] + (ci >= 0 ? connDelay[ci] : 0.0f));
            if (cand < ru) ru = cand;
        }
        req[u] = ru;
    }
    crit.assign(P.C, 0.0f);
    for (int c = 0; c < P.C; c++) {
        int s = P.connTEStart[c], cnt = P.connTECount[c];
        float maxC = 0.0f;
        for (int i = 0; i < cnt; i++) {
            int e = P.connTEList[s + i];
            float slack = req[P.teDst[e]] - arr[P.teSrc[e]] - (P.teFixedDelay[e] + connDelay[c]);
            float r = 1.0f - slack / normReq;
            if (r > 0.0f) { float cr = par.maxCrit * std::pow(r, par.critExp); if (cr > maxC) maxC = cr; }
        }
        crit[c] = maxC;
    }
    return maxArr;
}

static int price_conn_cpu(
    const Problem& P, const MeanFieldTable& mf, const HostPool& pool,
    int c, float crit, float lambda, float effCap, const Params& par,
    CpuAStarScratch& sc, std::vector<int32_t>& outPath, float& outDelay, int bbPad = 0)
{
    int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
    int altS = P.connAltStart[c], altC = P.connAltCount[c];
    bool hasAlt = altC > 0;
    int xMin = P.bbXMin[c] - bbPad, xMax = P.bbXMax[c] + bbPad;
    int yMin = P.bbYMin[c] - bbPad, yMax = P.bbYMax[c] + bbPad;
    uint8_t sinkType = P.nodeType[sink];
    int sinkTile = P.tileAddr[sink];
    int16_t sinkTileX = P.nodeTileX[sink], sinkTileY = P.nodeTileY[sink];
    int16_t sinkBegX = P.begX[sink], sinkBegY = P.begY[sink];
    int8_t connSLR = P.connSLRFlags[c], sinkSLR = P.nodeSLR[sink];

    float rawW = 1.0f - crit;
    float wBase = std::max(par.wBaseFloor, rawW);
    float wCong = std::pow(rawW, par.congPower);
    float effCong = wCong * (effCap > 0.0f ? std::min(effCap, lambda) : lambda);
    float shareW = std::pow(rawW, par.shareExp);
    float wl = wBase * (1.0f - par.wlWeight), estWl = wBase * par.wlWeight;
    float dlyW = par.dlyBoost * crit * (1.0f - par.timingWeight) * 0.01f;
    float estDlyW = par.dlyBoost * crit * par.timingWeight;
    int fo = P.netFanout[netId], dHpwl = P.netDoubleHpwl[netId];
    bool applyBias = (par.useBias != 0) && (fo > 1) && (dHpwl > 0);
    float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
    float netXC = P.netXCenter[netId], netYC = P.netYCenter[netId];

    auto isTgt = [&](int v) {
        if (v == sink) return true;
        for (int i = 0; i < altC; i++) if (P.connAltSinks[altS + i] == v) return true;
        return false;
    };
    auto connX = [&](int v) -> float {
        int n = pool.count[c], base = c * POOL_MAX;
        float x = 0.0f;
        for (int k = 0; k < n; k++) {
            float pk = pool.prob[base + k];
            if (pk <= 1e-6f) continue;
            int off = pool.off[base + k], len = pool.len[base + k];
            int uS = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) if (pool.arena[off + p] == v) { x += pk; break; }
        }
        return x;
    };

    sc.init(P.N);
    int32_t seq = ++sc.seq;
    if (seq >= 2000000000) { std::fill(sc.vis.begin(), sc.vis.end(), 0); seq = sc.seq = 1; }
    using QItem = std::pair<float, int>;
    std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
    sc.vis[src] = seq; sc.g[src] = 0.0f; sc.prev[src] = -1;
    pq.push({0.0f, src});
    int found = -1;
    while (!pq.empty()) {
        auto [f, u] = pq.top(); pq.pop();
        if (isTgt(u)) { found = u; break; }
        float uG = sc.g[u];
        bool lp = (P.nodeFlags[u] & 1) != 0;
        uint8_t uType = P.nodeType[u];
        int32_t gpTile = (sc.prev[u] >= 0) ? P.tileAddr[sc.prev[u]] : -1;
        for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
            int ch = P.colIdx[e];
            if (sc.vis[ch] == seq) continue;
            bool tgt = isTgt(ch);
            if (!tgt) {
                if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                        sinkType, sinkTile, sinkTileX, sinkTileY,
                                        sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
            }
            float sq = mf.sumQ[ch], base = P.baseCost[ch], hist = 1.0f + mf.mu[ch];
            float sBase = 1.0f, nodeCost;
            if (sq <= 1e-7f) {
                nodeCost = base * hist * wBase;
            } else {
                float qiv = 0.0f, Siv = 0.0f;
                mf.lookup(netId, ch, qiv, Siv);
                float o = std::max(0.0f, sq - qiv);
                if (fo > 1 && Siv > 1e-6f) {
                    float sOther = Siv - connX(ch);
                    if (sOther > 1e-6f) sBase = 1.0f / (1.0f + shareW * sOther);
                }
                nodeCost = base * hist * (wBase * sBase + effCong * sBase * o);
            }
            if (applyBias) {
                float dist = std::fabs((float)P.endX[ch] - netXC) + std::fabs((float)P.endY[ch] - netYC);
                nodeCost += std::min(biasCoeff * base * dist, nodeCost * 0.5f);
            }
            float pc = nodeCost + wl * P.length[ch] * sBase;
            float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
            float ng = uG + pc + dlyW * (P.delay[ch] + extra);
            int16_t hY = P.endY[ch];
            int8_t  hSLR = P.nodeSLR[ch];
            if (P.nodeType[ch] == 9 && connSLR != 0) {
                hY = (int16_t)(P.endY[u] + (connSLR > 0 ? P.sllLength : -P.sllLength));
                hSLR = (int8_t)(P.nodeSLR[u] + connSLR);
            }
            int dx = std::abs((int)P.endX[ch] - (int)sinkBegX), dy = std::abs((int)hY - (int)sinkBegY);
            if (connSLR != 0) {
                adjust_slr_delta(dx, dy, P.endX[ch], sinkBegX, hSLR, sinkSLR,
                                 (int16_t)xMin, (int16_t)xMax, P.maxColX, P.sllLength,
                                 P.nextLagunaCol.data(), P.prevLagunaCol.data());
            }
            float nf = ng + estWl * (dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy);
            sc.vis[ch] = seq; sc.g[ch] = ng; sc.prev[ch] = u;
            if (tgt && ((P.nodeType[ch] >= 5 && P.nodeType[ch] <= 8) || sq < 0.01f)) { found = ch; goto done_a; }
            pq.push({nf, ch});
        }
    }
done_a:
    if (found < 0) return 0;
    outPath.clear();
    for (int cur = found; cur >= 0; cur = sc.prev[cur]) outPath.push_back(cur);
    if (outPath.empty() || outPath.back() != src) return 0;
    float d = P.delay[outPath.back()];
    for (int i = (int)outPath.size() - 2; i >= 0; i--) {
        bool lp = (P.nodeFlags[outPath[i + 1]] & 1) != 0;
        bool lc = (P.nodeFlags[outPath[i]] & 1) != 0;
        d += P.delay[outPath[i]] + ((lp && lc) ? 45.0f : 0.0f);
    }
    outDelay = d;
    return (int)outPath.size();
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <graph.bin> <routes.bin> [opts]\n", argv[0]); return 1; }
    Params par;
    for (int i = 3; i < argc; i++) {
        auto parseI = [&](const char* pref, int& dst) { size_t l = strlen(pref); if (strncmp(argv[i], pref, l) == 0) dst = atoi(argv[i] + l); };
        auto parseF = [&](const char* pref, float& dst) { size_t l = strlen(pref); if (strncmp(argv[i], pref, l) == 0) dst = (float)atof(argv[i] + l); };
        parseI("--rounds=", par.rounds); parseF("--lambdaGrow=", par.lambdaGrow); parseF("--congPower=", par.congPower);
    }

    double t0 = now_s();
    Problem P; P.load(argv[1]);
    int crossSLR = 0;
    for (int c = 0; c < P.C; c++) if (P.connSLRFlags[c] != 0) crossSLR++;
    printf("CPU_FEMROUTE_V2 threads=%d N=%d E=%d C=%d M=%d V=%d archFlags=0x%x crossSLR=%d load_s=%.2f\n",
           omp_get_max_threads(), P.N, P.E, P.C, P.M, P.V, P.archFlags, crossSLR, now_s() - t0);

    std::vector<float> connDelay(P.C, 0.0f), crit(P.C, 0.0f);
    for (int c = 0; c < P.C; c++) {
        int s = P.connSrc[c], t = P.connSink[c];
        int dx = std::abs((int)P.endX[s] - (int)P.begX[t]);
        int dy = std::abs((int)P.endY[s] - (int)P.begY[t]);
        connDelay[c] = 113.0f + P.delay[s] + dx * 32.0f + dy * 16.0f;
    }
    float cpd = run_sta(P, connDelay, par, crit);

    MeanFieldTable mf; mf.init(P.N, P.C);
    HostPool pool(P.C);
    std::vector<int32_t> decodedCol(P.C, -1);

    auto rebuild_mf = [&]() {
        mf.ep++; mf.active.clear();
        std::fill(mf.sumQ.begin(), mf.sumQ.end(), 0.0f);
        std::fill(mf.G.begin(), mf.G.end(), 0.0f);
        for (int c = 0; c < P.C; c++) {
            int n = pool.count[c];
            if (n <= 0) continue;
            int base = c * POOL_MAX, netId = P.connNet[c], sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            std::unordered_map<int32_t, float> xMap;
            for (int k = 0; k < n; k++) {
                float pk = pool.prob[base + k];
                if (pk <= 1e-6f) continue;
                int off = pool.off[base + k], len = pool.len[base + k];
                int uS = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? 1 : 0;
                int uE = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) xMap[pool.arena[off + p]] += pk;
            }
            for (auto& [v, xv] : xMap) {
                float x = std::min(0.999999f, xv);
                int s = mf.get_or_insert(netId, v);
                if (s >= 0) { mf.L[s] += std::log(1.0f - x); mf.S[s] += x; }
            }
        }
        for (int32_t s : mf.active) {
            int32_t v = (int32_t)(mf.key[s] & 0xFFFFFFFFULL);
            float Lv = mf.L[s], q = 1.0f - std::exp(Lv);
            mf.Q[s] = q; mf.sumQ[v] += q; mf.G[v] += Lv;
        }
    };

    auto decode_and_mu = [&](bool updateMu, int& over, int& overNodes) {
        std::fill(mf.occ.begin(), mf.occ.end(), 0);
        int32_t savedEp = mf.ep;
        mf.ep = savedEp + 1; mf.active.clear();
        for (int c = 0; c < P.C; c++) {
            int n = pool.count[c], base = c * POOL_MAX;
            int best = -1; float bp = -1.0f;
            for (int k = 0; k < n; k++) if (pool.prob[base + k] > bp) { bp = pool.prob[base + k]; best = k; }
            decodedCol[c] = best;
            if (best < 0) continue;
            connDelay[c] = pool.delay[base + best];
            int netId = P.connNet[c], sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            int off = pool.off[base + best], len = pool.len[base + best];
            int uS = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) mf.get_or_insert(netId, pool.arena[off + p]);
        }
        for (int32_t s : mf.active) mf.occ[(int32_t)(mf.key[s] & 0xFFFFFFFFULL)]++;
        over = 0; overNodes = 0;
        for (int v = 0; v < P.N; v++) {
            int o = mf.occ[v] - 1;
            if (o > 0) { over += o; overNodes++; }
            if (updateMu && par.eta > 0.0f) {
                float viol = mf.sumQ[v] - 1.0f + std::exp(mf.G[v]);
                if (viol > 1e-4f) mf.mu[v] = std::min(par.muMax, mf.mu[v] + par.eta * viol);
            }
        }
        rebuild_mf();
    };

    int nThr = omp_get_max_threads();
    std::vector<CpuAStarScratch> scs(nThr);

    auto price_batch = [&](const std::vector<int32_t>& conns, float lambda, float effCap) {
        if (conns.empty()) return;
        std::vector<std::vector<int32_t>> paths(conns.size());
        std::vector<float> dlys(conns.size(), 0.0f);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < (int)conns.size(); i++) {
            int tid = omp_get_thread_num(), c = conns[i];
            int ok = price_conn_cpu(P, mf, pool, c, crit[c], lambda, effCap, par, scs[tid], paths[i], dlys[i], 0);
            if (!ok) price_conn_cpu(P, mf, pool, c, crit[c], lambda, effCap, par, scs[tid], paths[i], dlys[i], 8);
        }
        for (int i = 0; i < (int)conns.size(); i++) {
            if (!paths[i].empty()) pool.add_path(conns[i], paths[i].data(), (int)paths[i].size(), dlys[i], decodedCol[conns[i]]);
        }
    };

    auto sweep_gs = [&](const std::vector<int32_t>& list, int s, int e, float T, float lambda, float effCap, int nSub) {
        int len = e - s; if (len <= 0) return;
        int chunk = std::max(16, (len + nSub - 1) / std::max(1, nSub));
        for (int p = s; p < e; p += chunk) {
            int clen = std::min(chunk, e - p);
            #pragma omp parallel for schedule(static)
            for (int idx = 0; idx < clen; idx++) {
                int c = list[p + idx], n = pool.count[c];
                if (n <= 1) continue;
                int base = c * POOL_MAX, netId = P.connNet[c], sink = P.connSink[c];
                bool hasAlt = P.connAltCount[c] > 0;
                float cr = crit[c], rawW = 1.0f - cr;
                float wBase = std::max(par.wBaseFloor, rawW);
                float wCong = std::pow(rawW, par.congPower);
                float effCong = wCong * (effCap > 0.0f ? std::min(effCap, lambda) : lambda);
                float shareW = std::pow(rawW, par.shareExp);
                float wl = wBase * (1.0f - par.wlWeight);
                float dlyW = par.dlyBoost * cr * (1.0f - par.timingWeight) * 0.01f;
                int fo = P.netFanout[netId], dHpwl = P.netDoubleHpwl[netId];
                bool applyBias = (par.useBias != 0) && (fo > 1) && (dHpwl > 0);
                float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
                float netXC = P.netXCenter[netId], netYC = P.netYCenter[netId];

                float gCost[POOL_MAX], minG = 1e30f;
                for (int k = 0; k < n; k++) {
                    int off = pool.off[base + k], plen = pool.len[base + k];
                    int uS = (plen >= 2 && pool.arena[off] == sink && !hasAlt) ? 1 : 0;
                    int uE = (plen >= 2 && pool.arena[off] == sink && !hasAlt) ? (plen - 1) : plen;
                    float sumC = 0.0f;
                    for (int q = uS; q < uE; q++) {
                        int v = pool.arena[off + q];
                        float sq = mf.sumQ[v], bc = P.baseCost[v], hist = 1.0f + mf.mu[v], sBase = 1.0f, nc;
                        if (sq <= 1e-7f) { nc = bc * hist * wBase; }
                        else {
                            float qiv = 0.0f, Siv = 0.0f; mf.lookup(netId, v, qiv, Siv);
                            float o = std::max(0.0f, sq - qiv);
                            if (fo > 1 && Siv > 1e-6f) {
                                float xv = 0.0f;
                                for (int kk = 0; kk < n; kk++) {
                                    float pkk = pool.prob[base + kk]; if (pkk <= 1e-6f) continue;
                                    int oo = pool.off[base + kk], ll = pool.len[base + kk];
                                    int uuS = (ll >= 2 && pool.arena[oo] == sink && !hasAlt) ? 1 : 0;
                                    int uuE = (ll >= 2 && pool.arena[oo] == sink && !hasAlt) ? (ll - 1) : ll;
                                    for (int qq = uuS; qq < uuE; qq++) if (pool.arena[oo + qq] == v) { xv += pkk; break; }
                                }
                                float sOther = Siv - xv;
                                if (sOther > 1e-6f) sBase = 1.0f / (1.0f + shareW * sOther);
                            }
                            nc = bc * hist * (wBase * sBase + effCong * sBase * o);
                        }
                        if (applyBias) {
                            float dist = std::fabs((float)P.endX[v] - netXC) + std::fabs((float)P.endY[v] - netYC);
                            nc += std::min(biasCoeff * bc * dist, nc * 0.5f);
                        }
                        sumC += nc + wl * P.length[v] * sBase;
                    }
                    gCost[k] = sumC + dlyW * pool.delay[base + k];
                    if (gCost[k] < minG) minG = gCost[k];
                }
                float effT = par.critTemp ? std::max(0.002f, T * (1.0f - 0.7f * cr)) : T;
                float ex[POOL_MAX], z = 0.0f;
                for (int k = 0; k < n; k++) { ex[k] = std::exp(std::max(-60.0f, -(gCost[k] - minG) / effT)); z += ex[k]; }
                float z2 = 0.0f;
                for (int k = 0; k < n; k++) {
                    float target = ex[k] / z;
                    float np = (1.0f - par.damping) * pool.prob[base + k] + par.damping * target;
                    pool.prob[base + k] = np; z2 += np;
                }
                if (z2 > 0.0f) for (int k = 0; k < n; k++) pool.prob[base + k] /= z2;
            }
            rebuild_mf();
        }
    };

    double tSolve0 = now_s();
    std::vector<int32_t> allConns(P.C); std::iota(allConns.begin(), allConns.end(), 0);
    price_batch(allConns, 0.0f, par.congCap);
    rebuild_mf();
    int over = 0, overNodes = 0;
    decode_and_mu(false, over, overNodes);
    cpd = run_sta(P, connDelay, par, crit);
    int unrouted0 = 0; for (int c = 0; c < P.C; c++) if (pool.count[c] == 0) unrouted0++;
    printf("CPU_FEM round=0 over=%d overNodes=%d unrouted=%d cpd=%.0f time=%.2fs\n",
           over, overNodes, unrouted0, cpd, now_s() - tSolve0);

    float lambda = par.lambda0; int bestOver = over, stall = 0;
    std::vector<int32_t> activeList, batchPriceList;
    std::vector<uint8_t> isActive(P.C), needsPrice(P.C);
    for (int r = 1; r <= par.rounds && over > 0; r++) {
        float frac = par.rounds == 1 ? 1.0f : (float)(r - 1) / (float)(par.rounds - 1);
        float T = par.T0 * std::pow(par.Tend / par.T0, frac);
        activeList.clear();
        for (int c = 0; c < P.C; c++) {
            int n = pool.count[c], b = decodedCol[c];
            if (n <= 0 || b < 0) { isActive[c] = needsPrice[c] = 1; activeList.push_back(c); continue; }
            int base = c * POOL_MAX, netId = P.connNet[c], sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0, cong = false;
            int off = pool.off[base + b], len = pool.len[base + b];
            int uS = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && pool.arena[off] == sink && !hasAlt) ? (len - 1) : len;
            float curConf = 0.0f;
            for (int p = uS; p < uE; p++) {
                int v = pool.arena[off + p];
                if (mf.occ[v] > 1) cong = true;
                if (mf.sumQ[v] > 1e-7f) { float q, S; mf.lookup(netId, v, q, S); curConf += std::max(0.0f, mf.sumQ[v] - q); }
            }
            bool act = cong || (n > 1 && pool.prob[base + b] < 0.995f) || (curConf > par.priceTh * 0.5f);
            isActive[c] = act ? 1 : 0;
            needsPrice[c] = (cong || curConf > par.priceTh) ? 1 : 0;
            if (act) activeList.push_back(c);
        }
        if (par.critFirst && activeList.size() > 1)
            std::sort(activeList.begin(), activeList.end(), [&](int a, int b) { return crit[a] > crit[b]; });
        float effCap = (overNodes > 500) ? par.congCap : (overNodes > 50 ? 250.0f : 20000.0f);
        int totAct = (int)activeList.size();
        int bSize = std::max(par.minBatch, std::min(par.maxBatch, (totAct + par.batchDiv - 1) / std::max(1, par.batchDiv)));
        int nSub = (totAct <= 1024) ? 4 : ((totAct <= 8192) ? 2 : 1);
        for (int s = 0; s < totAct; s += bSize) {
            int e = std::min(totAct, s + bSize);
            batchPriceList.clear();
            for (int i = s; i < e; i++) if (needsPrice[activeList[i]]) batchPriceList.push_back(activeList[i]);
            price_batch(batchPriceList, lambda, effCap);
            sweep_gs(activeList, s, e, T, lambda, effCap, nSub);
        }
        decode_and_mu(true, over, overNodes);
        if (over == 0 || over >= 200 || r % 3 == 0) cpd = run_sta(P, connDelay, par, crit);
        printf("CPU_FEM round=%d T=%.4f lambda=%.2f over=%d overNodes=%d active=%d cpd=%.0f time=%.2fs\n",
               r, T, lambda, over, overNodes, totAct, cpd, now_s() - tSolve0);
        fflush(stdout);
        if (over == 0) break;
        int earlyOver = std::min(300, std::max(5, P.C / 1000));
        if (r >= 15 && over <= earlyOver && stall >= 2) break;
        if (over < bestOver * 0.97f) { bestOver = over; stall = 0; lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow); }
        else { stall++; lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow * (1.0f + 0.25f * stall)); }
    }

    std::vector<std::vector<int32_t>> finalPaths(P.C);
    for (int c = 0; c < P.C; c++) {
        int b = decodedCol[c];
        if (b >= 0 && b < pool.count[c]) {
            int off = pool.off[c * POOL_MAX + b], len = pool.len[c * POOL_MAX + b];
            finalPaths[c].assign(&pool.arena[off], &pool.arena[off + len]);
        }
    }

    // Discrete residual polish if 0 < over <= 2000
    if (over > 0 && over <= 2000) {
        double tp0 = now_s(); int femOver = over;
        std::vector<int32_t> dOcc(P.N, 0);
        std::unordered_map<uint64_t, int32_t> netNodeCnt; netNodeCnt.reserve((size_t)P.C * 12);
        auto add_occ = [&](int c, int delta) {
            const auto& path = finalPaths[c]; int len = (int)path.size(); if (len <= 0) return;
            int netId = P.connNet[c], sink = P.connSink[c]; bool hasAlt = P.connAltCount[c] > 0;
            int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) {
                uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)path[p];
                int& cnt = netNodeCnt[k];
                if (delta > 0) { if (cnt == 0) dOcc[path[p]]++; cnt++; }
                else { cnt--; if (cnt == 0) { dOcc[path[p]]--; netNodeCnt.erase(k); } }
            }
        };
        for (int c = 0; c < P.C; c++) add_occ(c, +1);
        std::vector<uint8_t> touched(P.C, 0);
        CpuAStarScratch polSc; polSc.init(P.N);
        float pPres = 128.0f; int curOver = femOver, bestPolOver = femOver, polStall = 0;
        std::vector<std::vector<int32_t>> bestPaths = finalPaths;
        for (int pit = 1; pit <= 20 && curOver > 0 && (now_s() - tp0) < 15.0; pit++) {
            std::vector<int> cong;
            for (int c = 0; c < P.C; c++) {
                const auto& path = finalPaths[c]; int len = (int)path.size(), sink = P.connSink[c];
                bool hasAlt = P.connAltCount[c] > 0;
                int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
                int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) if (dOcc[path[p]] > 1) { cong.push_back(c); break; }
            }
            if (cong.empty()) { curOver = 0; break; }
            std::sort(cong.begin(), cong.end(), [&](int a, int b) { return crit[a] > crit[b]; });
            int bbPad = (pit >= 5) ? std::min(6, (pit - 4) * 2) : 0;
            for (int c : cong) {
                add_occ(c, -1);
                int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
                int altS = P.connAltStart[c], altC = P.connAltCount[c];
                int xMin = P.bbXMin[c] - bbPad, xMax = P.bbXMax[c] + bbPad;
                int yMin = P.bbYMin[c] - bbPad, yMax = P.bbYMax[c] + bbPad;
                uint8_t sinkType = P.nodeType[sink]; int sinkTile = P.tileAddr[sink];
                int16_t sinkTileX = P.nodeTileX[sink], sinkTileY = P.nodeTileY[sink];
                int16_t sinkBegX = P.begX[sink], sinkBegY = P.begY[sink];
                int8_t connSLR = P.connSLRFlags[c], sinkSLR = P.nodeSLR[sink];
                float cr = crit[c], rawW = 1.0f - cr, wBase = std::max(par.wBaseFloor, rawW);
                float effC = std::pow(rawW, par.congPower) * ((cr > 0.85f) ? std::min(pPres, 600.0f) : pPres);
                float shareW = std::pow(rawW, par.shareExp), wl = wBase * (1.0f - par.wlWeight), estWl = wBase * par.wlWeight;
                float dlyW = par.dlyBoost * cr * (1.0f - par.timingWeight) * 0.01f, estDlyW = par.dlyBoost * cr * par.timingWeight;
                int fo = P.netFanout[netId], dHpwl = P.netDoubleHpwl[netId];
                bool applyBias = (par.useBias != 0) && (fo > 1) && (dHpwl > 0);
                float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
                float netXC = P.netXCenter[netId], netYC = P.netYCenter[netId];
                auto isTgt = [&](int v) {
                    if (v == sink) return true;
                    for (int i = 0; i < altC; i++) if (P.connAltSinks[altS + i] == v) return true;
                    return false;
                };
                int32_t seq = ++polSc.seq;
                if (seq >= 2000000000) { std::fill(polSc.vis.begin(), polSc.vis.end(), 0); seq = polSc.seq = 1; }
                using QItem = std::pair<float, int>;
                std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
                polSc.vis[src] = seq; polSc.g[src] = 0.0f; polSc.prev[src] = -1; pq.push({0.0f, src});
                int found = -1, pops = 0;
                while (!pq.empty() && pops < 150000) {
                    auto [f, u] = pq.top(); pq.pop(); pops++;
                    if (isTgt(u)) { found = u; break; }
                    float uG = polSc.g[u]; bool lp = (P.nodeFlags[u] & 1) != 0;
                    uint8_t uType = P.nodeType[u]; int32_t gpTile = (polSc.prev[u] >= 0) ? P.tileAddr[polSc.prev[u]] : -1;
                    for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
                        int ch = P.colIdx[e]; if (polSc.vis[ch] == seq) continue;
                        bool tgt = isTgt(ch);
                        if (!tgt && !is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                            sinkType, sinkTile, sinkTileX, sinkTileY, sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
                        int occV = dOcc[ch]; float base = P.baseCost[ch], hist = 1.0f + mf.mu[ch], sBase = 1.0f, nc;
                        if (occV == 0) nc = base * hist * wBase;
                        else {
                            uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)ch;
                            auto it = netNodeCnt.find(k); int myC = (it != netNodeCnt.end()) ? it->second : 0;
                            float o = (float)(occV - (myC > 0 ? 1 : 0));
                            if (fo > 1 && myC > 0) sBase = 1.0f / (1.0f + shareW * (float)myC);
                            nc = base * hist * (wBase * sBase + effC * sBase * o);
                        }
                        if (applyBias) {
                            float dist = std::fabs((float)P.endX[ch] - netXC) + std::fabs((float)P.endY[ch] - netYC);
                            nc += std::min(biasCoeff * base * dist, nc * 0.5f);
                        }
                        float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
                        float ng = uG + nc + wl * P.length[ch] * sBase + dlyW * (P.delay[ch] + extra);
                        int16_t hY = P.endY[ch]; int8_t hSLR = P.nodeSLR[ch];
                        if (P.nodeType[ch] == 9 && connSLR != 0) {
                            hY = (int16_t)(P.endY[u] + (connSLR > 0 ? P.sllLength : -P.sllLength));
                            hSLR = (int8_t)(P.nodeSLR[u] + connSLR);
                        }
                        int dx = std::abs((int)P.endX[ch] - (int)sinkBegX), dy = std::abs((int)hY - (int)sinkBegY);
                        if (connSLR != 0) adjust_slr_delta(dx, dy, P.endX[ch], sinkBegX, hSLR, sinkSLR,
                            (int16_t)xMin, (int16_t)xMax, P.maxColX, P.sllLength, P.nextLagunaCol.data(), P.prevLagunaCol.data());
                        float nf = ng + estWl * (dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy);
                        polSc.vis[ch] = seq; polSc.g[ch] = ng; polSc.prev[ch] = u;
                        if (tgt && ((P.nodeType[ch] >= 5 && P.nodeType[ch] <= 8) || occV == 0)) { found = ch; goto done_p; }
                        pq.push({nf, ch});
                    }
                }
            done_p:
                if (found >= 0) {
                    std::vector<int32_t> np;
                    for (int cur = found; cur >= 0; cur = polSc.prev[cur]) np.push_back(cur);
                    if (!np.empty() && np.back() == src) { finalPaths[c] = std::move(np); touched[c] = 1; }
                }
                add_occ(c, +1);
            }
            curOver = 0;
            for (int v = 0; v < P.N; v++) if (dOcc[v] > 1) { curOver += dOcc[v] - 1; mf.mu[v] += (float)(dOcc[v] - 1); }
            pPres = std::min(8000.0f, pPres * 1.6f);
            if (curOver < bestPolOver) { bestPolOver = curOver; bestPaths = finalPaths; polStall = 0; }
            else if (++polStall >= 4) break;
        }
        if (curOver > bestPolOver) { finalPaths = std::move(bestPaths); curOver = bestPolOver; }
        int polCnt = 0; for (int c = 0; c < P.C; c++) if (touched[c]) polCnt++;
        printf("CPU_POLISH fem_over=%d final_over=%d polished=%d fem_kept=%.4f%% polish_s=%.2f total_solve_s=%.2f\n",
               femOver, curOver, polCnt, 100.0 * (P.C - polCnt) / std::max(1, P.C), now_s() - tp0, now_s() - tSolve0);
    }

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror(argv[2]); return 1; }
    std::vector<int32_t> routeOff(P.C + 1, 0), routeNodes;
    routeNodes.reserve((size_t)P.C * 20);
    for (int c = 0; c < P.C; c++) {
        routeOff[c] = (int32_t)routeNodes.size();
        routeNodes.insert(routeNodes.end(), finalPaths[c].begin(), finalPaths[c].end());
    }
    routeOff[P.C] = (int32_t)routeNodes.size();
    int32_t rmagic = 0x52544531, L = (int32_t)routeNodes.size();
    fwrite(&rmagic, 4, 1, fout); fwrite(&P.C, 4, 1, fout); fwrite(&L, 4, 1, fout);
    fwrite(routeOff.data(), 4, P.C + 1, fout); fwrite(routeNodes.data(), 4, L, fout);
    fclose(fout);
    printf("WROTE %s (C=%d L=%d) total_s=%.2f\n", argv[2], P.C, L, now_s() - t0);
    return 0;
}
