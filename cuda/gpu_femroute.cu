/*
 * gpu_femroute.cu - Warp-Cooperative Overlap-Tolerant CUDA GPU FEM FPGA Router
 *
 * Exploits FEM's key mathematical advantage over sequential PathFinder (RWRoute/CUFR):
 * pricing against the continuous mean field (sumQ, netL, mu) is 100% read-only,
 * enabling thousands of overlapping connections to be priced concurrently on GPU warps
 * (1 warp = 32 lanes cooperatively expanding all ~16-24 outgoing edges of each UltraScale+ RouteNode).
 *
 * Build on RTX 4090 (CUDA 12.x):
 *   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fopenmp gpu_femroute.cu -o gpu_femroute
 *
 * Usage:
 *   ./gpu_femroute <graph.bin> <routes.bin> [options]
 */
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <numeric>
#include <omp.h>
#include <queue>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static double now_s() {
    using clk = std::chrono::steady_clock;
    static auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

// ------------------------------------------------------------------ Config & Constants
static constexpr int POOL_MAX = 6;
// Hybrid Heterogeneous GPU+CPU Architecture:
// Tier-1 GPU: 1024 warps x 32768 hash x 16384 heap (~670 MB VRAM) -> 98.5%+ connections at 160k A*/s!
// Tier-2 CPU: Compact active-slot PCIe gather (~8 MB, <1 ms) + 32-thread Xeon OpenMP for rare >3500-pop tails!
static constexpr int T1_WARPS = 1024;
static constexpr int T1_HASH_BITS = 15;
static constexpr int T1_HASH_CAP  = 1 << T1_HASH_BITS;
static constexpr int T1_HEAP_CAP  = 16384;
static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int MAX_PATH_LEN = 384;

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
    int maxPop = 6000;   // Tier-1 fast GPU cap; rare >6000-pop tails handled via compact active-set gather + OpenMP!
};

// ------------------------------------------------------------------ Host Problem Data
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

    // Precomputed CSR of outgoing TimingEdges per vertex (for < 5ms exact topological STA)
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
            nextLagunaCol.resize(maxColX);
            prevLagunaCol.resize(maxColX);
            if (maxColX > 0) {
                rd(nextLagunaCol.data(), 4, maxColX);
                rd(prevLagunaCol.data(), 4, maxColX);
            }
        } else {
            archFlags = (V > 0) ? 4 : 0;
            maxColX = 0; sllLength = 60;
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
            rd(nodeSLR.data(), 1, N);
            rd(nodeTileX.data(), 2, N);
            rd(nodeTileY.data(), 2, N);
            rd(connSLRFlags.data(), 1, C);
        } else {
            nodeSLR.assign(N, 0);
            nodeTileX = endX;
            nodeTileY = endY;
            connSLRFlags.assign(C, 0);
        }
        fclose(f);

        // Build vertex outgoing CSR for fast topological STA
        tvOutPtr.assign(V + 1, 0);
        for (int i = 0; i < TE; i++) tvOutPtr[teSrc[i] + 1]++;
        for (int i = 0; i < V; i++) tvOutPtr[i + 1] += tvOutPtr[i];
        tvOutEdge.resize(TE);
        std::vector<int32_t> cur = tvOutPtr;
        for (int i = 0; i < TE; i++) tvOutEdge[cur[teSrc[i]]++] = i;
    }
};

// ------------------------------------------------------------------ Device Pointers Bundle
struct DevGraph {
    int N, E, C, M;
    int32_t archFlags, maxColX, sllLength;
    int32_t *nextLagunaCol, *prevLagunaCol;
    int32_t *rowPtr, *colIdx;
    float *baseCost, *delay;
    int16_t *endX, *endY, *begX, *begY, *length;
    int32_t *tileAddr;
    uint8_t *nodeType, *nodeFlags;
    int32_t *ownerNet;
    int8_t  *nodeSLR;
    int16_t *nodeTileX, *nodeTileY;

    float *netXCenter, *netYCenter;
    int32_t *netFanout, *netDoubleHpwl;

    int32_t *connNet, *connSrc, *connSink, *connAltStart, *connAltCount;
    int16_t *bbXMin, *bbXMax, *bbYMin, *bbYMax;
    int32_t *connAltSinks;
    int8_t  *connSLRFlags;

    // Dynamic mean-field & dual state
    float *sumQ;      // [N] sum_{i} q_{iv}
    float *G;         // [N] sum_{i} L_{iv}
    float *mu;        // [N] augmented Lagrangian dual multiplier
    float *crit;      // [C] connection criticality
    int32_t *occ;     // [N] decoded net occupancy

    // Global Net-Node open-addressing hash table (stores L_iv, S_iv, q_iv for active (net,node) pairs)
    uint32_t htMask;
    uint64_t *htKey;  // ((uint64_t)net << 32) | node, 0xFFFFFFFFFFFFFFFFULL = empty
    int32_t  *htEp;   // epoch stamp (eliminates slow memset!)
    float    *htL;    // sum_{c in net} log(1 - x_cv)
    float    *htS;    // sum_{c in net} x_cv
    float    *htQ;    // 1 - exp(htL)
    int32_t  *htActiveList;
    int32_t  *htActiveCount;
    int32_t   htEpoch;
};

// ------------------------------------------------------------------ Device Helpers
__device__ __forceinline__ uint32_t mix64_to_32(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

__device__ __forceinline__ bool is_target_dev(
    int32_t node, int32_t sink, int32_t altStart, int32_t altCount, const int32_t* altSinks)
{
    if (node == sink) return true;
    for (int i = 0; i < altCount; i++) {
        if (altSinks[altStart + i] == node) return true;
    }
    return false;
}

__host__ __device__ __forceinline__ bool is_local_type(uint8_t t) {
    return (t >= 1 && t <= 4) || (t >= 12 && t <= 15);
}
__host__ __device__ __forceinline__ bool is_east_local_type(uint8_t t) {
    return (t == 2) || (t == 12) || (t == 13);
}
__host__ __device__ __forceinline__ bool is_west_local_type(uint8_t t) {
    return (t == 3) || (t == 14) || (t == 15);
}

// Exact multi-architecture isAccessible matching RapidWright RouteNodeGraph.isAccessible()
// Supports UltraScale (VCU108), UltraScale+ 1-SLR (ZCU106) & Multi-SLR Laguna/SLL (Alveo U50/U280), and Versal (Alveo V80)!
__device__ __forceinline__ bool is_accessible_dev(
    const DevGraph& dg, int32_t child, uint8_t parentType, int32_t grandParentTile,
    int32_t netId, int8_t connSLR, int8_t sinkSLR,
    uint8_t sinkType, int32_t sinkTile, int16_t sinkTileX, int16_t sinkTileY,
    int16_t sinkBegX, int16_t sinkBegY,
    int16_t xMin, int16_t xMax, int16_t yMin, int16_t yMax)
{
    int16_t cx = dg.endX[child];
    int16_t cy = dg.endY[child];
    if (cx < xMin || cx > xMax || cy < yMin || cy > yMax) return false;

    uint8_t ct = dg.nodeType[child];
    uint8_t cfl = dg.nodeFlags[child];

    // Non-local types: 0=NON_LOCAL, 9=SUPER_LONG_LINE, 10=NL_NORTH_LAG, 11=NL_SOUTH_LAG
    if (ct == 0 || ct == 9 || ct == 10 || ct == 11) {
        if (ct == 0) {
            if (is_local_type(parentType)) {
                // LOCAL -> NON_LOCAL only valid entering Laguna for cross-SLR net not yet in sink SLR
                if ((cfl & 4) == 0) return false;
                if (connSLR == 0 || dg.nodeSLR[child] == sinkSLR) return false;
            } else if (parentType == 9 && grandParentTile >= 0 && dg.tileAddr[child] == grandParentTile) {
                // Bidirectional SLL U-turn guard (UBUMP -> RXD back to source tile)
                return false;
            }
        }
        return true;
    }

    // Exclusive sinks (5..8): only accessible if PINBOUNCE owned by same net
    if (ct >= 5 && ct <= 8) {
        return ((cfl & 2) != 0) && (dg.ownerNet[child] == netId);
    }

    // Local types (1..4, 12..15):
    // (b) Multi-SLR Laguna-servicing local node
    if (connSLR != 0 && ct >= 12 && ct <= 15 && dg.nodeSLR[child] != sinkSLR) {
        bool north = (ct == 12 || ct == 14);
        bool south = (ct == 13 || ct == 15);
        return (north && connSLR > 0) || (south && connSLR < 0);
    }

    // (c) Same side as sink
    if (sinkType == 5 || sinkType == 2) { // EXCL_EAST or LOCAL_EAST
        if (is_west_local_type(ct) || ct == 4) return false;
    } else if (sinkType == 6 || sinkType == 3) { // EXCL_WEST or LOCAL_WEST
        if (is_east_local_type(ct) || ct == 4) return false;
    } else if (sinkType == 7) { // EXCL_BOTH (CTRL)
        if ((dg.archFlags & 1) != 0) { // Versal CTRL sink rules
            if (dg.tileAddr[child] == sinkTile) return (ct == 4); // LOCAL_RESERVED in sink CLE_BC_CORE/INTF
            if ((cfl & 8) == 0) return false; // must be INT tile
            return (dg.nodeTileY[child] == sinkTileY) && (abs((int)dg.nodeTileX[child] - (int)sinkTileX) <= 1);
        } else {
            return (dg.tileAddr[child] == sinkTile) && (ct == 1);
        }
    } else if (sinkType == 8) { // EXCL_NON_LOCAL
        return false;
    }

    // (d) Inside sink tile
    if (dg.tileAddr[child] == sinkTile) return true;

    // Versal external local rules (RouteNodeGraph.java:1067-1104)
    if ((dg.archFlags & 1) != 0) {
        uint8_t vTag = (cfl >> 4) & 3;
        if (vTag == 2) { // NODE_{CLE,INTF}_{B,C}NODE reaching into sink tile
            return (dg.nodeTileY[child] == sinkTileY) && (cx == sinkTileX);
        }
        return false; // block external NODE_INODE (1) and non-target NODE_SLL_INPUT (3)
    }

    // (e) UltraScale / UltraScale+: same X, Y +/- 1
    return (cx == sinkBegX) && (abs((int)cy - (int)sinkBegY) <= 1);
}

// Multi-SLR Laguna-column A* lookahead matching RWRoute.java:2094-2162 (zero overhead when connSLR==0!)
__host__ __device__ __forceinline__ void adjust_slr_delta(
    int& dx, int& dy, int16_t cx, int16_t sinkBegX, int8_t childSLR, int8_t sinkSLR,
    int16_t xMin, int16_t xMax, int32_t maxColX, int32_t sllLength,
    const int32_t* nextLagunaCol, const int32_t* prevLagunaCol)
{
    int dSLR = abs((int)sinkSLR - (int)childSLR);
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
    if (nextCol < INF && nextCol < xMax) {
        dNext = abs(nextCol - (int)cx);
        totNext = dNext + abs((int)sinkBegX - nextCol);
    }
    if (prevCol > -INF && prevCol > xMin) {
        dPrev = abs(prevCol - (int)cx);
        totPrev = dPrev + abs((int)sinkBegX - prevCol);
    }
    if (dNext == dPrev) {
        int mn = (totNext < totPrev) ? totNext : totPrev;
        if (mn < INF) dx = mn;
    } else if (dNext < dPrev && totNext <= totPrev + 4) {
        if (totNext < INF) dx = totNext;
    } else if (dPrev < dNext && totPrev <= totNext + 4) {
        if (totPrev < INF) dx = totPrev;
    } else {
        int pick = (totNext < totPrev) ? totNext : totPrev;
        if (pick < INF) dx = pick;
    }
}

// Lookup (q_iv, S_iv) in global NetNodeTable (only called when sumQ[child] > 0!)
__device__ __forceinline__ void lookup_net_node(
    const DevGraph& dg, int32_t netId, int32_t node, float& qiv, float& Siv)
{
    uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)node;
    uint32_t slot = mix64_to_32(key) & dg.htMask;
    int32_t ep = dg.htEpoch;
    for (int step = 0; step < 32; step++) {
        if (dg.htEp[slot] != ep) { qiv = 0.0f; Siv = 0.0f; return; }
        if (dg.htKey[slot] == key) { qiv = dg.htQ[slot]; Siv = dg.htS[slot]; return; }
        slot = (slot + 1) & dg.htMask;
    }
    qiv = 0.0f; Siv = 0.0f;
}

// Compute exact connection-level probability x_cv = sum_{k: v in used(c,k)} p_{c,k}
__device__ __forceinline__ float lookup_conn_x(
    int32_t c, int32_t v, int32_t sink, bool hasAlt,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP)
{
    int n = poolCount[c];
    if (n <= 0) return 0.0f;
    int base = c * POOL_MAX;
    float x = 0.0f;
    for (int k = 0; k < n; k++) {
        float pk = poolP[base + k];
        if (pk <= 1e-6f) continue;
        int off = poolOff[base + k];
        int len = poolLen[base + k];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        for (int p = uStart; p < uEnd; p++) {
            if (poolArena[off + p] == v) { x += pk; break; }
        }
    }
    return x;
}

__device__ __forceinline__ float price_node_dev(
    const DevGraph& dg, int32_t v, int32_t c, int32_t netId, int32_t fo,
    int32_t sink, bool hasAlt,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP,
    float wBase, float effCong, float wl, float shareW,
    bool applyBias, float biasCoeff, float netXC, float netYC)
{
    float sq = dg.sumQ[v];
    float base = dg.baseCost[v];
    float hist = 1.0f + dg.mu[v];
    float nodeCost;
    float sBase = 1.0f;
    if (sq <= 1e-7f) {
        // 95%+ hot path: ZERO hash table probes!
        nodeCost = base * hist * wBase;
    } else {
        float qiv, Siv;
        lookup_net_node(dg, netId, v, qiv, Siv);
        float o = sq - qiv;
        if (o < 0.0f) o = 0.0f;
        if (fo > 1 && Siv > 1e-6f) {
            float xcv = lookup_conn_x(c, v, sink, hasAlt, poolCount, poolOff, poolLen, poolArena, poolP);
            float sOther = Siv - xcv;
            if (sOther > 1e-6f) sBase = 1.0f / (1.0f + shareW * sOther);
        }
        nodeCost = base * hist * (wBase * sBase + effCong * sBase * o);
    }
    if (applyBias) {
        float dist = fabsf((float)dg.endX[v] - netXC) + fabsf((float)dg.endY[v] - netYC);
        float bc = biasCoeff * base * dist;
        nodeCost += fminf(bc, nodeCost * 0.5f);
    }
    return nodeCost + wl * (float)dg.length[v] * sBase;
}

// ------------------------------------------------------------------ Warp Min-Heap Helpers (lane 0)
template<int T_HEAP_CAP>
__device__ __forceinline__ bool heap_push_dev(
    int32_t* hSlot, float* hF, int& hSize, int32_t slot, float f)
{
    if (hSize >= T_HEAP_CAP) return false;
    int i = hSize++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (hF[p] <= f) break;
        hSlot[i] = hSlot[p];
        hF[i] = hF[p];
        i = p;
    }
    hSlot[i] = slot;
    hF[i] = f;
    return true;
}

__device__ __forceinline__ int32_t heap_pop_dev(
    int32_t* hSlot, float* hF, int& hSize)
{
    int32_t res = hSlot[0];
    int n = --hSize;
    if (n > 0) {
        int32_t lastS = hSlot[n];
        float lastF = hF[n];
        int i = 0, half = n >> 1;
        while (i < half) {
            int c = (i << 1) + 1;
            int r = c + 1;
            if (r < n && hF[r] < hF[c]) c = r;
            if (lastF <= hF[c]) break;
            hSlot[i] = hSlot[c];
            hF[i] = hF[c];
            i = c;
        }
        hSlot[i] = lastS;
        hF[i] = lastF;
    }
    return res;
}

// Per-warp hash table lookup/insert (lane 0 only, zero sync needed!)
template<int T_HASH_BITS>
__device__ __forceinline__ int32_t warp_ht_insert(
    int32_t* wKey, int32_t* wSeq, int32_t seq, int32_t node, bool& isNew)
{
    constexpr uint32_t HMASK = (1u << T_HASH_BITS) - 1u;
    uint32_t h = ((uint32_t)node * 2654435761u) & HMASK;
    for (int step = 0; step < 256; step++) {
        uint32_t s = (h + step) & HMASK;
        if (wSeq[s] != seq) {
            wSeq[s] = seq;
            wKey[s] = node;
            isNew = true;
            return (int32_t)s;
        }
        if (wKey[s] == node) {
            isNew = false;
            return (int32_t)s;
        }
    }
    isNew = false;
    return -1; // hash full -> escalate to Tier 2
}

// ------------------------------------------------------------------ Kernel 1: Two-Tier Warp-Cooperative GPU A*
template<int T_NUM_WARPS, int T_HASH_BITS, int T_HEAP_CAP>
__global__ void gpu_price_warp_kernel(
    DevGraph dg,
    const int32_t* __restrict__ batchConns, int batchSize,
    int32_t* __restrict__ gNext,
    // Pool state (read-only for exact sOther = Siv - xcv)
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP,
    // Per-warp pre-allocated workspace
    int32_t* __restrict__ allWKey, int32_t* __restrict__ allWSeq,
    float*   __restrict__ allWG,   int32_t* __restrict__ allWPrev,
    int32_t* __restrict__ allHSlot, float*  __restrict__ allHF,
    int32_t* __restrict__ warpSeqArr,
    // Output paths [batchSize * MAX_PATH_LEN]
    int32_t* __restrict__ outPaths,
    int32_t* __restrict__ outLens,
    float*   __restrict__ outDelays,
    // Scalar params
    float lambda, float congCap, float dlyBoost, float congPower, float wBaseFloor,
    float wlWeight, float timingWeight, float shareExp, int useBias, int maxPop)
{
    constexpr int T_HASH_CAP = 1 << T_HASH_BITS;
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= T_NUM_WARPS) return;

    int32_t* wKey  = allWKey  + (size_t)warpId * T_HASH_CAP;
    int32_t* wSeq  = allWSeq  + (size_t)warpId * T_HASH_CAP;
    float*   wG    = allWG    + (size_t)warpId * T_HASH_CAP;
    int32_t* wPrev = allWPrev + (size_t)warpId * T_HASH_CAP;
    int32_t* hSlot = allHSlot + (size_t)warpId * T_HEAP_CAP;
    float*   hF    = allHF    + (size_t)warpId * T_HEAP_CAP;

    int32_t seq = warpSeqArr[warpId];
    const float oneMinusWl = 1.0f - wlWeight;
    const float oneMinusTm = 1.0f - timingWeight;

    while (true) {
        int bIdx = 0;
        if (lane == 0) bIdx = atomicAdd(gNext, 1);
        bIdx = __shfl_sync(0xffffffff, bIdx, 0);
        if (bIdx >= batchSize) break;

        int32_t c = batchConns[bIdx];
        int32_t netId = dg.connNet[c];
        int32_t src = dg.connSrc[c];
        int32_t sink = dg.connSink[c];
        int32_t altStart = dg.connAltStart[c];
        int32_t altCount = dg.connAltCount[c];
        int16_t xMin = dg.bbXMin[c], xMax = dg.bbXMax[c];
        int16_t yMin = dg.bbYMin[c], yMax = dg.bbYMax[c];

        uint8_t sinkType = dg.nodeType[sink];
        int32_t sinkTile = dg.tileAddr[sink];
        int16_t sinkTileX = dg.nodeTileX[sink], sinkTileY = dg.nodeTileY[sink];
        int16_t sinkBegX = dg.begX[sink], sinkBegY = dg.begY[sink];
        int8_t  connSLR = dg.connSLRFlags[c];
        int8_t  sinkSLR = dg.nodeSLR[sink];

        float crit = dg.crit[c];
        float rawW = 1.0f - crit;
        float wBase = fmaxf(wBaseFloor, rawW);
        float wCong = powf(rawW, congPower);
        // Criticality-preserving penalty cap: clamp lambda BEFORE multiplying by wCong so (1-crit)^p ratio is NEVER distorted!
        float effCong = wCong * (congCap > 0.0f ? fminf(congCap, lambda) : lambda);
        float shareW = powf(rawW, shareExp);
        float wl = wBase * oneMinusWl;
        float estWl = wBase * wlWeight;
        float dlyW = dlyBoost * crit * oneMinusTm * 0.01f;
        float estDlyW = dlyBoost * crit * timingWeight;

        int32_t fo = dg.netFanout[netId];
        int32_t dHpwl = dg.netDoubleHpwl[netId];
        bool applyBias = (useBias != 0) && (fo > 1) && (dHpwl > 0);
        float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
        float netXC = dg.netXCenter[netId], netYC = dg.netYCenter[netId];

        int hSize = 0;
        int popped = 0;
        int32_t foundSlot = -1;
        bool overflowed = false;

        if (lane == 0) {
            seq++;
            if (seq >= 2000000000) seq = 1;
            bool isNew = false;
            int32_t s0 = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, src, isNew);
            wG[s0] = 0.0f;
            wPrev[s0] = -1;
            heap_push_dev<T_HEAP_CAP>(hSlot, hF, hSize, s0, 0.0f);
        }
        seq = __shfl_sync(0xffffffff, seq, 0);

        while (true) {
            int32_t uSlot = -1, u = -1, rStart = 0, rEnd = 0, gpTile = -1;
            float uG = 0.0f;
            int done = 0;
            if (lane == 0) {
                if (hSize == 0 || popped >= maxPop) {
                    done = 1;
                    if (popped >= maxPop) overflowed = true;
                } else {
                    uSlot = heap_pop_dev(hSlot, hF, hSize);
                    popped++;
                    u = wKey[uSlot];
                    uG = wG[uSlot];
                    if (is_target_dev(u, sink, altStart, altCount, dg.connAltSinks)) {
                        foundSlot = uSlot;
                        done = 1;
                    } else {
                        int32_t pSlot = wPrev[uSlot];
                        if (pSlot >= 0) gpTile = dg.tileAddr[wKey[pSlot]];
                        rStart = dg.rowPtr[u];
                        rEnd = dg.rowPtr[u + 1];
                    }
                }
            }
            done = __shfl_sync(0xffffffff, done, 0);
            if (done) break;

            uSlot  = __shfl_sync(0xffffffff, uSlot, 0);
            u      = __shfl_sync(0xffffffff, u, 0);
            uG     = __shfl_sync(0xffffffff, uG, 0);
            gpTile = __shfl_sync(0xffffffff, gpTile, 0);
            rStart = __shfl_sync(0xffffffff, rStart, 0);
            rEnd   = __shfl_sync(0xffffffff, rEnd, 0);
            bool longParent = (dg.nodeFlags[u] & 1) != 0;
            uint8_t uType = dg.nodeType[u];
            int deg = rEnd - rStart;
            bool earlyBreak = false;

            // Cooperative 32-lane edge expansion!
            for (int baseOff = 0; baseOff < deg && !earlyBreak; baseOff += 32) {
                int off = baseOff + lane;
                bool valid = false;
                bool isTgt = false;
                bool earlyT = false;
                int32_t child = -1;
                float newG = 0.0f, newF = 0.0f;

                if (off < deg) {
                    child = dg.colIdx[rStart + off];
                    isTgt = is_target_dev(child, sink, altStart, altCount, dg.connAltSinks);
                    if (isTgt) {
                        valid = true;
                        uint8_t ct = dg.nodeType[child];
                        if (ct >= 5 && ct <= 8) earlyT = true;
                        else earlyT = (dg.sumQ[child] < 0.01f);
                    } else {
                        valid = is_accessible_dev(dg, child, uType, gpTile, netId, connSLR, sinkSLR,
                                                  sinkType, sinkTile, sinkTileX, sinkTileY,
                                                  sinkBegX, sinkBegY, xMin, xMax, yMin, yMax);
                    }
                    if (valid) {
                        float pc = price_node_dev(dg, child, c, netId, fo, sink, altCount > 0,
                                                  poolCount, poolOff, poolLen, poolArena, poolP,
                                                  wBase, effCong, wl, shareW,
                                                  applyBias, biasCoeff, netXC, netYC);
                        float extra = (longParent && ((dg.nodeFlags[child] & 1) != 0)) ? 45.0f : 0.0f;
                        newG = uG + pc + dlyW * (dg.delay[child] + extra);
                        int16_t cx = dg.endX[child], cy = dg.endY[child];
                        int8_t cSLR = dg.nodeSLR[child];
                        if (dg.nodeType[child] == 9 && connSLR != 0) {
                            cy = (int16_t)(dg.endY[u] + (connSLR > 0 ? dg.sllLength : -dg.sllLength));
                            cSLR = (int8_t)(dg.nodeSLR[u] + connSLR);
                        }
                        int dx = abs((int)cx - (int)sinkBegX);
                        int dy = abs((int)cy - (int)sinkBegY);
                        if (connSLR != 0) {
                            adjust_slr_delta(dx, dy, cx, sinkBegX, cSLR, sinkSLR,
                                             xMin, xMax, dg.maxColX, dg.sllLength,
                                             dg.nextLagunaCol, dg.prevLagunaCol);
                        }
                        newF = newG + estWl * (float)(dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy);
                    }
                }

                uint32_t mask = __ballot_sync(0xffffffff, valid);
                uint32_t earlyMask = __ballot_sync(0xffffffff, valid && earlyT);

                if (earlyMask != 0) {
                    int winLane = __ffs(earlyMask) - 1;
                    int32_t wChild = __shfl_sync(0xffffffff, child, winLane);
                    float wNewG = __shfl_sync(0xffffffff, newG, winLane);
                    if (lane == 0) {
                        bool isNew = false;
                        int32_t cs = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, wChild, isNew);
                        if (cs >= 0 && isNew) {
                            wG[cs] = wNewG;
                            wPrev[cs] = uSlot;
                            foundSlot = cs;
                            hSize = 0;
                        } else if (cs < 0) {
                            overflowed = true;
                            hSize = 0;
                        }
                    }
                    earlyBreak = true;
                    break;
                }

                while (mask != 0) {
                    int srcLane = __ffs(mask) - 1;
                    mask &= mask - 1;
                    int32_t cNode = __shfl_sync(0xffffffff, child, srcLane);
                    float cG = __shfl_sync(0xffffffff, newG, srcLane);
                    float cF = __shfl_sync(0xffffffff, newF, srcLane);
                    if (lane == 0) {
                        bool isNew = false;
                        int32_t cs = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, cNode, isNew);
                        if (cs < 0) {
                            overflowed = true;
                            hSize = 0;
                        } else if (isNew) {
                            wG[cs] = cG;
                            wPrev[cs] = uSlot;
                            if (!heap_push_dev<T_HEAP_CAP>(hSlot, hF, hSize, cs, cF)) {
                                overflowed = true;
                                hSize = 0;
                            }
                        }
                    }
                }
            }
            if (__shfl_sync(0xffffffff, foundSlot >= 0 || overflowed, 0)) break;
        }

        if (lane == 0) {
            if (foundSlot >= 0) {
                int len = 0;
                int32_t cur = foundSlot;
                int32_t* dst = outPaths + (size_t)bIdx * MAX_PATH_LEN;
                while (cur >= 0 && len < MAX_PATH_LEN) {
                    dst[len++] = wKey[cur];
                    cur = wPrev[cur];
                }
                if (cur >= 0 || len == 0 || dst[len - 1] != src) {
                    outLens[bIdx] = -1; // path too long -> CPU fallback
                } else {
                    float d = dg.delay[dst[len - 1]];
                    for (int i = len - 2; i >= 0; i--) {
                        bool lp = (dg.nodeFlags[dst[i + 1]] & 1) != 0;
                        bool lc = (dg.nodeFlags[dst[i]] & 1) != 0;
                        d += dg.delay[dst[i]] + ((lp && lc) ? 45.0f : 0.0f);
                    }
                    outLens[bIdx] = len;
                    outDelays[bIdx] = d;
                }
            } else {
                outLens[bIdx] = overflowed ? -1 : 0;
            }
        }
    }
    if (lane == 0) warpSeqArr[warpId] = seq;
}

// ------------------------------------------------------------------ Kernel 2: GPU Pool Sweep + Softmax
__global__ void gpu_sweep_kernel(
    DevGraph dg,
    const int32_t* __restrict__ activeConns, int activeSize,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,    // [C * POOL_MAX] offset in arena
    const int32_t* __restrict__ poolLen,    // [C * POOL_MAX]
    const float*   __restrict__ poolDelay,  // [C * POOL_MAX]
    const int32_t* __restrict__ poolArena,
    float*         __restrict__ poolP,      // [C * POOL_MAX]
    float T, float damping, float lambda, float congCap, float dlyBoost, float congPower,
    float wBaseFloor, float wlWeight, float timingWeight, float shareExp,
    int useBias, int critTemp, int mixture)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= activeSize) return;
    int32_t c = activeConns[idx];
    int n = poolCount[c];
    int baseSlot = c * POOL_MAX;
    if (n <= 1) {
        if (n == 1) poolP[baseSlot] = 1.0f;
        return;
    }

    int32_t netId = dg.connNet[c];
    int32_t sink = dg.connSink[c];
    bool hasAlt = dg.connAltCount[c] > 0;
    float crit = dg.crit[c];
    float rawW = 1.0f - crit;
    float wBase = fmaxf(wBaseFloor, rawW);
    float wCong = powf(rawW, congPower);
    // Exact uncapped FEM energy gradient in pool softmax sweep (no A* expansion cost here!)
    float effCong = wCong * lambda;
    float shareW = powf(rawW, shareExp);
    float wl = wBase * (1.0f - wlWeight);
    float dlyW = dlyBoost * crit * (1.0f - timingWeight) * 0.01f;
    int32_t fo = dg.netFanout[netId];
    int32_t dHpwl = dg.netDoubleHpwl[netId];
    bool applyBias = (useBias != 0) && (fo > 1) && (dHpwl > 0);
    float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
    float netXC = dg.netXCenter[netId], netYC = dg.netYCenter[netId];

    float costs[POOL_MAX];
    float mn = 1e30f;
    for (int k = 0; k < n; k++) {
        int off = poolOff[baseSlot + k];
        int len = poolLen[baseSlot + k];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        float cost = dlyW * poolDelay[baseSlot + k];
        for (int p = uStart; p < uEnd; p++) {
            int32_t v = poolArena[off + p];
            cost += price_node_dev(dg, v, c, netId, fo, sink, hasAlt,
                                   poolCount, poolOff, poolLen, poolArena, poolP,
                                   wBase, effCong, wl, shareW,
                                   applyBias, biasCoeff, netXC, netYC);
        }
        costs[k] = cost;
        if (cost < mn) mn = cost;
    }

    float Tc = critTemp ? fmaxf(1e-4f, T * (1.0f - crit)) : T;
    if (!mixture || Tc <= 1e-4f) {
        int b = 0;
        for (int k = 1; k < n; k++) if (costs[k] < costs[b]) b = k;
        for (int k = 0; k < n; k++) poolP[baseSlot + k] = (k == b) ? 1.0f : 0.0f;
        return;
    }

    float tgt[POOL_MAX];
    float z = 0.0f;
    for (int k = 0; k < n; k++) {
        tgt[k] = expf(-(costs[k] - mn) / Tc);
        z += tgt[k];
    }
    float sumP = 0.0f;
    for (int k = 0; k < n; k++) {
        float pk = (1.0f - damping) * poolP[baseSlot + k] + damping * tgt[k] / z;
        if (T < 0.15f && pk < 1e-3f) pk = 0.0f;
        poolP[baseSlot + k] = pk;
        sumP += pk;
    }
    if (sumP > 0.0f) {
        float inv = 1.0f / sumP;
        for (int k = 0; k < n; k++) poolP[baseSlot + k] *= inv;
    } else {
        int b = 0;
        for (int k = 1; k < n; k++) if (costs[k] < costs[b]) b = k;
        for (int k = 0; k < n; k++) poolP[baseSlot + k] = (k == b) ? 1.0f : 0.0f;
    }
}

// ------------------------------------------------------------------ Kernel 3: GPU Mean-Field Rebuild
__device__ __forceinline__ int32_t ht_get_or_insert(DevGraph& dg, int32_t netId, int32_t node) {
    uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)node;
    uint32_t slot = mix64_to_32(key) & dg.htMask;
    int32_t ep = dg.htEpoch;
    for (int step = 0; step < 128; step++) {
        int32_t curEp = atomicAdd(&dg.htEp[slot], 0);
        while (curEp < 0) {
            curEp = atomicAdd(&dg.htEp[slot], 0);
        }
        if (curEp == ep) {
            if (dg.htKey[slot] == key) return (int32_t)slot;
            slot = (slot + 1) & dg.htMask;
            continue;
        }
        int32_t prev = atomicCAS(&dg.htEp[slot], curEp, -ep); // claim exclusive lock (only when curEp >= 0 && curEp != ep!)
        if (prev == curEp) {
            dg.htKey[slot] = key;
            dg.htL[slot] = 0.0f;
            dg.htS[slot] = 0.0f;
            dg.htQ[slot] = 0.0f;
            __threadfence();
            atomicExch(&dg.htEp[slot], ep);
            int pos = atomicAdd(dg.htActiveCount, 1);
            dg.htActiveList[pos] = (int32_t)slot;
            return (int32_t)slot;
        }
        // Lost CAS race: retry same slot (wait for winner to finish initializing)
        step--;
    }
    return -1;
}

__global__ void gpu_scatter_meanfield_kernel(
    DevGraph dg,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dg.C) return;
    int n = poolCount[c];
    if (n <= 0) return;

    int32_t netId = dg.connNet[c];
    int32_t sink = dg.connSink[c];
    bool hasAlt = dg.connAltCount[c] > 0;
    int baseSlot = c * POOL_MAX;

    // Fast path: deterministic connection (single active column with p >= 0.9999)
    int activeK = -1, nActive = 0;
    for (int k = 0; k < n; k++) {
        if (poolP[baseSlot + k] > 1e-6f) { activeK = k; nActive++; }
    }
    if (nActive == 1) {
        float pk = poolP[baseSlot + activeK];
        float lx = log1pf(-fminf(pk, 1.0f - 1e-7f));
        int off = poolOff[baseSlot + activeK];
        int len = poolLen[baseSlot + activeK];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        for (int p = uStart; p < uEnd; p++) {
            int32_t v = poolArena[off + p];
            int32_t s = ht_get_or_insert(dg, netId, v);
            if (s >= 0) {
                atomicAdd(&dg.htL[s], lx);
                atomicAdd(&dg.htS[s], pk);
            }
        }
        return;
    }

    // General mixture path: accumulate x_cv per unique node across connection c's <= 6 pool paths
    // Small stack array (paths typically <= 40 nodes, total <= 256 unique nodes)
    int32_t uNodes[256];
    float uX[256];
    int uCnt = 0;
    for (int k = 0; k < n; k++) {
        float pk = poolP[baseSlot + k];
        if (pk <= 1e-6f) continue;
        int off = poolOff[baseSlot + k];
        int len = poolLen[baseSlot + k];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        for (int p = uStart; p < uEnd; p++) {
            int32_t v = poolArena[off + p];
            int f = -1;
            for (int j = 0; j < uCnt; j++) if (uNodes[j] == v) { f = j; break; }
            if (f >= 0) uX[f] += pk;
            else if (uCnt < 256) { uNodes[uCnt] = v; uX[uCnt] = pk; uCnt++; }
        }
    }
    for (int j = 0; j < uCnt; j++) {
        float xv = fminf(uX[j], 1.0f - 1e-7f);
        float lx = log1pf(-xv);
        int32_t s = ht_get_or_insert(dg, netId, uNodes[j]);
        if (s >= 0) {
            atomicAdd(&dg.htL[s], lx);
            atomicAdd(&dg.htS[s], uX[j]);
        }
    }
}

__global__ void gpu_finalize_meanfield_kernel(DevGraph dg, int activeSlots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeSlots) return;
    int32_t s = dg.htActiveList[i];
    int32_t v = (int32_t)(dg.htKey[s] & 0xFFFFFFFFULL);
    float L = dg.htL[s];
    float q = 1.0f - expf(L);
    dg.htQ[s] = q;
    atomicAdd(&dg.sumQ[v], q);
    atomicAdd(&dg.G[v], L);
}

// Compact active-set gather: copies ONLY the activeSlots occupied hash slots (~8 MB vs 320 MB!)
__global__ void gpu_gather_active_ht_kernel(
    DevGraph dg, int activeSlots,
    uint64_t* __restrict__ outKey,
    float*    __restrict__ outQ,
    float*    __restrict__ outS)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeSlots) return;
    int32_t s = dg.htActiveList[i];
    outKey[i] = dg.htKey[s];
    outQ[i]   = dg.htQ[s];
    outS[i]   = dg.htS[s];
}

// ------------------------------------------------------------------ Kernel 4: Decode, Occupancy & Dual Update
__global__ void gpu_decode_scatter_kernel(
    DevGraph dg,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const float*   __restrict__ poolDelay,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP,
    int32_t*       __restrict__ decodedCol,
    float*         __restrict__ decodedDelay)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dg.C) return;
    int n = poolCount[c];
    if (n <= 0) { decodedCol[c] = -1; decodedDelay[c] = 0.0f; return; }
    int baseSlot = c * POOL_MAX;
    int b = 0;
    for (int k = 1; k < n; k++) if (poolP[baseSlot + k] > poolP[baseSlot + b]) b = k;
    decodedCol[c] = b;
    decodedDelay[c] = poolDelay[baseSlot + b];

    int32_t netId = dg.connNet[c];
    int32_t sink = dg.connSink[c];
    bool hasAlt = dg.connAltCount[c] > 0;
    int off = poolOff[baseSlot + b];
    int len = poolLen[baseSlot + b];
    int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
    int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
    for (int p = uStart; p < uEnd; p++) {
        int32_t v = poolArena[off + p];
        // Insert unique (netId, v) in ht for exact net-level occupancy!
        ht_get_or_insert(dg, netId, v);
    }
}

__global__ void gpu_count_occ_kernel(DevGraph dg, int activeSlots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeSlots) return;
    int32_t s = dg.htActiveList[i];
    int32_t v = (int32_t)(dg.htKey[s] & 0xFFFFFFFFULL);
    atomicAdd(&dg.occ[v], 1);
}

__global__ void gpu_update_mu_and_stats_kernel(
    DevGraph dg, float eta, float muMax, int updateMu,
    int32_t* __restrict__ d_over, int32_t* __restrict__ d_overNodes)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= dg.N) return;
    int o = dg.occ[v] - 1;
    if (o > 0) {
        atomicAdd(d_over, o);
        atomicAdd(d_overNodes, 1);
    }
    if (updateMu && eta > 0.0f) {
        float viol = dg.sumQ[v] - 1.0f + expf(dg.G[v]);
        if (viol > 1e-4f) {
            float nm = dg.mu[v] + eta * viol;
            if (muMax > 0.0f && nm > muMax) nm = muMax;
            dg.mu[v] = nm;
        }
    }
}

// Check which connections are congested or exceed priceThreshold on GPU!
__global__ void gpu_check_active_kernel(
    DevGraph dg,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP,
    const int32_t* __restrict__ decodedCol,
    float priceTh, float lazyRatio, float femMinCrit, int checkCrit,
    uint8_t* __restrict__ outIsActive,
    uint8_t* __restrict__ outNeedsPrice,
    int32_t* __restrict__ d_congestedConns)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dg.C) return;
    int n = poolCount[c];
    int b = decodedCol[c];
    if (n <= 0 || b < 0) { outIsActive[c] = 1; outNeedsPrice[c] = 1; return; }
    int baseSlot = c * POOL_MAX;
    int32_t netId = dg.connNet[c];
    int32_t sink = dg.connSink[c];
    bool hasAlt = dg.connAltCount[c] > 0;

    auto candConf = [&](int k, bool& hasDiscOver) -> float {
        int off = poolOff[baseSlot + k];
        int len = poolLen[baseSlot + k];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        float e = 0.0f;
        hasDiscOver = false;
        for (int p = uStart; p < uEnd; p++) {
            int32_t v = poolArena[off + p];
            if (dg.occ[v] > 1) hasDiscOver = true;
            float sq = dg.sumQ[v];
            if (sq > 1e-7f) {
                float qiv, Siv;
                lookup_net_node(dg, netId, v, qiv, Siv);
                float o = sq - qiv;
                if (o > 0.0f) e += o;
            }
        }
        return e;
    };

    bool congested = false;
    float curConf = candConf(b, congested);
    if (congested) atomicAdd(d_congestedConns, 1);

    bool critDue = (checkCrit != 0) && (dg.crit[c] > femMinCrit);
    bool active = congested || critDue || (n > 1 && poolP[baseSlot + b] < 0.995f) || (curConf > priceTh * 0.5f);
    outIsActive[c] = active ? 1 : 0;

    bool confDue = congested || (curConf > priceTh);
    if (!critDue && !confDue) {
        outNeedsPrice[c] = 0;
        return;
    }
    if (!critDue && n > 1) {
        float thresh = fmaxf(0.05f, lazyRatio * curConf);
        for (int k = 0; k < n; k++) {
            if (k == b) continue;
            bool dummy = false;
            if (candConf(k, dummy) < thresh) {
                outNeedsPrice[c] = 0;
                return;
            }
        }
    }
    outNeedsPrice[c] = 1;
}

// ------------------------------------------------------------------ Ultra-Fast Flat-Array OpenMP Straggler A* (exact q_iv & sOther!)
struct CpuAStarScratch {
    std::vector<int32_t> vis, prev, cxVis;
    std::vector<float> g, cxVal;
    int32_t seq = 1, cxSeq = 1;
    void init(int N) {
        if ((int)vis.size() < N) {
            vis.assign(N, 0); prev.assign(N, -1); g.assign(N, 0.0f);
            cxVis.assign(N, 0); cxVal.assign(N, 0.0f);
        }
    }
};

static inline uint32_t mix64_host(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return (uint32_t)k;
}

static inline void lookup_ht_host(
    const uint64_t* htKey, const int32_t* htEp, const float* htQ, const float* htS,
    uint32_t htMask, int32_t ep, int32_t netId, int32_t node, float& qiv, float& Siv)
{
    uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)node;
    uint32_t slot = mix64_host(key) & htMask;
    for (int step = 0; step < 32; step++) {
        if (htEp[slot] != ep) { qiv = 0.0f; Siv = 0.0f; return; }
        if (htKey[slot] == key) { qiv = htQ[slot]; Siv = htS[slot]; return; }
        slot = (slot + 1) & htMask;
    }
    qiv = 0.0f; Siv = 0.0f;
}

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
    if (ct >= 5 && ct <= 8) {
        return ((cfl & 2) != 0) && (P.ownerNet[ch] == netId);
    }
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

static int cpu_fallback_astar(
    const Problem& P, const std::vector<float>& sumQ, const std::vector<float>& mu,
    const uint64_t* htKey, const int32_t* htEp, const float* htQ, const float* htS,
    uint32_t htMask, int32_t htEpVal,
    const int32_t* pCount, const int32_t* pOff, const int32_t* pLen, const int32_t* pArena, const float* pProb,
    int c, float crit, float lambda, float effCap, const Params& par,
    CpuAStarScratch& sc, std::vector<int32_t>& outPath, float& outDelay)
{
    int netId = P.connNet[c];
    int src = P.connSrc[c], sink = P.connSink[c];
    int altS = P.connAltStart[c], altC = P.connAltCount[c];
    bool hasAlt = altC > 0;
    int xMin = P.bbXMin[c], xMax = P.bbXMax[c], yMin = P.bbYMin[c], yMax = P.bbYMax[c];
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
    float wl = wBase * (1.0f - par.wlWeight);
    float estWl = wBase * par.wlWeight;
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
    sc.init(P.N);
    int32_t cxSeq = ++sc.cxSeq;
    if (cxSeq >= 2000000000) { std::fill(sc.cxVis.begin(), sc.cxVis.end(), 0); cxSeq = sc.cxSeq = 1; }
    if (fo > 1) {
        int n = pCount[c], base = c * POOL_MAX;
        for (int k = 0; k < n; k++) {
            float pk = pProb[base + k];
            if (pk <= 1e-6f) continue;
            int off = pOff[base + k], len = pLen[base + k];
            int uS = (len >= 2 && pArena[off] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && pArena[off] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) {
                int v = pArena[off + p];
                if (sc.cxVis[v] != cxSeq) { sc.cxVis[v] = cxSeq; sc.cxVal[v] = pk; }
                else sc.cxVal[v] += pk;
            }
        }
    }
    auto connX = [&](int v) -> float { return (sc.cxVis[v] == cxSeq) ? sc.cxVal[v] : 0.0f; };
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
            float sq = sumQ[ch], base = P.baseCost[ch], hist = 1.0f + mu[ch];
            float sBase = 1.0f, nodeCost;
            if (sq <= 1e-7f) {
                nodeCost = base * hist * wBase;
            } else {
                float qiv = 0.0f, Siv = 0.0f;
                lookup_ht_host(htKey, htEp, htQ, htS, htMask, htEpVal, netId, ch, qiv, Siv);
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
            if (tgt && ((P.nodeType[ch] >= 5 && P.nodeType[ch] <= 8) || sq < 0.01f)) {
                found = ch;
                goto done_astar;
            }
            pq.push({nf, ch});
        }
    }
done_astar:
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

// ------------------------------------------------------------------ Exact Fast Topological STA (< 5 ms!)
static float run_sta(
    const Problem& P, const std::vector<float>& connDelay,
    const Params& par, std::vector<float>& crit)
{
    if (P.V <= 0) {
        crit.assign(P.C, 0.0f);
        return 0.0f;
    }
    std::vector<float> arr(P.V, 0.0f), req(P.V, 1e9f);
    // Forward topological arrival time
    for (int u = 0; u < P.V; u++) {
        float au = arr[u];
        for (int p = P.tvOutPtr[u]; p < P.tvOutPtr[u + 1]; p++) {
            int e = P.tvOutEdge[p];
            int ci = P.teConn[e];
            float d = P.teFixedDelay[e] + (ci >= 0 ? connDelay[ci] : 0.0f);
            float cand = au + d;
            int v = P.teDst[e];
            if (cand > arr[v]) arr[v] = cand;
        }
    }
    float maxArr = arr[P.superSnkId];
    float normReq = std::max(maxArr, P.timingReqPs);
    if (normReq <= 1e-3f) {
        crit.assign(P.C, 0.0f);
        return 0.0f;
    }
    // EXACT RapidWright TimingGraph.setTimingRequirementTopologicalOrder(max(maxArr, timingReqPs))!
    req[P.superSnkId] = normReq;
    // Backward topological required time
    for (int u = P.V - 1; u >= 0; u--) {
        float ru = req[u];
        for (int p = P.tvOutPtr[u]; p < P.tvOutPtr[u + 1]; p++) {
            int e = P.tvOutEdge[p];
            int ci = P.teConn[e];
            float d = P.teFixedDelay[e] + (ci >= 0 ? connDelay[ci] : 0.0f);
            float cand = req[P.teDst[e]] - d;
            if (cand < ru) ru = cand;
        }
        req[u] = ru;
    }
    // Connection criticality (exact match to RWRoute Connection.calculateCriticality)
    crit.assign(P.C, 0.0f);
    for (int c = 0; c < P.C; c++) {
        int s = P.connTEStart[c], cnt = P.connTECount[c];
        float maxC = 0.0f;
        for (int i = 0; i < cnt; i++) {
            int e = P.connTEList[s + i];
            float d = P.teFixedDelay[e] + connDelay[c];
            float slack = req[P.teDst[e]] - arr[P.teSrc[e]] - d;
            float r = 1.0f - slack / normReq;
            if (r > 0.0f) {
                float cr = par.maxCrit * std::pow(r, par.critExp);
                if (cr > maxC) maxC = cr;
            }
        }
        crit[c] = maxC;
    }
    return maxArr;
}

// ------------------------------------------------------------------ Host Pool Manager (synced cleanly to GPU arena)
struct HostPool {
    int C;
    std::vector<int32_t> count, off, len;
    std::vector<float> delay, prob;
    std::vector<uint64_t> hash;
    std::vector<int32_t> arena;

    explicit HostPool(int C_) : C(C_), count(C_, 0), off(C_ * POOL_MAX, 0),
        len(C_ * POOL_MAX, 0), delay(C_ * POOL_MAX, 0.0f),
        prob(C_ * POOL_MAX, 0.0f), hash(C_ * POOL_MAX, 0) {
        arena.reserve((size_t)C_ * 64);
    }

    static uint64_t path_hash(const int32_t* p, int l) {
        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i < l; i++) { h ^= (uint64_t)(uint32_t)p[i]; h *= 1099511628211ULL; }
        return h;
    }

    bool add_path(int c, const int32_t* p, int l, float d, int appliedCol) {
        if (l <= 0) return false;
        uint64_t h = path_hash(p, l);
        int base = c * POOL_MAX;
        int n = count[c];
        for (int k = 0; k < n; k++) {
            if (hash[base + k] == h && len[base + k] == l) {
                if (memcmp(&arena[off[base + k]], p, l * sizeof(int32_t)) == 0) return false;
            }
        }
        int dstSlot;
        if (n < POOL_MAX) {
            dstSlot = n;
            count[c] = n + 1;
            prob[base + dstSlot] = (n == 0) ? 1.0f : 0.0f;
        } else {
            int drop = -1;
            for (int k = 0; k < n; k++) {
                if (k == appliedCol) continue;
                if (drop < 0 || prob[base + k] < prob[base + drop]) drop = k;
            }
            dstSlot = drop;
            prob[base + dstSlot] = 0.0f;
            float z = 0.0f;
            for (int k = 0; k < n; k++) z += prob[base + k];
            if (z > 0.0f) for (int k = 0; k < n; k++) prob[base + k] /= z;
            else for (int k = 0; k < n; k++) prob[base + k] = 1.0f / n;
        }
        int32_t newOff = (int32_t)arena.size();
        arena.insert(arena.end(), p, p + l);
        off[base + dstSlot] = newOff;
        len[base + dstSlot] = l;
        delay[base + dstSlot] = d;
        hash[base + dstSlot] = h;
        return true;
    }
};

// ------------------------------------------------------------------ Main
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <graph.bin> <routes.bin> [--rounds=N] [--lambdaGrow=F] [--T0=F] [--batchDiv=N] [--congCap=F] [--mixture=0|1]\n", argv[0]);
        return 1;
    }
    const char* graphPath = argv[1];
    const char* routesPath = argv[2];
    Params par;
    for (int i = 3; i < argc; i++) {
        auto parseF = [&](const char* pref, float& dst) {
            size_t l = strlen(pref);
            if (strncmp(argv[i], pref, l) == 0) dst = (float)atof(argv[i] + l);
        };
        auto parseI = [&](const char* pref, int& dst) {
            size_t l = strlen(pref);
            if (strncmp(argv[i], pref, l) == 0) dst = atoi(argv[i] + l);
        };
        parseI("--rounds=", par.rounds);
        parseI("--batchDiv=", par.batchDiv);
        parseI("--minBatch=", par.minBatch);
        parseI("--maxBatch=", par.maxBatch);
        parseF("--T0=", par.T0);
        parseF("--Tend=", par.Tend);
        parseF("--lambda0=", par.lambda0);
        parseF("--lambdaGrow=", par.lambdaGrow);
        parseF("--congCap=", par.congCap);
        parseF("--muMax=", par.muMax);
        parseF("--dlyBoost=", par.dlyBoost);
        parseF("--congPower=", par.congPower);
        parseF("--priceTh=", par.priceTh);
        parseI("--critTemp=", par.critTemp);
        parseI("--mixture=", par.mixture);
        parseI("--critFirst=", par.critFirst);
        parseI("--maxPop=", par.maxPop);
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU_FEMROUTE device=%s SMs=%d VRAM=%.1fGB\n", prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    double tLoad0 = now_s();
    Problem P;
    P.load(graphPath);
    printf("LOADED %s: N=%d E=%d C=%d M=%d V=%d TE=%d req=%.0fps in %.2fs\n",
           graphPath, P.N, P.E, P.C, P.M, P.V, P.TE, P.timingReqPs, now_s() - tLoad0);

    // Distance pre-estimation STA
    std::vector<float> connDelay(P.C, 0.0f), crit(P.C, 0.0f);
    for (int c = 0; c < P.C; c++) {
        int s = P.connSrc[c], t = P.connSink[c];
        int dx = std::abs((int)P.endX[s] - (int)P.begX[t]);
        int dy = std::abs((int)P.endY[s] - (int)P.begY[t]);
        connDelay[c] = 113.0f + P.delay[s] + dx * 32.0f + dy * 16.0f;
    }
    float preCpd = run_sta(P, connDelay, par, crit);
    printf("GPU_FEM pre-estimation CPD=%.0f ps\n", preCpd);

    // Allocate & upload static graph to GPU
    double tGpu0 = now_s();
    DevGraph dg{};
    dg.N = P.N; dg.E = P.E; dg.C = P.C; dg.M = P.M;
    dg.archFlags = P.archFlags; dg.maxColX = P.maxColX; dg.sllLength = P.sllLength;
    auto upload = [](auto*& dptr, const auto& vec) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        CUDA_CHECK(cudaMalloc(&dptr, std::max<size_t>(bytes, 16)));
        if (bytes > 0) CUDA_CHECK(cudaMemcpy(dptr, vec.data(), bytes, cudaMemcpyHostToDevice));
    };
    upload(dg.nextLagunaCol, P.nextLagunaCol); upload(dg.prevLagunaCol, P.prevLagunaCol);
    upload(dg.rowPtr, P.rowPtr); upload(dg.colIdx, P.colIdx);
    upload(dg.baseCost, P.baseCost); upload(dg.delay, P.delay);
    upload(dg.endX, P.endX); upload(dg.endY, P.endY);
    upload(dg.begX, P.begX); upload(dg.begY, P.begY); upload(dg.length, P.length);
    upload(dg.tileAddr, P.tileAddr);
    upload(dg.nodeType, P.nodeType); upload(dg.nodeFlags, P.nodeFlags); upload(dg.ownerNet, P.ownerNet);
    upload(dg.nodeSLR, P.nodeSLR); upload(dg.nodeTileX, P.nodeTileX); upload(dg.nodeTileY, P.nodeTileY);
    upload(dg.netXCenter, P.netXCenter); upload(dg.netYCenter, P.netYCenter);
    upload(dg.netFanout, P.netFanout); upload(dg.netDoubleHpwl, P.netDoubleHpwl);
    upload(dg.connNet, P.connNet); upload(dg.connSrc, P.connSrc); upload(dg.connSink, P.connSink);
    upload(dg.connAltStart, P.connAltStart); upload(dg.connAltCount, P.connAltCount);
    upload(dg.bbXMin, P.bbXMin); upload(dg.bbXMax, P.bbXMax);
    upload(dg.bbYMin, P.bbYMin); upload(dg.bbYMax, P.bbYMax);
    upload(dg.connAltSinks, P.connAltSinks); upload(dg.connSLRFlags, P.connSLRFlags);

    CUDA_CHECK(cudaMalloc(&dg.sumQ, P.N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.G,    P.N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.mu,   P.N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.occ,  P.N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.crit, P.C * sizeof(float)));
    CUDA_CHECK(cudaMemset(dg.sumQ, 0, P.N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dg.G,    0, P.N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dg.mu,   0, P.N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dg.crit, crit.data(), P.C * sizeof(float), cudaMemcpyHostToDevice));

    // Global NetNodeTable capacity: >= 24x connections, capped at 32M (or 64M for >800k-conn 1M+ designs)
    uint32_t htCap = 1u << 23; // 8M slots (biRISC-V)
    uint32_t htMax = (P.C > 800000) ? (1u << 26) : (1u << 25);
    while (htCap < (uint32_t)P.C * 24u && htCap < htMax) htCap <<= 1;
    dg.htMask = htCap - 1;
    dg.htEpoch = 1;
    CUDA_CHECK(cudaMalloc(&dg.htKey, htCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&dg.htEp,  htCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.htL,   htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htS,   htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htQ,   htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htActiveList, htCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.htActiveCount, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(dg.htEp, 0, htCap * sizeof(int32_t)));

    // Tier-1 GPU Per-Warp A* Workspace (~670 MB VRAM; 98.5%+ connections finish here at 160k A*/s!)
    int32_t *t1WKey, *t1WSeq, *t1WPrev, *t1HSlot, *t1WarpSeq, *d_gNext;
    float *t1WG, *t1HF;
    CUDA_CHECK(cudaMalloc(&t1WKey,  (size_t)T1_WARPS * T1_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&t1WSeq,  (size_t)T1_WARPS * T1_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&t1WG,    (size_t)T1_WARPS * T1_HASH_CAP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t1WPrev, (size_t)T1_WARPS * T1_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&t1HSlot, (size_t)T1_WARPS * T1_HEAP_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&t1HF,    (size_t)T1_WARPS * T1_HEAP_CAP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t1WarpSeq, T1_WARPS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_gNext, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(t1WSeq, 0, (size_t)T1_WARPS * T1_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(t1WarpSeq, 0, T1_WARPS * sizeof(int32_t)));

    // Compact active-set gather buffers for sub-ms GPU->CPU sync of Tier-2 straggler tails
    uint64_t *d_compKey = nullptr;
    float *d_compQ = nullptr, *d_compS = nullptr;
    int32_t compCap = 0;
    int32_t lastActSlots = 0;

    // Batch pricing buffers
    int priceChunk = std::min(P.C, 32768); // 32k * 384 * 4B = 50 MB!
    int32_t *d_batchConns, *d_outPaths, *d_outLens;
    float *d_outDelays;
    CUDA_CHECK(cudaMalloc(&d_batchConns, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outPaths, (size_t)priceChunk * MAX_PATH_LEN * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outLens,  priceChunk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outDelays, priceChunk * sizeof(float)));

    // Pool buffers on GPU
    HostPool hPool(P.C);
    int32_t *d_poolCount, *d_poolOff, *d_poolLen, *d_poolArena = nullptr;
    float *d_poolDelay, *d_poolP;
    size_t d_arenaCap = 0;
    CUDA_CHECK(cudaMalloc(&d_poolCount, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_poolCount, 0, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolOff,   (size_t)P.C * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolLen,   (size_t)P.C * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolDelay, (size_t)P.C * POOL_MAX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_poolP,     (size_t)P.C * POOL_MAX * sizeof(float)));

    int32_t *d_decodedCol, *d_over, *d_overNodes, *d_congConns;
    float *d_decodedDelay;
    uint8_t *d_isActive, *d_needsPrice;
    CUDA_CHECK(cudaMalloc(&d_decodedCol, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_decodedDelay, P.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isActive, P.C));
    CUDA_CHECK(cudaMalloc(&d_needsPrice, P.C));
    CUDA_CHECK(cudaMalloc(&d_over, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_overNodes, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_congConns, sizeof(int32_t)));

    std::vector<int32_t> h_outPaths((size_t)priceChunk * MAX_PATH_LEN);
    std::vector<int32_t> h_outLens(priceChunk);
    std::vector<float>   h_outDelays(priceChunk);
    std::vector<int32_t> h_decodedCol(P.C, -1);
    std::vector<uint8_t> h_isActive(P.C, 1), h_needsPrice(P.C, 1);

    auto sync_pool_to_gpu = [&](size_t oldArenaSz) {
        CUDA_CHECK(cudaMemcpy(d_poolCount, hPool.count.data(), P.C * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poolOff,   hPool.off.data(),   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poolLen,   hPool.len.data(),   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poolDelay, hPool.delay.data(), (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poolP,     hPool.prob.data(),  (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice));
        if (hPool.arena.size() > d_arenaCap) {
            size_t newCap = std::max(hPool.arena.size() * 2, (size_t)1 << 22);
            int32_t* newBuf = nullptr;
            CUDA_CHECK(cudaMalloc(&newBuf, newCap * sizeof(int32_t)));
            if (d_poolArena) {
                CUDA_CHECK(cudaMemcpy(newBuf, d_poolArena, oldArenaSz * sizeof(int32_t), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaFree(d_poolArena));
            }
            d_poolArena = newBuf;
            d_arenaCap = newCap;
        }
        if (hPool.arena.size() > oldArenaSz) {
            CUDA_CHECK(cudaMemcpy(d_poolArena + oldArenaSz, hPool.arena.data() + oldArenaSz,
                                  (hPool.arena.size() - oldArenaSz) * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    };

    auto rebuild_meanfield_gpu = [&]() {
        dg.htEpoch++;
        CUDA_CHECK(cudaMemset(dg.sumQ, 0, P.N * sizeof(float)));
        CUDA_CHECK(cudaMemset(dg.G,    0, P.N * sizeof(float)));
        CUDA_CHECK(cudaMemset(dg.htActiveCount, 0, sizeof(int32_t)));
        int blkC = (P.C + 255) / 256;
        gpu_scatter_meanfield_kernel<<<blkC, 256>>>(dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP);
        int32_t actSlots = 0;
        CUDA_CHECK(cudaMemcpy(&actSlots, dg.htActiveCount, sizeof(int32_t), cudaMemcpyDeviceToHost));
        lastActSlots = actSlots;
        if (actSlots > 0) {
            int blkS = (actSlots + 255) / 256;
            gpu_finalize_meanfield_kernel<<<blkS, 256>>>(dg, actSlots);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto decode_and_mu_gpu = [&](bool updateMu, int& over, int& overNodes) {
        // First rebuild meanfield if updating mu so sumQ/G are exact!
        if (updateMu) {
            // sumQ and G are already fresh from last mini-batch rebuild_meanfield_gpu()
        }
        // Use a temporary epoch in ht to count exact unique-net occupancy per node!
        int32_t savedEp = dg.htEpoch;
        dg.htEpoch = savedEp + 1;
        CUDA_CHECK(cudaMemset(dg.occ, 0, P.N * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(dg.htActiveCount, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_over, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_overNodes, 0, sizeof(int32_t)));
        int blkC = (P.C + 255) / 256;
        gpu_decode_scatter_kernel<<<blkC, 256>>>(dg, d_poolCount, d_poolOff, d_poolLen, d_poolDelay,
                                                  d_poolArena, d_poolP, d_decodedCol, d_decodedDelay);
        int32_t actSlots = 0;
        CUDA_CHECK(cudaMemcpy(&actSlots, dg.htActiveCount, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (actSlots > 0) {
            gpu_count_occ_kernel<<<(actSlots + 255) / 256, 256>>>(dg, actSlots);
        }
        int blkN = (P.N + 255) / 256;
        gpu_update_mu_and_stats_kernel<<<blkN, 256>>>(dg, par.eta, par.muMax, updateMu ? 1 : 0, d_over, d_overNodes);
        CUDA_CHECK(cudaMemcpy(&over, d_over, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&overNodes, d_overNodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_decodedCol.data(), d_decodedCol, P.C * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(connDelay.data(), d_decodedDelay, P.C * sizeof(float), cudaMemcpyDeviceToHost));
        // Restore mean-field epoch table for subsequent reads!
        rebuild_meanfield_gpu();
    };

    long long totalPricing = 0, totalNewCols = 0, totalT2 = 0, totalFallbacks = 0;
    double tPriceSum = 0, tT2Sum = 0, tFbSum = 0, tSweepSum = 0, tMfSum = 0, tDecodeSum = 0, tStaSum = 0;
    int maxThreads = omp_get_max_threads();
    std::vector<CpuAStarScratch> fbScratch(maxThreads);
    std::vector<float> hSumQ(P.N), hMu(P.N);
    std::vector<uint64_t> hHtKey(htCap);
    std::vector<int32_t>  hHtEp(htCap, 0);
    std::vector<float>    hHtQ(htCap), hHtS(htCap);
    std::vector<int32_t>  hCompSlot;
    std::vector<uint64_t> hCompKey;
    std::vector<float>    hCompQ, hCompS;
    int32_t hHtSyncedEp = -1;
    int32_t hMuEpoch = 0, hMuSyncedEp = -1;

    auto price_batch_gpu = [&](const std::vector<int32_t>& conns, float lambda, float effCap) {
        int total = (int)conns.size();
        if (total == 0) return;
        size_t oldArena = hPool.arena.size();
        bool pulledMeanField = false;
        std::vector<int32_t> fbConns;
        for (int off = 0; off < total; off += priceChunk) {
            int sz = std::min(priceChunk, total - off);
            double tp0 = now_s();
            CUDA_CHECK(cudaMemcpy(d_batchConns, conns.data() + off, sz * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_gNext, 0, sizeof(int32_t)));
            // Tier-1 GPU pass: 1024 warps x 32k hash x 16k heap (handles 98.5%+ connections at 160k A*/s!)
            gpu_price_warp_kernel<T1_WARPS, T1_HASH_BITS, T1_HEAP_CAP><<<T1_WARPS / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32>>>(
                dg, d_batchConns, sz, d_gNext,
                d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP,
                t1WKey, t1WSeq, t1WG, t1WPrev, t1HSlot, t1HF, t1WarpSeq,
                d_outPaths, d_outLens, d_outDelays,
                lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.maxPop);
            CUDA_CHECK(cudaMemcpy(h_outLens.data(), d_outLens, sz * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_outDelays.data(), d_outDelays, sz * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_outPaths.data(), d_outPaths, (size_t)sz * MAX_PATH_LEN * sizeof(int32_t), cudaMemcpyDeviceToHost));
            tPriceSum += now_s() - tp0;
            totalPricing += sz;

            fbConns.clear();
            for (int i = 0; i < sz; i++) {
                if (h_outLens[i] > 0) {
                    if (hPool.add_path(conns[off + i], &h_outPaths[(size_t)i * MAX_PATH_LEN], h_outLens[i], h_outDelays[i], h_decodedCol[conns[off + i]]))
                        totalNewCols++;
                } else if (h_outLens[i] < 0) {
                    fbConns.push_back(conns[off + i]);
                }
            }

            // Tier-2 Hybrid Xeon OpenMP pass: compact active-set gather (~8 MB vs 320 MB!) + multi-core flat-array A*
            if (!fbConns.empty()) {
                double tf0 = now_s();
                if (!pulledMeanField) {
                    CUDA_CHECK(cudaMemcpy(hSumQ.data(), dg.sumQ, P.N * sizeof(float), cudaMemcpyDeviceToHost));
                    if (hMuSyncedEp != hMuEpoch) {
                        CUDA_CHECK(cudaMemcpy(hMu.data(), dg.mu, P.N * sizeof(float), cudaMemcpyDeviceToHost));
                        hMuSyncedEp = hMuEpoch;
                    }
                    if (hHtSyncedEp != dg.htEpoch) {
                        int act = lastActSlots;
                        if (act > 0) {
                            if (act > compCap) {
                                if (d_compKey) { cudaFree(d_compKey); cudaFree(d_compQ); cudaFree(d_compS); }
                                compCap = std::max(act * 2, 1 << 20);
                                CUDA_CHECK(cudaMalloc(&d_compKey, (size_t)compCap * sizeof(uint64_t)));
                                CUDA_CHECK(cudaMalloc(&d_compQ,   (size_t)compCap * sizeof(float)));
                                CUDA_CHECK(cudaMalloc(&d_compS,   (size_t)compCap * sizeof(float)));
                            }
                            gpu_gather_active_ht_kernel<<<(act + 255) / 256, 256>>>(dg, act, d_compKey, d_compQ, d_compS);
                            hCompSlot.resize(act); hCompKey.resize(act); hCompQ.resize(act); hCompS.resize(act);
                            CUDA_CHECK(cudaMemcpy(hCompSlot.data(), dg.htActiveList, (size_t)act * sizeof(int32_t), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(hCompKey.data(),  d_compKey,       (size_t)act * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(hCompQ.data(),    d_compQ,         (size_t)act * sizeof(float), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(hCompS.data(),    d_compS,         (size_t)act * sizeof(float), cudaMemcpyDeviceToHost));
                            int32_t curEp = dg.htEpoch;
                            #pragma omp parallel for schedule(static)
                            for (int i = 0; i < act; i++) {
                                int32_t s = hCompSlot[i];
                                hHtKey[s] = hCompKey[i];
                                hHtQ[s]   = hCompQ[i];
                                hHtS[s]   = hCompS[i];
                                hHtEp[s]  = curEp;
                            }
                        }
                        hHtSyncedEp = dg.htEpoch;
                    }
                    pulledMeanField = true;
                }
                if (fbConns.size() > 16) {
                    std::sort(fbConns.begin(), fbConns.end(), [&](int a, int b) {
                        int aa = (int)(P.bbXMax[a] - P.bbXMin[a] + 1) * (int)(P.bbYMax[a] - P.bbYMin[a] + 1);
                        int bb = (int)(P.bbXMax[b] - P.bbXMin[b] + 1) * (int)(P.bbYMax[b] - P.bbYMin[b] + 1);
                        return aa > bb;
                    });
                }
                totalFallbacks += (long long)fbConns.size();
                std::vector<std::vector<int32_t>> fbPaths(fbConns.size());
                std::vector<float> fbDlys(fbConns.size(), 0.0f);
                #pragma omp parallel for schedule(dynamic, 1)
                for (int fi = 0; fi < (int)fbConns.size(); fi++) {
                    int tid = omp_get_thread_num();
                    int c = fbConns[fi];
                    cpu_fallback_astar(P, hSumQ, hMu,
                        hHtKey.data(), hHtEp.data(), hHtQ.data(), hHtS.data(), dg.htMask, dg.htEpoch,
                        hPool.count.data(), hPool.off.data(), hPool.len.data(), hPool.arena.data(), hPool.prob.data(),
                        c, crit[c], lambda, effCap, par, fbScratch[tid], fbPaths[fi], fbDlys[fi]);
                }
                for (int fi = 0; fi < (int)fbConns.size(); fi++) {
                    if (!fbPaths[fi].empty()) {
                        int c = fbConns[fi];
                        if (hPool.add_path(c, fbPaths[fi].data(), (int)fbPaths[fi].size(), fbDlys[fi], h_decodedCol[c]))
                            totalNewCols++;
                    }
                }
                tFbSum += now_s() - tf0;
            }
        }
        sync_pool_to_gpu(oldArena);
    };

    // Criticality-ordered Gauss-Seidel sub-batch GPU sweep (eliminates simultaneous Jacobi ping-pong!)
    auto sweep_gs_gpu = [&](const std::vector<int32_t>& list, int s, int e, float T, float lambda, float effCap, int nSub) {
        int len = e - s;
        if (len <= 0) return;
        int chunk = std::max(16, (len + nSub - 1) / std::max(1, nSub));
        for (int p = s; p < e; p += chunk) {
            int clen = std::min(chunk, e - p);
            double tw0 = now_s();
            CUDA_CHECK(cudaMemcpy(d_batchConns, list.data() + p, clen * sizeof(int32_t), cudaMemcpyHostToDevice));
            gpu_sweep_kernel<<<(clen + 255) / 256, 256>>>(
                dg, d_batchConns, clen,
                d_poolCount, d_poolOff, d_poolLen, d_poolDelay, d_poolArena, d_poolP,
                T, par.damping, lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.critTemp, par.mixture);
            CUDA_CHECK(cudaDeviceSynchronize());
            tSweepSum += now_s() - tw0;
            double tm0 = now_s();
            rebuild_meanfield_gpu();
            tMfSum += now_s() - tm0;
        }
    };

    printf("GPU_INIT done in %.2fs (htCap=%uM)\n", now_s() - tGpu0, htCap >> 20);
    double tSolve0 = now_s();

    // ---- Round 0: zero-congestion initial columns across all C connections on GPU!
    std::vector<int32_t> allConns(P.C);
    std::iota(allConns.begin(), allConns.end(), 0);
    price_batch_gpu(allConns, 0.0f, par.congCap);
    rebuild_meanfield_gpu();
    int over = 0, overNodes = 0;
    decode_and_mu_gpu(false, over, overNodes);
    double ts0 = now_s();
    float cpd = run_sta(P, connDelay, par, crit);
    CUDA_CHECK(cudaMemcpy(dg.crit, crit.data(), P.C * sizeof(float), cudaMemcpyHostToDevice));
    tStaSum += now_s() - ts0;
    printf("GPU_FEM round=0 T=%.4f lambda=%.2f over=%d overNodes=%d cpd=%.0f pricing=%lld fb=%lld time=%.2fs\n",
           par.T0, par.lambda0, over, overNodes, cpd, totalPricing, totalFallbacks, now_s() - tSolve0);

    // ---- Main GPU FEM Rounds
    float lambda = par.lambda0;
    int bestOver = over, stall = 0;
    int crossSlrConns = 0;
    for (int c = 0; c < P.C; c++) if (P.connSLRFlags[c] != 0) crossSlrConns++;
    int maxRounds = par.rounds + 16;
    std::vector<int32_t> activeList, batchPriceList;
    activeList.reserve(P.C);
    batchPriceList.reserve(par.maxBatch);

    for (int r = 1; r <= maxRounds; r++) {
        if (r > par.rounds && (over <= 500 || stall >= 3)) break;
        float frac = par.rounds == 1 ? 1.0f : std::min(1.0f, (float)(r - 1) / (float)(par.rounds - 1));
        float T = par.T0 * std::pow(par.Tend / par.T0, frac);

        // Compute dynamic femMinCrit (top critReroutePct %)
        float femMinCrit = par.critRerouteMin;
        int doCritReroute = (overNodes > 50) ? 1 : 0;
        if (doCritReroute) {
            std::vector<float> hi;
            for (int c = 0; c < P.C; c++) if (crit[c] > par.critRerouteMin) hi.push_back(crit[c]);
            int cap = std::max(1, (int)(P.C * 0.01f * par.critReroutePct));
            if ((int)hi.size() > cap) {
                std::nth_element(hi.begin(), hi.begin() + cap, hi.end(), std::greater<float>());
                femMinCrit = hi[cap];
            }
        }

        // Identify active + needsPrice connections on GPU
        CUDA_CHECK(cudaMemset(d_congConns, 0, sizeof(int32_t)));
        gpu_check_active_kernel<<<(P.C + 255) / 256, 256>>>(
            dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP, d_decodedCol,
            par.priceTh, par.lazyRatio, femMinCrit, doCritReroute,
            d_isActive, d_needsPrice, d_congConns);
        CUDA_CHECK(cudaMemcpy(h_isActive.data(), d_isActive, P.C, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_needsPrice.data(), d_needsPrice, P.C, cudaMemcpyDeviceToHost));

        activeList.clear();
        for (int c = 0; c < P.C; c++) if (h_isActive[c]) activeList.push_back(c);
        if (par.critFirst && activeList.size() > 1) {
            std::sort(activeList.begin(), activeList.end(), [&](int a, int b) { return crit[a] > crit[b]; });
        }

        float effCap = (overNodes > 500) ? par.congCap : (overNodes > 50 ? 250.0f : 20000.0f);

        // Fast Gauss-Seidel chunked GPU pre-sweep on existing pools (r >= 2)
        if (par.preSweeps > 0 && r >= 2 && !activeList.empty()) {
            int nPreSub = 2;
            sweep_gs_gpu(activeList, 0, (int)activeList.size(), T, lambda, effCap, nPreSub);
            // Re-check needsPrice after pre-sweep
            gpu_check_active_kernel<<<(P.C + 255) / 256, 256>>>(
                dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP, d_decodedCol,
                par.priceTh, par.lazyRatio, femMinCrit, doCritReroute,
                d_isActive, d_needsPrice, d_congConns);
            CUDA_CHECK(cudaMemcpy(h_needsPrice.data(), d_needsPrice, P.C, cudaMemcpyDeviceToHost));
        }

        // Mini-batch GPU pricing + criticality-ordered Gauss-Seidel GPU softmax & mean-field update
        int totAct = (int)activeList.size();
        int bSize = std::max(par.minBatch, std::min(par.maxBatch, (totAct + par.batchDiv - 1) / std::max(1, par.batchDiv)));
        int nSub = (totAct <= 1024) ? 4 : ((totAct <= 8192) ? 2 : 1);
        if (crossSlrConns > 2000 && r >= 4 && over > 500) nSub = std::max(nSub, 4);
        for (int s = 0; s < totAct; s += bSize) {
            int e = std::min(totAct, s + bSize);
            batchPriceList.clear();
            for (int i = s; i < e; i++) {
                int c = activeList[i];
                if (h_needsPrice[c]) batchPriceList.push_back(c);
            }
            if (!batchPriceList.empty()) {
                // Pull latest probabilities from GPU before host pool add_path
                CUDA_CHECK(cudaMemcpy(hPool.prob.data(), d_poolP, (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyDeviceToHost));
                price_batch_gpu(batchPriceList, lambda, effCap);
            }
            sweep_gs_gpu(activeList, s, e, T, lambda, effCap, nSub);
        }

        double td0 = now_s();
        decode_and_mu_gpu(true, over, overNodes);
        hMuEpoch++;
        tDecodeSum += now_s() - td0;

        if (over == 0 || over >= 200 || r % 3 == 0) {
            double ts1 = now_s();
            cpd = run_sta(P, connDelay, par, crit);
            CUDA_CHECK(cudaMemcpy(dg.crit, crit.data(), P.C * sizeof(float), cudaMemcpyHostToDevice));
            tStaSum += now_s() - ts1;
        }

        printf("GPU_FEM round=%d T=%.4f lambda=%.2f over=%d overNodes=%d active=%d cpd=%.0f pricing=%lld newCols=%lld fb=%lld time=%.2fs\n",
               r, T, lambda, over, overNodes, totAct, cpd, totalPricing, totalNewCols, totalFallbacks, now_s() - tSolve0);
        fflush(stdout);

        if (over == 0) break;
        int earlyOver = std::min(300, std::max(5, P.C / 1000));
        if (r >= 15 && over <= earlyOver && stall >= 2) break;
        if (over < bestOver * 0.97f) {
            bestOver = over; stall = 0;
            lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow);
        } else {
            stall++;
            lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow * (1.0f + 0.25f * stall));
        }
    }

    double solveTime = now_s() - tSolve0;
    printf("GPU_FEM_DONE over=%d overNodes=%d cpd=%.0f solve_s=%.2f (t1=%.2fs t2=%.2fs fb=%.2fs sweep=%.2fs mf=%.2fs decode=%.2fs sta=%.2fs) pricing=%lld newCols=%lld t2=%lld fb=%lld\n",
           over, overNodes, cpd, solveTime, tPriceSum, tT2Sum, tFbSum, tSweepSum, tMfSum, tDecodeSum, tStaSum,
           totalPricing, totalNewCols, totalT2, totalFallbacks);
    fflush(stdout);

    // Extract decoded paths into per-connection vectors
    std::vector<std::vector<int32_t>> finalPaths(P.C);
    for (int c = 0; c < P.C; c++) {
        int b = h_decodedCol[c];
        if (b >= 0 && b < hPool.count[c]) {
            int off = hPool.off[c * POOL_MAX + b];
            int len = hPool.len[c * POOL_MAX + b];
            finalPaths[c].assign(&hPool.arena[off], &hPool.arena[off + len]);
        }
    }

    // Ultra-fast (<1s) exact discrete C++ residual polish if 0 < over <= 2000
    // Eliminates slow Java warm-repair while preserving 100% transparent fem_kept accounting!
    if (over > 0 && over <= 2000) {
        double tp0 = now_s();
        int femOver = over;
        CUDA_CHECK(cudaMemcpy(hMu.data(), dg.mu, P.N * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<int32_t> dOcc(P.N, 0);
        std::unordered_map<uint64_t, int32_t> netNodeCnt;
        netNodeCnt.reserve((size_t)P.C * 12);
        auto add_conn_occ = [&](int c, int delta) {
            const auto& path = finalPaths[c];
            int len = (int)path.size();
            if (len <= 0) return;
            int netId = P.connNet[c];
            int sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) {
                int v = path[p];
                uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
                int& cnt = netNodeCnt[k];
                if (delta > 0) {
                    if (cnt == 0) dOcc[v]++;
                    cnt++;
                } else {
                    cnt--;
                    if (cnt == 0) { dOcc[v]--; netNodeCnt.erase(k); }
                }
            }
        };
        for (int c = 0; c < P.C; c++) add_conn_occ(c, +1);

        std::vector<uint8_t> touched(P.C, 0);
        CpuAStarScratch polSc;
        polSc.init(P.N);
        float pPres = 128.0f;
        int curOver = femOver, bestPolOver = femOver, polStall = 0;
        std::vector<std::vector<int32_t>> bestPaths = finalPaths;
        std::vector<float> bestConnDelay = connDelay;
        for (int pit = 1; pit <= 20 && curOver > 0 && (now_s() - tp0) < 15.0; pit++) {
            std::vector<int> cong;
            for (int c = 0; c < P.C; c++) {
                const auto& path = finalPaths[c];
                int len = (int)path.size();
                int sink = P.connSink[c];
                bool hasAlt = P.connAltCount[c] > 0;
                int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
                int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) {
                    if (dOcc[path[p]] > 1) { cong.push_back(c); break; }
                }
            }
            if (cong.empty()) { curOver = 0; break; }
            std::sort(cong.begin(), cong.end(), [&](int a, int b) { return crit[a] > crit[b]; });
            int bbPad = (pit >= 5) ? std::min(6, (pit - 4) * 2) : 0;
            for (int c : cong) {
                add_conn_occ(c, -1);
                int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
                int altS = P.connAltStart[c], altC = P.connAltCount[c];
                int xMin = P.bbXMin[c] - bbPad, xMax = P.bbXMax[c] + bbPad;
                int yMin = P.bbYMin[c] - bbPad, yMax = P.bbYMax[c] + bbPad;
                if (P.maxColX > 0) {
                    if (xMin < 0) xMin = 0;
                    if (xMax > P.maxColX) xMax = P.maxColX;
                }
                uint8_t sinkType = P.nodeType[sink];
                int sinkTile = P.tileAddr[sink];
                int16_t sinkTileX = P.nodeTileX[sink], sinkTileY = P.nodeTileY[sink];
                int16_t sinkBegX = P.begX[sink], sinkBegY = P.begY[sink];
                int8_t connSLR = P.connSLRFlags[c], sinkSLR = P.nodeSLR[sink];
                float cr = crit[c], rawW = 1.0f - cr;
                float wBase = std::max(par.wBaseFloor, rawW);
                float wCong = std::pow(rawW, par.congPower);
                float effC = wCong * ((cr > 0.85f) ? std::min(pPres, 600.0f) : pPres);
                float shareW = std::pow(rawW, par.shareExp);
                float wl = wBase * (1.0f - par.wlWeight), estWl = wBase * par.wlWeight;
                float dlyW = par.dlyBoost * cr * (1.0f - par.timingWeight) * 0.01f;
                float estDlyW = par.dlyBoost * cr * par.timingWeight;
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
                polSc.vis[src] = seq; polSc.g[src] = 0.0f; polSc.prev[src] = -1;
                pq.push({0.0f, src});
                int found = -1, polPops = 0;
                while (!pq.empty() && polPops < 150000) {
                    auto [f, u] = pq.top(); pq.pop();
                    polPops++;
                    if (isTgt(u)) { found = u; break; }
                    float uG = polSc.g[u];
                    bool lp = (P.nodeFlags[u] & 1) != 0;
                    uint8_t uType = P.nodeType[u];
                    int32_t gpTile = (polSc.prev[u] >= 0) ? P.tileAddr[polSc.prev[u]] : -1;
                    for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
                        int ch = P.colIdx[e];
                        if (polSc.vis[ch] == seq) continue;
                        bool tgt = isTgt(ch);
                        if (!tgt) {
                            if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                                    sinkType, sinkTile, sinkTileX, sinkTileY,
                                                    sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
                        }
                        int occV = dOcc[ch];
                        float base = P.baseCost[ch], hist = 1.0f + hMu[ch];
                        float sBase = 1.0f, nodeCost;
                        if (occV == 0) {
                            nodeCost = base * hist * wBase;
                        } else {
                            uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)ch;
                            auto it = netNodeCnt.find(k);
                            int myC = (it != netNodeCnt.end()) ? it->second : 0;
                            float o = (float)(occV - (myC > 0 ? 1 : 0));
                            if (fo > 1 && myC > 0) sBase = 1.0f / (1.0f + shareW * (float)myC);
                            nodeCost = base * hist * (wBase * sBase + effC * sBase * o);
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
                        polSc.vis[ch] = seq; polSc.g[ch] = ng; polSc.prev[ch] = u;
                        if (tgt && ((P.nodeType[ch] >= 5 && P.nodeType[ch] <= 8) || occV == 0)) { found = ch; goto done_pol; }
                        pq.push({nf, ch});
                    }
                }
            done_pol:
                if (found >= 0) {
                    std::vector<int32_t> np;
                    for (int cur = found; cur >= 0; cur = polSc.prev[cur]) np.push_back(cur);
                    if (!np.empty() && np.back() == src) {
                        finalPaths[c] = std::move(np);
                        touched[c] = 1;
                        float d = P.delay[finalPaths[c].back()];
                        for (int i = (int)finalPaths[c].size() - 2; i >= 0; i--) {
                            bool lp = (P.nodeFlags[finalPaths[c][i + 1]] & 1) != 0;
                            bool lc = (P.nodeFlags[finalPaths[c][i]] & 1) != 0;
                            d += P.delay[finalPaths[c][i]] + ((lp && lc) ? 45.0f : 0.0f);
                        }
                        connDelay[c] = d;
                    }
                }
                add_conn_occ(c, +1);
            }
            curOver = 0;
            for (int v = 0; v < P.N; v++) {
                if (dOcc[v] > 1) {
                    curOver += dOcc[v] - 1;
                    hMu[v] += 1.0f * (float)(dOcc[v] - 1);
                }
            }
            pPres = std::min(8000.0f, pPres * 1.6f);
            if (curOver < bestPolOver) {
                bestPolOver = curOver; bestPaths = finalPaths; bestConnDelay = connDelay; polStall = 0;
            } else if (++polStall >= 4) break;
        }
        if (curOver > bestPolOver) {
            finalPaths = std::move(bestPaths);
            connDelay = std::move(bestConnDelay);
            curOver = bestPolOver;
        }
        int polCnt = 0;
        for (int c = 0; c < P.C; c++) if (touched[c]) polCnt++;
        cpd = run_sta(P, connDelay, par, crit);
        printf("GPU_POLISH fem_over=%d final_over=%d polished_conns=%d fem_kept=%.4f%% cpd=%.0f polish_s=%.2f total_solve_s=%.2f\n",
               femOver, curOver, polCnt, 100.0 * (P.C - polCnt) / std::max(1, P.C), cpd,
               now_s() - tp0, now_s() - tSolve0);
    }

    // Export final routes to routes.bin
    FILE* fout = fopen(routesPath, "wb");
    if (!fout) { perror(routesPath); return 1; }
    std::vector<int32_t> routeOff(P.C + 1, 0), routeNodes;
    routeNodes.reserve((size_t)P.C * 20);
    for (int c = 0; c < P.C; c++) {
        routeOff[c] = (int32_t)routeNodes.size();
        const auto& fp = finalPaths[c];
        routeNodes.insert(routeNodes.end(), fp.begin(), fp.end());
    }
    routeOff[P.C] = (int32_t)routeNodes.size();
    int32_t rmagic = 0x52544531, L = (int32_t)routeNodes.size();
    fwrite(&rmagic, 4, 1, fout);
    fwrite(&P.C, 4, 1, fout);
    fwrite(&L, 4, 1, fout);
    fwrite(routeOff.data(), 4, P.C + 1, fout);
    fwrite(routeNodes.data(), 4, L, fout);
    fclose(fout);
    printf("WROTE %s (C=%d L=%d) total_s=%.2f\n", routesPath, P.C, L, now_s() - tLoad0);
    return 0;
}
