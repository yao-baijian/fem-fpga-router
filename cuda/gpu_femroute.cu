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
#include <unordered_set>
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
// Tier-0 GPU 1-Thread/Conn Short-BB A* Kernel (v0.21b):
// 8,192 concurrent threads (128 blocks x 64 threads) x 2,048 hash x 1,024 heap (~320 MB VRAM)
// Absorbs 75-90% of short/medium connections at 8x concurrency; overflows hand off zero-sync to Tier-1 warps!
static constexpr int T0_THREADS   = 8192;
static constexpr int T0_BLOCK     = 64;
static constexpr int T0_HASH_BITS = 11;
static constexpr int T0_HASH_CAP  = 1 << T0_HASH_BITS;
static constexpr int T0_HEAP_CAP  = 1024;
// Tier-1 GPU: 1024 warps x 32768 hash x 16384 heap (~640 MB VRAM) -> handles medium/long Tier-0 overflows!
#ifndef T1_WARPS_CFG
#define T1_WARPS_CFG 1024
#endif
static constexpr int T1_WARPS = T1_WARPS_CFG;
static constexpr int T1_HASH_BITS = 15;
static constexpr int T1_HASH_CAP  = 1 << T1_HASH_BITS;
static constexpr int T1_HEAP_CAP  = 16384;
// Tier-1.5 GPU Large-Budget Warp Kernel: 128 warps x 131k hash x 65k heap (~336 MB VRAM)
// Absorbs 90%+ of Tier-1 overflows directly on GPU before ever touching PCIe gather / CPU OpenMP!
static constexpr int T15_WARPS     = 128;
static constexpr int T15_HASH_BITS = 17;
static constexpr int T15_HASH_CAP  = 1 << T15_HASH_BITS;
static constexpr int T15_HEAP_CAP  = 65536;
static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int MAX_PATH_LEN = 384;

struct Params {
    int rounds = 28;
    int batchDiv = 12;
    int minBatch = 2048;
    int maxBatch = 32768;
    float T0 = 0.4f;
    float Tend = 0.01f;
    float damping = 0.75f;
    float lambda0 = 0.5f;
    float lambdaGrow = 1.65f;
    float lambdaMax = 20000.0f;
    float congCap = 35.0f;
    float midCap  = 65.0f;
    float lowCap  = 120.0f;
    float eta     = 1.0f;
    float husEta  = 2.0f;
    float muMax   = -1.0f; // auto: 60.0 on deepTiming, 12.0 on normal
    float polPres0 = 64.0f;
    float reqPsOverride = -1.0f;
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
    int useT0 = 0;       // v0.21b ablation: Tier-0 1-thread/conn (disabled by default; suffers SIMT divergence)
    int t0MaxPop = 512;  // v0.21b ablation: Tier-0 pop budget
    int maxPop = 3000;   // v0.21: optimal GPU Tier-1 pop cap (3000 cuts GPU warp tail latency 2.67x; >3k offloads to 48t Xeon DirectAStarTable)
    int critPolish = 1;
    int critPolRounds = 10;
    float critPolMinCrit = 0.78f;
    float critPolMaxS = 6.0f;
    int noShare = 0;      // ablation: disable intra-net sharing discount & net-level deduplication
    int frozenPool = 0;   // ablation: freeze column generation after round N (0 = disabled)
    int jacobi = 0;       // ablation: synchronous Jacobi sweep (1 batch, 1 sub-batch, no pre-sweep)
    int noPolish = 0;     // ablation: skip L2 C++ polish and push-aside timing polish
    int useT15 = 0;       // v0.21c ablation: Tier-1.5 GPU (off by default; 48t Xeon DirectAStarTable is faster on >8k tails)
    int t15MaxPop = 32000;// v0.21c: Tier-1.5 GPU pop budget before CPU Tier-2 fallback
    int t15MinBatch = 48; // v0.20: min Tier-1 overflow count to invoke Tier-1.5 GPU (tiny tails stay on low-latency Xeon OpenMP)
    int legalMaxIter = 80;// v0.20: max negotiated PathFinder escalation iterations for C++ 0-overlap legalizer
    float legalTimeSec = 60.0f; // v0.20: wall-clock cap for C++ 0-overlap legalizer
    int solverType = 0;   // v0.20: pluggable matrix-free inner solver: 0=fem, 1=simcim, 2=dsb, 3=potts_sa
    int solverSteps = 8;  // v0.20: inner matrix-free dynamics steps per sweep for simcim/dsb (4 for potts_sa)
    int annealMode = 2;   // v0.21: 2=inv (inverse beta / linear T, default), 0=exp (geometric), 1=lin (linear beta)
    int exactGrad = 0;    // P1 ablation: 1=exact h_cv+add mu, 3=exact h_cv+mult (1+mu), 4=surrogate sigma_cv+add mu
    int quadLoss = 0;     // P1 ablation: hinge-quadratic (S_v - 1)_+^2 instead of exact pairwise Phi_pair
    const char* dumpPreCrit = nullptr; // S6 paired ablation: dump Layer-2 snapshot before Push-Aside polish
    int poolK = 6;        // P1 ablation: dynamic path-simplex pool cap K in [1..POOL_MAX]
    int noHUS = 0;        // P1 ablation: disable deep-timing HUS caps
    int critPolMaxOver = 16; // v17: push-aside overlap gate (default 16)
    float fbHeur = 1.00f;    // v18e: exact A* on <1% Tier-2 overflow stragglers (zero timing loss!)
    int cpuMaxPop = 120000;  // v18e: cap single-straggler OpenMP stall (r < 16; >=180k for r >= 16)
    int lptGpu = 1;          // v18d: LPT bounding-box sort before GPU warp kernel
    float t1Heur = 1.00f;    // v18d: exact 1.0 GPU Tier-1 A* heuristic (ablatable via --t1Heur)
    int t1HeurEnd = 14;      // v18d: round at which GPU Tier-1 switches to exact 1.0 heuristic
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
    int32_t  *htZero; // exact zero-count of branches with x_cv >= 1 - 1e-6 for singularity-free h_cv
    int32_t  *htActiveList;
    int32_t  *htActiveCount;
    int32_t  *htEpochPtr; // v0.21: device-resident epoch scalar for zero-param CUDA Graph replay!
    int32_t   gradMode; // 0 = default surrogate Eq.(6), 1 = exact FEM gradient h_cv, 2 = quadLoss (S_v-1)_+^2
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
__device__ __forceinline__ void lookup_net_node_full(
    const DevGraph& dg, int32_t netId, int32_t node, float& qiv, float& Siv, float& Liv, int32_t& zc)
{
    uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)node;
    uint32_t slot = mix64_to_32(key) & dg.htMask;
    int32_t ep = *dg.htEpochPtr;
    for (int step = 0; step < 32; step++) {
        if (dg.htEp[slot] != ep) { qiv = 0.0f; Siv = 0.0f; Liv = 0.0f; zc = 0; return; }
        if (dg.htKey[slot] == key) { qiv = dg.htQ[slot]; Siv = dg.htS[slot]; Liv = dg.htL[slot]; zc = dg.htZero[slot]; return; }
        slot = (slot + 1) & dg.htMask;
    }
    qiv = 0.0f; Siv = 0.0f; Liv = 0.0f; zc = 0;
}
__device__ __forceinline__ void lookup_net_node(
    const DevGraph& dg, int32_t netId, int32_t node, float& qiv, float& Siv)
{
    float Liv; int32_t zc;
    lookup_net_node_full(dg, netId, node, qiv, Siv, Liv, zc);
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
    bool applyBias, float biasCoeff, float netXC, float netYC,
    uint64_t ownBloom = ~0ULL)
{
    float sq = dg.sumQ[v];
    float base = dg.baseCost[v];
    float hist = 1.0f + dg.mu[v];
    float nodeCost;
    float sBase = 1.0f;
    if (sq <= 1e-7f) {
        // 95%+ hot path: ZERO hash table probes!
        nodeCost = (dg.gradMode == 1 || dg.gradMode == 4) ? (base * wBase + dg.mu[v]) : (base * hist * wBase);
    } else if (shareW < 0.0f) {
        // Ablation --noShare=1: ignore net-level deduplication and intra-net sharing discount
        nodeCost = base * hist * (wBase + effCong * sq);
    } else if (dg.gradMode == 1 || dg.gradMode == 3) {
        // P1/S6 Ablation: exact O(1) singularity-free chain-rule factor h_cv (1=additive mu, 3=multiplicative 1+mu)
        float qiv, Siv, Liv; int32_t zc;
        lookup_net_node_full(dg, netId, v, qiv, Siv, Liv, zc);
        float o = fmaxf(0.0f, sq - qiv);
        uint32_t bbit = ((uint32_t)v * 2654435761u) >> 26;
        float xcv = (Siv > 1e-6f && ((ownBloom >> bbit) & 1ULL))
            ? lookup_conn_x(c, v, sink, hasAlt, poolCount, poolOff, poolLen, poolArena, poolP) : 0.0f;
        float h_cv = 1.0f;
        if (zc == 0) {
            h_cv = expf(Liv) / fmaxf(1e-6f, 1.0f - xcv);
            if (h_cv > 1.0f) h_cv = 1.0f;
        } else if (zc == 1 && xcv >= 1.0f - 1e-6f) {
            h_cv = expf(Liv);
        } else {
            h_cv = 0.0f;
        }
        sBase = h_cv;
        nodeCost = (dg.gradMode == 3)
            ? (base * hist * (wBase * h_cv + effCong * h_cv * o))
            : (base * wBase + base * h_cv * (effCong * o + dg.mu[v] * wBase));
    } else {
        float qiv, Siv;
        lookup_net_node(dg, netId, v, qiv, Siv);
        float o = (dg.gradMode == 2) ? (2.0f * fmaxf(0.0f, sq - 1.0f)) : fmaxf(0.0f, sq - qiv);
        if (fo > 1 && Siv > 1e-6f) {
            uint32_t bbit = ((uint32_t)v * 2654435761u) >> 26;
            float xcv = ((ownBloom >> bbit) & 1ULL)
                ? lookup_conn_x(c, v, sink, hasAlt, poolCount, poolOff, poolLen, poolArena, poolP) : 0.0f;
            float sOther = Siv - xcv;
            if (sOther > 1e-6f) sBase = 1.0f / (1.0f + shareW * sOther);
        }
        nodeCost = (dg.gradMode == 4)
            ? (base * wBase * sBase + base * sBase * (effCong * o + dg.mu[v] * wBase))
            : (base * hist * (wBase * sBase + effCong * sBase * o));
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

// Read-only 32-lane parallel visited check (100% lossless pre-filter before price_node_dev & serial lane-0 insert!)
template<int T_HASH_BITS>
__device__ __forceinline__ bool warp_ht_contains(
    const int32_t* __restrict__ wKey, const int32_t* __restrict__ wSeq, int32_t seq, int32_t node)
{
    constexpr uint32_t HMASK = (1u << T_HASH_BITS) - 1u;
    uint32_t h = ((uint32_t)node * 2654435761u) & HMASK;
    for (int step = 0; step < 256; step++) {
        uint32_t s = (h + step) & HMASK;
        if (wSeq[s] != seq) return false;
        if (wKey[s] == node) return true;
    }
    return false;
}

// ------------------------------------------------------------------ Kernel 0: Tier-0 1-Thread/Conn Short-BB GPU A* (v0.21b)
template<int T_NUM_THREADS, int T_HASH_BITS, int T_HEAP_CAP>
__global__ void gpu_price_thread_kernel(
    DevGraph dg,
    const int32_t* __restrict__ batchConns, int batchSize,
    int32_t* __restrict__ gNext,
    // Pool state (read-only for exact sOther = Siv - xcv)
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const int32_t* __restrict__ poolArena,
    const float*   __restrict__ poolP,
    // Per-thread pre-allocated workspace
    int32_t* __restrict__ allWKey, int32_t* __restrict__ allWSeq,
    float*   __restrict__ allWG,   int32_t* __restrict__ allWPrev,
    int32_t* __restrict__ allHSlot, float*  __restrict__ allHF,
    int32_t* __restrict__ thrSeqArr,
    // Output paths (shared with Tier-1)
    int32_t* __restrict__ outCompact,
    int32_t* __restrict__ outOff,
    int32_t* __restrict__ outTotalLen,
    int outCompactCap,
    int32_t* __restrict__ outLens,
    float*   __restrict__ outDelays,
    // Zero-sync overflow handoff list to Tier-1 warps
    int32_t* __restrict__ t1List,
    int32_t* __restrict__ t1Count,
    // Scalar params
    float lambda, float congCap, float dlyBoost, float congPower, float wBaseFloor,
    float wlWeight, float timingWeight, float shareExp, int useBias, int t0MaxPop, float t1Heur)
{
    constexpr int T_HASH_CAP = 1 << T_HASH_BITS;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= T_NUM_THREADS) return;

    int32_t* wKey  = allWKey  + (size_t)tid * T_HASH_CAP;
    int32_t* wSeq  = allWSeq  + (size_t)tid * T_HASH_CAP;
    float*   wG    = allWG    + (size_t)tid * T_HASH_CAP;
    int32_t* wPrev = allWPrev + (size_t)tid * T_HASH_CAP;
    int32_t* hSlot = allHSlot + (size_t)tid * T_HEAP_CAP;
    float*   hF    = allHF    + (size_t)tid * T_HEAP_CAP;

    int32_t seq = thrSeqArr[tid];
    const float oneMinusWl = 1.0f - wlWeight;
    const float oneMinusTm = 1.0f - timingWeight;

    while (true) {
        int bIdx = atomicAdd(gNext, 1);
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
        float effCong = wCong * (congCap > 0.0f ? fminf(congCap, lambda) : lambda);
        float shareW = (shareExp < 0.0f) ? -1.0f : powf(rawW, shareExp);
        float wl = wBase * oneMinusWl;
        float estWl = wBase * wlWeight;
        float dlyW = dlyBoost * crit * oneMinusTm * 0.01f;
        float estDlyW = dlyBoost * crit * timingWeight;

        int32_t fo = dg.netFanout[netId];
        int32_t dHpwl = dg.netDoubleHpwl[netId];
        bool applyBias = (useBias != 0) && (fo > 1) && (dHpwl > 0);
        float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
        float netXC = dg.netXCenter[netId], netYC = dg.netYCenter[netId];

        uint64_t ownBloom = 0ULL;
        if (fo > 1) {
            int pCnt = poolCount[c];
            int pBase = c * POOL_MAX;
            for (int k = 0; k < pCnt; k++) {
                if (poolP[pBase + k] <= 1e-6f) continue;
                int off = poolOff[pBase + k], len = poolLen[pBase + k];
                int uS = (len >= 2 && poolArena[off] == sink && altCount == 0) ? 1 : 0;
                int uE = (len >= 2 && poolArena[off] == sink && altCount == 0) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) {
                    uint32_t bit = ((uint32_t)poolArena[off + p] * 2654435761u) >> 26;
                    ownBloom |= (1ULL << bit);
                }
            }
        }

        seq++;
        if (seq >= 2000000000) seq = 1;
        int hSize = 0;
        int popped = 0;
        int32_t foundSlot = -1;
        bool overflowed = false;

        bool isNew0 = false;
        int32_t s0 = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, src, isNew0);
        wG[s0] = 0.0f;
        wPrev[s0] = -1;
        heap_push_dev<T_HEAP_CAP>(hSlot, hF, hSize, s0, 0.0f);

        while (hSize > 0 && !overflowed && foundSlot < 0) {
            if (popped >= t0MaxPop) {
                overflowed = true;
                break;
            }
            int32_t uSlot = heap_pop_dev(hSlot, hF, hSize);
            popped++;
            int32_t u = wKey[uSlot];
            float uG = wG[uSlot];
            if (is_target_dev(u, sink, altStart, altCount, dg.connAltSinks)) {
                foundSlot = uSlot;
                break;
            }
            int32_t pSlot = wPrev[uSlot];
            int32_t gpTile = (pSlot >= 0) ? dg.tileAddr[wKey[pSlot]] : -1;
            int32_t rStart = dg.rowPtr[u];
            int32_t rEnd   = dg.rowPtr[u + 1];
            bool longParent = (dg.nodeFlags[u] & 1) != 0;
            uint8_t uType = dg.nodeType[u];

            for (int ei = rStart; ei < rEnd; ei++) {
                int32_t child = dg.colIdx[ei];
                bool isTgt = is_target_dev(child, sink, altStart, altCount, dg.connAltSinks);
                bool valid = false;
                bool earlyT = false;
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
                if (!valid) continue;
                if (earlyT) {
                    bool isNew = false;
                    int32_t cs = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, child, isNew);
                    if (cs >= 0 && isNew) {
                        wG[cs] = uG;
                        wPrev[cs] = uSlot;
                        foundSlot = cs;
                    } else if (cs < 0) {
                        overflowed = true;
                    }
                    break;
                }
                float pc = price_node_dev(dg, child, c, netId, fo, sink, altCount > 0,
                                          poolCount, poolOff, poolLen, poolArena, poolP,
                                          wBase, effCong, wl, shareW,
                                          applyBias, biasCoeff, netXC, netYC, ownBloom);
                float extra = (longParent && ((dg.nodeFlags[child] & 1) != 0)) ? 45.0f : 0.0f;
                float newG = uG + pc + dlyW * (dg.delay[child] + extra);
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
                float newF = newG + t1Heur * (estWl * (float)(dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy));
                bool isNew = false;
                int32_t cs = warp_ht_insert<T_HASH_BITS>(wKey, wSeq, seq, child, isNew);
                if (cs < 0) {
                    overflowed = true;
                    break;
                } else if (isNew) {
                    wG[cs] = newG;
                    wPrev[cs] = uSlot;
                    if (!heap_push_dev<T_HEAP_CAP>(hSlot, hF, hSize, cs, newF)) {
                        overflowed = true;
                        break;
                    }
                }
            }
        }

        if (foundSlot >= 0 && !overflowed) {
            // Reuse dead hSlot buffer (cap 1024 >= MAX_PATH_LEN) for zero-shared-mem path backtracking!
            int len = 0;
            int32_t cur = foundSlot;
            while (cur >= 0 && len < MAX_PATH_LEN) {
                hSlot[len++] = wKey[cur];
                cur = wPrev[cur];
            }
            if (cur >= 0 || len == 0 || hSlot[len - 1] != src) {
                overflowed = true;
            } else {
                int32_t pos = atomicAdd(outTotalLen, len);
                if (pos + len > outCompactCap) {
                    overflowed = true;
                } else {
                    for (int i = 0; i < len; i++) outCompact[pos + i] = hSlot[i];
                    float d = dg.delay[hSlot[len - 1]];
                    for (int i = len - 2; i >= 0; i--) {
                        bool lp = (dg.nodeFlags[hSlot[i + 1]] & 1) != 0;
                        bool lc = (dg.nodeFlags[hSlot[i]] & 1) != 0;
                        d += dg.delay[hSlot[i]] + ((lp && lc) ? 45.0f : 0.0f);
                    }
                    outOff[bIdx] = pos;
                    outLens[bIdx] = len;
                    outDelays[bIdx] = d;
                }
            }
        }
        if (overflowed) {
            int t1Pos = atomicAdd(t1Count, 1);
            t1List[t1Pos] = bIdx;
            outLens[bIdx] = -1;
        } else if (foundSlot < 0) {
            outLens[bIdx] = 0;
        }
    }
    thrSeqArr[tid] = seq;
}

// ------------------------------------------------------------------ Kernel 1: Two-Tier Warp-Cooperative GPU A*
template<int T_NUM_WARPS, int T_HASH_BITS, int T_HEAP_CAP>
__global__ void gpu_price_warp_kernel(
    DevGraph dg,
    const int32_t* __restrict__ batchConns, int batchSize,
    const int32_t* __restrict__ t1List,
    const int32_t* __restrict__ t1CountPtr,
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
    // Output paths (compact variable-length buffer + per-conn offset)
    int32_t* __restrict__ outCompact,
    int32_t* __restrict__ outOff,
    int32_t* __restrict__ outTotalLen,
    int outCompactCap,
    int32_t* __restrict__ outLens,
    float*   __restrict__ outDelays,
    // Optional zero-sync overflow handoff list to next GPU tier (Tier-1 -> Tier-1.5)
    int32_t* __restrict__ nextList,
    int32_t* __restrict__ nextCount,
    // Scalar params
    float lambda, float congCap, float dlyBoost, float congPower, float wBaseFloor,
    float wlWeight, float timingWeight, float shareExp, int useBias, int maxPop, float t1Heur)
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
    const int activeN = (t1CountPtr != nullptr) ? (*t1CountPtr) : batchSize;
    if (activeN <= 0) return;

    while (true) {
        int pos = 0;
        if (lane == 0) pos = atomicAdd(gNext, 1);
        pos = __shfl_sync(0xffffffff, pos, 0);
        if (pos >= activeN) break;
        int bIdx = (t1List != nullptr) ? t1List[pos] : pos;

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
        float shareW = (shareExp < 0.0f) ? -1.0f : powf(rawW, shareExp);
        float wl = wBase * oneMinusWl;
        float estWl = wBase * wlWeight;
        float dlyW = dlyBoost * crit * oneMinusTm * 0.01f;
        float estDlyW = dlyBoost * crit * timingWeight;
        float effT1Heur = t1Heur;

        int32_t fo = dg.netFanout[netId];
        int32_t dHpwl = dg.netDoubleHpwl[netId];
        bool applyBias = (useBias != 0) && (fo > 1) && (dHpwl > 0);
        float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
        float netXC = dg.netXCenter[netId], netYC = dg.netYCenter[netId];

        // 64-bit register Bloom filter of connection c's own pool nodes (computed once in ~5 cycles across 32 lanes!)
        uint64_t ownBloom = 0ULL;
        if (fo > 1) {
            int pCnt = poolCount[c];
            int pBase = c * POOL_MAX;
            uint32_t bLo = 0u, bHi = 0u;
            for (int k = 0; k < pCnt; k++) {
                if (poolP[pBase + k] <= 1e-6f) continue;
                int off = poolOff[pBase + k], len = poolLen[pBase + k];
                int uS = (len >= 2 && poolArena[off] == sink && altCount == 0) ? 1 : 0;
                int uE = (len >= 2 && poolArena[off] == sink && altCount == 0) ? (len - 1) : len;
                for (int p = uS + lane; p < uE; p += 32) {
                    uint32_t bit = ((uint32_t)poolArena[off + p] * 2654435761u) >> 26;
                    if (bit < 32u) bLo |= (1u << bit);
                    else           bHi |= (1u << (bit - 32u));
                }
            }
            for (int d = 16; d > 0; d >>= 1) {
                bLo |= __shfl_xor_sync(0xffffffff, bLo, d);
                bHi |= __shfl_xor_sync(0xffffffff, bHi, d);
            }
            ownBloom = ((uint64_t)bHi << 32) | (uint64_t)bLo;
        }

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
                    if (valid && !earlyT) {
                        float pc = price_node_dev(dg, child, c, netId, fo, sink, altCount > 0,
                                                  poolCount, poolOff, poolLen, poolArena, poolP,
                                                  wBase, effCong, wl, shareW,
                                                  applyBias, biasCoeff, netXC, netYC, ownBloom);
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
                        newF = newG + effT1Heur * (estWl * (float)(dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy));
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
                __shared__ int32_t sTmpPath[WARPS_PER_BLOCK][MAX_PATH_LEN];
                int32_t* tmpPath = sTmpPath[threadIdx.x >> 5];
                int len = 0;
                int32_t cur = foundSlot;
                while (cur >= 0 && len < MAX_PATH_LEN) {
                    tmpPath[len++] = wKey[cur];
                    cur = wPrev[cur];
                }
                if (cur >= 0 || len == 0 || tmpPath[len - 1] != src) {
                    outLens[bIdx] = -1; // path too long -> CPU fallback
                } else {
                    int32_t pos = atomicAdd(outTotalLen, len);
                    if (pos + len > outCompactCap) {
                        outLens[bIdx] = -1;
                    } else {
                        for (int i = 0; i < len; i++) outCompact[pos + i] = tmpPath[i];
                        float d = dg.delay[tmpPath[len - 1]];
                        for (int i = len - 2; i >= 0; i--) {
                            bool lp = (dg.nodeFlags[tmpPath[i + 1]] & 1) != 0;
                            bool lc = (dg.nodeFlags[tmpPath[i]] & 1) != 0;
                            d += dg.delay[tmpPath[i]] + ((lp && lc) ? 45.0f : 0.0f);
                        }
                        outOff[bIdx] = pos;
                        outLens[bIdx] = len;
                        outDelays[bIdx] = d;
                    }
                }
            } else {
                if (overflowed) {
                    outLens[bIdx] = -1;
                    if (nextList != nullptr && nextCount != nullptr) {
                        int np = atomicAdd(nextCount, 1);
                        nextList[np] = bIdx;
                    }
                } else {
                    outLens[bIdx] = 0;
                }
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
    float shareW = (shareExp < 0.0f) ? -1.0f : powf(rawW, shareExp);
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

// Fast counter-based ARX hash PRNG (inspired by traffic_606k_mf_pack FastGaussian1xt)
__device__ __forceinline__ uint32_t arx_hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// ------------------------------------------------------------------ Kernel 2b: Pluggable Matrix-Free Ising/Potts Solvers
// solverType: 1 = Matrix-Free SimCIM, 2 = Matrix-Free dSB (Discrete Simulated Bifurcation), 3 = Matrix-Free Potts-SA
__global__ void gpu_ising_step_kernel(
    DevGraph dg,
    const int32_t* __restrict__ activeConns, int activeSize,
    const int32_t* __restrict__ poolCount,
    const int32_t* __restrict__ poolOff,
    const int32_t* __restrict__ poolLen,
    const float*   __restrict__ poolDelay,
    const int32_t* __restrict__ poolArena,
    float*         __restrict__ poolP,
    float*         __restrict__ spinX,      // [C * POOL_MAX] continuous spins in [-1, 1] (SimCIM / dSB)
    float*         __restrict__ spinY,      // [C * POOL_MAX] momenta (dSB)
    int solverType, uint32_t stepSeed, float frac,
    float T, float lambda, float dlyBoost, float congPower,
    float wBaseFloor, float wlWeight, float timingWeight, float shareExp,
    int useBias, int critTemp)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= activeSize) return;
    int32_t c = activeConns[idx];
    int n = poolCount[c];
    int baseSlot = c * POOL_MAX;
    if (n <= 1) {
        if (n == 1) {
            poolP[baseSlot] = 1.0f;
            if (spinX) spinX[baseSlot] = 1.0f;
            if (spinY) spinY[baseSlot] = 0.0f;
        }
        return;
    }

    int32_t netId = dg.connNet[c];
    int32_t sink = dg.connSink[c];
    bool hasAlt = dg.connAltCount[c] > 0;
    float crit = dg.crit[c];
    float rawW = 1.0f - crit;
    float wBase = fmaxf(wBaseFloor, rawW);
    float wCong = powf(rawW, congPower);
    float effCong = wCong * lambda;
    float shareW = (shareExp < 0.0f) ? -1.0f : powf(rawW, shareExp);
    float wl = wBase * (1.0f - wlWeight);
    float dlyW = dlyBoost * crit * (1.0f - timingWeight) * 0.01f;
    int32_t fo = dg.netFanout[netId];
    int32_t dHpwl = dg.netDoubleHpwl[netId];
    bool applyBias = (useBias != 0) && (fo > 1) && (dHpwl > 0);
    float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
    float netXC = dg.netXCenter[netId], netYC = dg.netYCenter[netId];

    float costs[POOL_MAX];
    float mn = 1e30f, mx = -1e30f;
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
        if (cost > mx) mx = cost;
    }

    float Tc = critTemp ? fmaxf(1e-4f, T * (1.0f - crit)) : T;

    if (solverType == 3) {
        // Matrix-Free Potts Simulated Annealing (exact hard one-hot Metropolis-Hastings!)
        int curK = 0;
        float bestP = poolP[baseSlot];
        for (int k = 1; k < n; k++) {
            if (poolP[baseSlot + k] > bestP) { bestP = poolP[baseSlot + k]; curK = k; }
        }
        uint32_t h1 = arx_hash32((uint32_t)c ^ (stepSeed * 2654435761u));
        uint32_t h2 = arx_hash32(h1 ^ 0x9e3779b9u);
        int propK = (curK + 1 + (int)(h1 % (uint32_t)(n - 1))) % n;
        float dE = costs[propK] - costs[curK];
        float u = ((float)(h2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        int newK = curK;
        if (dE <= 0.0f || u < expf(-dE / Tc)) newK = propK;
        for (int k = 0; k < n; k++) poolP[baseSlot + k] = (k == newK) ? 1.0f : 0.0f;
        return;
    }

    // Continuous spin solvers: 1 = Matrix-Free SimCIM, 2 = Matrix-Free dSB
    float scale = fmaxf(0.5f, 0.5f * (mx - mn) + Tc);
    float invScale = 1.0f / scale;
    float sCur[POOL_MAX];
    float sumX = 0.0f, sumDisc = 0.0f;
    for (int k = 0; k < n; k++) {
        float sx = spinX[baseSlot + k];
        if (sx < -1.5f) {
            sx = 2.0f * poolP[baseSlot + k] - 1.0f;
            spinX[baseSlot + k] = sx;
            if (spinY) spinY[baseSlot + k] = 0.0f;
        }
        sCur[k] = sx;
        sumX += 0.5f * (sx + 1.0f);
        if (sx >= 0.0f) sumDisc += 1.0f;
    }

    float pump = 1.1f * frac;
    float dt = (solverType == 1) ? 0.5f : 0.35f;
    float sigma = 0.010101525f; // sqrt(0.5) / 70.0 (locked TrafficSim SimCIM noise amplitude)
    float sumW = 0.0f;
    int bestK = 0;
    float bestS = -1e30f;

    for (int k = 0; k < n; k++) {
        float gn = (costs[k] - mn) * invScale;
        float sx = sCur[k];
        if (solverType == 1) {
            // Matrix-Free SimCIM Euler step with one-hot quadratic penalty P_oh = 2.0
            float fld = -gn - 2.0f * (sumX - 1.0f);
            uint32_t h1 = arx_hash32(((uint32_t)c * 7u + (uint32_t)k) ^ (stepSeed * 2654435761u));
            uint32_t h2 = arx_hash32(h1 ^ 0x85ebca6bu);
            float u1 = ((float)(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
            float u2 = ((float)(h2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
            float eta = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
            sx = sx + dt * ((pump - 1.0f) * sx + fld) + sigma * sqrtf(sx * sx + 0.5f) * eta;
            sx = fminf(1.0f, fmaxf(-1.0f, sx));
            spinX[baseSlot + k] = sx;
        } else {
            // Matrix-Free Discrete Simulated Bifurcation (dSB, Goto et al. 2021)
            float fld = -gn - 2.0f * (sumDisc - 1.0f);
            float sy = spinY[baseSlot + k];
            sy = sy + dt * (-(1.0f - frac) * sx + fld);
            sx = sx + dt * sy;
            if (sx > 1.0f) { sx = 1.0f; sy = 0.0f; }
            else if (sx < -1.0f) { sx = -1.0f; sy = 0.0f; }
            spinX[baseSlot + k] = sx;
            spinY[baseSlot + k] = sy;
        }
        if (sx > bestS) { bestS = sx; bestK = k; }
        float w = fmaxf(0.0f, 0.5f * (sx + 1.0f));
        poolP[baseSlot + k] = w;
        sumW += w;
    }
    if (sumW > 1e-6f) {
        float invW = 1.0f / sumW;
        for (int k = 0; k < n; k++) poolP[baseSlot + k] *= invW;
    } else {
        for (int k = 0; k < n; k++) poolP[baseSlot + k] = (k == bestK) ? 1.0f : 0.0f;
    }
}

// ------------------------------------------------------------------ Kernel 3: GPU Mean-Field Rebuild
__global__ void gpu_bump_epoch_kernel(int32_t* epPtr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (*epPtr)++;
}

__device__ __forceinline__ int32_t ht_get_or_insert(DevGraph& dg, int32_t netId, int32_t node) {
    uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)node;
    uint32_t slot = mix64_to_32(key) & dg.htMask;
    int32_t ep = *dg.htEpochPtr;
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
            dg.htZero[slot] = 0;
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
        bool isOne = (pk >= 1.0f - 1e-6f);
        float lx = isOne ? 0.0f : log1pf(-pk);
        int off = poolOff[baseSlot + activeK];
        int len = poolLen[baseSlot + activeK];
        int uStart = (len >= 2 && poolArena[off] == sink && !hasAlt) ? 1 : 0;
        int uEnd   = (len >= 2 && poolArena[off] == sink && !hasAlt) ? (len - 1) : len;
        for (int p = uStart; p < uEnd; p++) {
            int32_t v = poolArena[off + p];
            int32_t s = ht_get_or_insert(dg, netId, v);
            if (s >= 0) {
                if (isOne) atomicAdd(&dg.htZero[s], 1);
                else atomicAdd(&dg.htL[s], lx);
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
        bool isOne = (uX[j] >= 1.0f - 1e-6f);
        float lx = isOne ? 0.0f : log1pf(-uX[j]);
        int32_t s = ht_get_or_insert(dg, netId, uNodes[j]);
        if (s >= 0) {
            if (isOne) atomicAdd(&dg.htZero[s], 1);
            else atomicAdd(&dg.htL[s], lx);
            atomicAdd(&dg.htS[s], uX[j]);
        }
    }
}

__global__ void gpu_finalize_meanfield_kernel(DevGraph dg) {
    int activeSlots = *dg.htActiveCount;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < activeSlots; i += stride) {
        int32_t s = dg.htActiveList[i];
        int32_t v = (int32_t)(dg.htKey[s] & 0xFFFFFFFFULL);
        float L = dg.htL[s];
        float q = (dg.htZero[s] > 0) ? 1.0f : (1.0f - expf(L));
        dg.htQ[s] = q;
        atomicAdd(&dg.sumQ[v], q);
        atomicAdd(&dg.G[v], L);
    }
}

__global__ void gpu_clear_meanfield_nodes_kernel(DevGraph dg) {
    int prevActSlots = *dg.htActiveCount;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < prevActSlots; i += stride) {
        int32_t s = dg.htActiveList[i];
        int32_t v = (int32_t)(dg.htKey[s] & 0xFFFFFFFFULL);
        dg.sumQ[v] = 0.0f;
        dg.G[v] = 0.0f;
    }
}

__global__ void gpu_patch_pool_kernel(
    int nDirty,
    const int32_t*  __restrict__ dirtyConns,
    const int32_t*  __restrict__ dirtyCnt,
    const int32_t*  __restrict__ dirtyOff,
    const int32_t*  __restrict__ dirtyLen,
    const float*    __restrict__ dirtyDly,
    const float*    __restrict__ dirtyProb,
    const uint64_t* __restrict__ dirtyHash,
    int32_t*  __restrict__ poolCount,
    int32_t*  __restrict__ poolOff,
    int32_t*  __restrict__ poolLen,
    float*    __restrict__ poolDelay,
    float*    __restrict__ poolP,
    uint64_t* __restrict__ poolHash)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nDirty) return;
    int c = dirtyConns[i];
    int cnt = dirtyCnt[i];
    poolCount[c] = cnt;
    int dst = c * POOL_MAX;
    int src = i * POOL_MAX;
    for (int k = 0; k < cnt; k++) {
        poolOff[dst + k]   = dirtyOff[src + k];
        poolLen[dst + k]   = dirtyLen[src + k];
        poolDelay[dst + k] = dirtyDly[src + k];
        poolP[dst + k]     = dirtyProb[src + k];
        poolHash[dst + k]  = dirtyHash[src + k];
    }
}

// v0.21 GPU-Resident Pool Commit Kernel:
// Deduplicates via 64-bit FNV-1a + exact node check, appends to fixed d_poolArena,
// evicts lowest-weight non-dominant slot directly using live d_poolP, and compacts Tier-2 fallbacks!
// Eliminates ALL host hPool.add_path loops, d_outCompact D2H, d_poolP D2H, and sync_pool H2D on GPU-only batches!
__global__ void gpu_commit_pool_kernel(
    int sz, int poolK, int arenaCap,
    const int32_t* __restrict__ batchConns,
    const int32_t* __restrict__ outCompact,
    const int32_t* __restrict__ outOff,
    const int32_t* __restrict__ outLens,
    const float*   __restrict__ outDelays,
    const int32_t* __restrict__ decodedCol,
    int32_t*  __restrict__ poolCount,
    int32_t*  __restrict__ poolOff,
    int32_t*  __restrict__ poolLen,
    float*    __restrict__ poolDelay,
    float*    __restrict__ poolP,
    uint64_t* __restrict__ poolHash,
    int32_t*  __restrict__ poolArena,
    int32_t*  __restrict__ arenaTop,
    int32_t*  __restrict__ fbList,
    int32_t*  __restrict__ fbCount,
    int32_t*  __restrict__ newColsCnt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sz) return;
    int32_t len = outLens[i];
    int32_t c = batchConns[i];
    if (len < 0) {
        int pos = atomicAdd(fbCount, 1);
        fbList[pos] = c;
        return;
    }
    if (len == 0) return;

    int32_t sOff = outOff[i];
    const int32_t* p = outCompact + sOff;
    uint64_t h = 1469598103934665603ULL;
    for (int j = 0; j < len; j++) {
        h ^= (uint64_t)(uint32_t)p[j];
        h *= 1099511628211ULL;
    }

    int base = c * POOL_MAX;
    int n = poolCount[c];
    for (int k = 0; k < n; k++) {
        if (poolHash[base + k] == h && poolLen[base + k] == len) {
            int32_t eOff = poolOff[base + k];
            bool eq = true;
            for (int j = 0; j < len; j++) {
                if (poolArena[eOff + j] != p[j]) { eq = false; break; }
            }
            if (eq) return;
        }
    }

    int32_t newOff = atomicAdd(arenaTop, len);
    if (newOff + len > arenaCap) {
        // Safety guard: roll back overflow into fallback so zero paths are ever dropped!
        int pos = atomicAdd(fbCount, 1);
        fbList[pos] = c;
        return;
    }
    for (int j = 0; j < len; j++) poolArena[newOff + j] = p[j];

    int dstSlot;
    if (n < poolK) {
        dstSlot = n;
        poolCount[c] = n + 1;
        poolP[base + dstSlot] = (n == 0) ? 1.0f : 0.0f;
    } else if (poolK == 1) {
        dstSlot = 0;
        poolP[base] = 1.0f;
    } else {
        int appliedCol = decodedCol[c];
        int drop = -1;
        for (int k = 0; k < n; k++) {
            if (k == appliedCol) continue;
            if (drop < 0 || poolP[base + k] < poolP[base + drop]) drop = k;
        }
        if (drop < 0) drop = 0;
        dstSlot = drop;
        poolP[base + dstSlot] = 0.0f;
        float z = 0.0f;
        for (int k = 0; k < n; k++) z += poolP[base + k];
        if (z > 0.0f) {
            float invZ = 1.0f / z;
            for (int k = 0; k < n; k++) poolP[base + k] *= invZ;
        } else {
            float invN = 1.0f / (float)n;
            for (int k = 0; k < n; k++) poolP[base + k] = invN;
        }
    }
    poolOff[base + dstSlot]   = newOff;
    poolLen[base + dstSlot]   = len;
    poolDelay[base + dstSlot] = outDelays[i];
    poolHash[base + dstSlot]  = h;
    atomicAdd(newColsCnt, 1);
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

__global__ void gpu_count_occ_kernel(DevGraph dg) {
    int activeSlots = *dg.htActiveCount;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < activeSlots; i += stride) {
        int32_t s = dg.htActiveList[i];
        int32_t v = (int32_t)(dg.htKey[s] & 0xFFFFFFFFULL);
        atomicAdd(&dg.occ[v], 1);
    }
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

// ------------------------------------------------------------------ Cache-Resident Open-Addressed Hash Tables for CPU A* (v0.19: ~1.1 MB/thread vs 151-554 MB/thread O(N)!)
struct FlatAStarTable {
    struct Slot { int32_t key, seq, prev; float g; }; // 16 bytes (4 slots / cache line)
    std::vector<Slot> tab;
    uint32_t mask = 0;
    int32_t curSeq = 2; // curSeq = open, curSeq+1 = closed
    int used = 0;

    void ensure_init(uint32_t cap = 65536) {
        if (tab.empty()) {
            tab.assign(cap, {-1, 0, -1, 0.0f});
            mask = cap - 1;
            curSeq = 2; used = 0;
        }
    }
    void reset(int /*N*/ = 0) {
        ensure_init();
        curSeq += 2;
        used = 0;
        if (curSeq >= 2000000000) {
            for (auto& s : tab) s.seq = 0;
            curSeq = 2;
        }
    }
    void rehash() {
        uint32_t newCap = (uint32_t)tab.size() * 2u;
        std::vector<Slot> nt(newCap, {-1, 0, -1, 0.0f});
        uint32_t nmask = newCap - 1u;
        int32_t seqLo = curSeq;
        for (const auto& s : tab) {
            if (s.seq >= seqLo) {
                uint32_t idx = ((uint32_t)s.key * 2654435761u) & nmask;
                while (nt[idx].seq >= seqLo) idx = (idx + 1u) & nmask;
                nt[idx] = s;
            }
        }
        tab.swap(nt);
        mask = nmask;
    }
    inline Slot* find(int32_t key) {
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            Slot& s = tab[idx];
            if (s.seq < curSeq) return nullptr;
            if (s.key == key) return &s;
            idx = (idx + 1u) & mask;
        }
    }
    inline bool is_visited(int32_t key) const {
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            const Slot& s = tab[idx];
            if (s.seq < curSeq) return false;
            if (s.key == key) return true;
            idx = (idx + 1u) & mask;
        }
    }
    inline bool visit_once(int32_t key, float gVal, int32_t prevNode) {
        if (used * 5 >= (int)tab.size() * 3) rehash();
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            Slot& s = tab[idx];
            if (s.seq < curSeq) {
                s.key = key; s.seq = curSeq; s.g = gVal; s.prev = prevNode;
                used++;
                return true;
            }
            if (s.key == key) return false;
            idx = (idx + 1u) & mask;
        }
    }
    inline bool is_closed(int32_t key) const {
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            const Slot& s = tab[idx];
            if (s.seq < curSeq) return false;
            if (s.key == key) return (s.seq == curSeq + 1);
            idx = (idx + 1u) & mask;
        }
    }
    inline bool relax_and_insert(int32_t key, float gVal, int32_t prevNode) {
        if (used * 5 >= (int)tab.size() * 3) rehash();
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            Slot& s = tab[idx];
            if (s.seq < curSeq) {
                s.key = key; s.seq = curSeq; s.g = gVal; s.prev = prevNode;
                used++;
                return true;
            }
            if (s.key == key) {
                if (s.seq == curSeq + 1 || gVal >= s.g) return false;
                s.g = gVal; s.prev = prevNode;
                return true;
            }
            idx = (idx + 1u) & mask;
        }
    }
    inline void force_set_prev(int32_t key, int32_t prevNode) {
        if (used * 5 >= (int)tab.size() * 3) rehash();
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            Slot& s = tab[idx];
            if (s.seq < curSeq) {
                s.key = key; s.seq = curSeq; s.g = 0.0f; s.prev = prevNode;
                used++;
                return;
            }
            if (s.key == key) { s.prev = prevNode; return; }
            idx = (idx + 1u) & mask;
        }
    }
    inline bool try_close(int32_t key, float& outG, int32_t& outPrev) {
        Slot* s = find(key);
        if (!s || s->seq == curSeq + 1) return false;
        s->seq = curSeq + 1;
        outG = s->g;
        outPrev = s->prev;
        return true;
    }
    inline int32_t get_prev(int32_t key) {
        Slot* s = find(key);
        return s ? s->prev : -1;
    }
};

struct FlatNetTable {
    struct Slot { int32_t key, seq; float v1, v2; }; // 16 bytes
    std::vector<Slot> tab;
    uint32_t mask = 0;
    int32_t curSeq = 1;
    int used = 0;

    void ensure_init(uint32_t cap = 4096) {
        if (tab.empty()) {
            tab.assign(cap, {-1, 0, 0.0f, 0.0f});
            mask = cap - 1u;
            curSeq = 1; used = 0;
        }
    }
    void reset(uint32_t initCap = 4096) {
        ensure_init(initCap);
        curSeq++;
        used = 0;
        if (curSeq >= 2000000000) {
            for (auto& s : tab) s.seq = 0;
            curSeq = 1;
        }
    }
    void rehash() {
        uint32_t newCap = (uint32_t)tab.size() * 2u;
        std::vector<Slot> nt(newCap, {-1, 0, 0.0f, 0.0f});
        uint32_t nmask = newCap - 1u;
        int32_t sq = curSeq;
        for (const auto& s : tab) {
            if (s.seq == sq) {
                uint32_t idx = ((uint32_t)s.key * 2654435761u) & nmask;
                while (nt[idx].seq == sq) idx = (idx + 1u) & nmask;
                nt[idx] = s;
            }
        }
        tab.swap(nt);
        mask = nmask;
    }
    inline const Slot* find(int32_t key) const {
        if (used == 0) return nullptr;
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            const Slot& s = tab[idx];
            if (s.seq != curSeq) return nullptr;
            if (s.key == key) return &s;
            idx = (idx + 1u) & mask;
        }
    }
    inline Slot* get_or_insert(int32_t key, bool& isNew) {
        if (used * 5 >= (int)tab.size() * 3) rehash();
        uint32_t idx = ((uint32_t)key * 2654435761u) & mask;
        while (true) {
            Slot& s = tab[idx];
            if (s.seq != curSeq) {
                s.key = key; s.seq = curSeq; s.v1 = 0.0f; s.v2 = 0.0f;
                used++;
                isNew = true;
                return &s;
            }
            if (s.key == key) { isNew = false; return &s; }
            idx = (idx + 1u) & mask;
        }
    }
};

struct DirectAStarTable {
    struct Slot { int32_t seq, prev; float g; }; // 12 bytes/node AoS (3x smaller than v0.18 9-array SoA, 1 cache line/node!)
    std::vector<Slot> tab;
    int32_t curSeq = 2;
    void ensure_init(int N) {
        if ((int)tab.size() < N) { tab.assign(N, {0, -1, 0.0f}); curSeq = 2; }
    }
    void reset(int N) {
        ensure_init(N);
        curSeq += 2;
        if (curSeq >= 2000000000) { for (auto& s : tab) s.seq = 0; curSeq = 2; }
    }
    inline bool is_visited(int32_t key) const {
        return tab[key].seq >= curSeq;
    }
    inline bool visit_once(int32_t key, float gVal, int32_t prevNode) {
        Slot& s = tab[key];
        if (s.seq >= curSeq) return false;
        s.seq = curSeq; s.g = gVal; s.prev = prevNode;
        return true;
    }
    inline bool relax_and_insert(int32_t key, float gVal, int32_t prevNode) {
        Slot& s = tab[key];
        if (s.seq == curSeq + 1) return false;
        if (s.seq == curSeq && gVal >= s.g) return false;
        s.seq = curSeq; s.g = gVal; s.prev = prevNode;
        return true;
    }
    inline void force_set_prev(int32_t key, int32_t prevNode) {
        Slot& s = tab[key]; s.seq = curSeq; s.prev = prevNode;
    }
    inline bool try_close(int32_t key, float& outG, int32_t& outPrev) {
        Slot& s = tab[key];
        if (s.seq != curSeq) return false;
        s.seq = curSeq + 1; outG = s.g; outPrev = s.prev;
        return true;
    }
    inline int32_t get_prev(int32_t key) const { return tab[key].prev; }
};

struct CpuAStarScratch {
    FlatAStarTable ht;
    DirectAStarTable direct;
    FlatNetTable netTab, tmpTab, ownTab;
    std::vector<int32_t> tmpNodes;
    std::vector<float> hF;
    std::vector<int32_t> hNode;
    int32_t cachedNetId = -1;
    int32_t cachedBatchEp = -1;
    void init(int /*N*/) {
        ht.ensure_init(65536);
        netTab.ensure_init(4096);
        tmpTab.ensure_init(1024);
        ownTab.ensure_init(512);
        if (tmpNodes.capacity() < 256) tmpNodes.reserve(256);
    }
};

static inline uint32_t mix64_host(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return (uint32_t)k;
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

template <typename TableT>
static int cpu_fallback_astar_impl(
    const Problem& P, const float* sumQ, const std::vector<float>& mu,
    const int32_t* netOff, const int32_t* netConns,
    const int32_t* pCount, const int32_t* pOff, const int32_t* pLen, const int32_t* pArena, const float* pProb,
    int c, float crit, float lambda, float effCap, const Params& par, int32_t fbBatchEp,
    CpuAStarScratch& sc, TableT& astarTab, std::vector<int32_t>& outPath, float& outDelay)
{
    int netId = P.connNet[c];
    int src = P.connSrc[c], sink = P.connSink[c];
    int altS = P.connAltStart[c], altC = P.connAltCount[c];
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
    if (!par.noShare) {
        // Per-thread per-net caching: build netTab ONCE per (thread, netId, fbBatchEp) instead of O(fanout) times!
        if (sc.cachedNetId != netId || sc.cachedBatchEp != fbBatchEp) {
            sc.netTab.reset(4096);
            for (int ni = netOff[netId]; ni < netOff[netId + 1]; ni++) {
                int oc = netConns[ni];
                int n = pCount[oc], base = oc * POOL_MAX;
                int ocSink = P.connSink[oc];
                bool ocHasAlt = P.connAltCount[oc] > 0;
                sc.tmpTab.reset(1024);
                sc.tmpNodes.clear();
                for (int k = 0; k < n; k++) {
                    float pk = pProb[base + k];
                    if (pk <= 1e-6f) continue;
                    int off = pOff[base + k], len = pLen[base + k];
                    int uS = (len >= 2 && pArena[off] == ocSink && !ocHasAlt) ? 1 : 0;
                    int uE = (len >= 2 && pArena[off] == ocSink && !ocHasAlt) ? (len - 1) : len;
                    for (int p = uS; p < uE; p++) {
                        int v = pArena[off + p];
                        bool isNew = false;
                        auto* ts = sc.tmpTab.get_or_insert(v, isNew);
                        if (isNew) { ts->v1 = pk; sc.tmpNodes.push_back(v); }
                        else ts->v1 += pk;
                    }
                }
                for (int v : sc.tmpNodes) {
                    const auto* ts = sc.tmpTab.find(v);
                    float x = std::min(1.0f, ts ? ts->v1 : 0.0f);
                    bool isNew = false;
                    auto* ns = sc.netTab.get_or_insert(v, isNew);
                    if (isNew) {
                        ns->v1 = 1.0f - x;
                        ns->v2 = x;
                    } else {
                        ns->v1 *= (1.0f - x);
                        ns->v2 += x;
                    }
                }
            }
            sc.cachedNetId = netId;
            sc.cachedBatchEp = fbBatchEp;
        }
        // Build tiny ownTab ONLY for connection c's <= 6 paths (exact x_{c,v} subtraction -> 100% identical!)
        sc.ownTab.reset(512);
        if (fo > 1) {
            int n = pCount[c], base = c * POOL_MAX;
            bool cHasAlt = altC > 0;
            for (int k = 0; k < n; k++) {
                float pk = pProb[base + k];
                if (pk <= 1e-6f) continue;
                int off = pOff[base + k], len = pLen[base + k];
                int uS = (len >= 2 && pArena[off] == sink && !cHasAlt) ? 1 : 0;
                int uE = (len >= 2 && pArena[off] == sink && !cHasAlt) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) {
                    int v = pArena[off + p];
                    bool isNew = false;
                    auto* os = sc.ownTab.get_or_insert(v, isNew);
                    os->v1 = isNew ? pk : std::min(1.0f, os->v1 + pk);
                }
            }
        }
    }
    astarTab.reset(P.N);

    if (sc.hF.capacity() < 65536) { sc.hF.reserve(65536); sc.hNode.reserve(65536); }
    sc.hF.clear(); sc.hNode.clear();
    auto heap_push = [&](float f, int32_t node) {
        size_t i = sc.hF.size();
        sc.hF.push_back(f); sc.hNode.push_back(node);
        float* hf = sc.hF.data(); int32_t* hn = sc.hNode.data();
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (hf[p] <= f) break;
            hf[i] = hf[p]; hn[i] = hn[p]; i = p;
        }
        hf[i] = f; hn[i] = node;
    };
    auto heap_pop = [&]() -> int32_t {
        float* hf = sc.hF.data(); int32_t* hn = sc.hNode.data();
        int32_t res = hn[0];
        size_t n = sc.hF.size() - 1;
        float lastF = hf[n]; int32_t lastN = hn[n];
        sc.hF.pop_back(); sc.hNode.pop_back();
        if (n > 0) {
            size_t i = 0, half = n >> 1;
            while (i < half) {
                size_t l = (i << 1) + 1, r = l + 1;
                if (r < n && hf[r] < hf[l]) l = r;
                if (lastF <= hf[l]) break;
                hf[i] = hf[l]; hn[i] = hn[l]; i = l;
            }
            hf[i] = lastF; hn[i] = lastN;
        }
        return res;
    };
    float effFbHeur = par.fbHeur;
    astarTab.relax_and_insert(src, 0.0f, -1);
    heap_push(0.0f, src);
    int found = -1, cpuPops = 0;
    while (!sc.hF.empty() && cpuPops < par.cpuMaxPop) {
        int u = heap_pop();
        float uG = 0.0f;
        int32_t uPrev = -1;
        if (!astarTab.try_close(u, uG, uPrev)) continue;
        cpuPops++;
        if (isTgt(u)) { found = u; break; }
        bool lp = (P.nodeFlags[u] & 1) != 0;
        uint8_t uType = P.nodeType[u];
        int32_t gpTile = (uPrev >= 0) ? P.tileAddr[uPrev] : -1;
        for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
            int ch = P.colIdx[e];
            bool tgt = isTgt(ch);
            if (!tgt) {
                if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                        sinkType, sinkTile, sinkTileX, sinkTileY,
                                        sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
            } else {
                // Exact early-target exit on exclusive sink (no alt sinks) or uncongested target!
                if (altC == 0 || sumQ[ch] < 0.01f) {
                    astarTab.force_set_prev(ch, u);
                    found = ch;
                    break;
                }
            }
            float sq = sumQ[ch], base = P.baseCost[ch], hist = 1.0f + mu[ch];
            float sBase = 1.0f, nodeCost;
            if (sq <= 1e-7f) {
                nodeCost = base * hist * wBase;
            } else if (par.noShare) {
                nodeCost = base * hist * (wBase + effCong * sq);
            } else {
                float qiv = 0.0f, sOther = 0.0f;
                const auto* ns = sc.netTab.find(ch);
                if (ns) {
                    qiv = 1.0f - ns->v1;
                    if (fo > 1) {
                        const auto* os = sc.ownTab.find(ch);
                        float xcv = os ? os->v1 : 0.0f;
                        sOther = std::max(0.0f, ns->v2 - xcv);
                    }
                }
                float o = std::max(0.0f, sq - qiv);
                if (fo > 1 && sOther > 1e-6f) sBase = 1.0f / (1.0f + shareW * sOther);
                nodeCost = base * hist * (wBase * sBase + effCong * sBase * o);
            }
            if (applyBias) {
                float dist = std::fabs((float)P.endX[ch] - netXC) + std::fabs((float)P.endY[ch] - netYC);
                nodeCost += std::min(biasCoeff * base * dist, nodeCost * 0.5f);
            }
            float pc = nodeCost + wl * P.length[ch] * sBase;
            float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
            float ng = uG + pc + dlyW * (P.delay[ch] + extra);
            if (!astarTab.relax_and_insert(ch, ng, u)) continue;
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
            float nf = ng + effFbHeur * (estWl * (dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy));
            heap_push(nf, ch);
        }
        if (found >= 0) break;
    }
    if (found < 0) return 0;
    outPath.clear();
    for (int cur = found; cur >= 0; cur = astarTab.get_prev(cur)) outPath.push_back(cur);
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

    int maxK = POOL_MAX;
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
        if (n < maxK) {
            dstSlot = n;
            count[c] = n + 1;
            prob[base + dstSlot] = (n == 0) ? 1.0f : 0.0f;
        } else if (maxK == 1) {
            dstSlot = 0;
            prob[base] = 1.0f;
        } else {
            int drop = -1;
            for (int k = 0; k < n; k++) {
                if (k == appliedCol) continue;
                if (drop < 0 || prob[base + k] < prob[base + drop]) drop = k;
            }
            if (drop < 0) drop = 0;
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
        parseF("--midCap=", par.midCap);
        parseF("--lowCap=", par.lowCap);
        parseF("--eta=", par.eta);
        parseF("--husEta=", par.husEta);
        parseF("--muMax=", par.muMax);
        parseF("--polPres0=", par.polPres0);
        parseF("--reqPs=", par.reqPsOverride);
        parseF("--dlyBoost=", par.dlyBoost);
        parseF("--congPower=", par.congPower);
        parseF("--priceTh=", par.priceTh);
        parseI("--critTemp=", par.critTemp);
        parseI("--mixture=", par.mixture);
        parseI("--critFirst=", par.critFirst);
        parseI("--useT0=", par.useT0);
        parseI("--t0MaxPop=", par.t0MaxPop);
        parseI("--maxPop=", par.maxPop);
        parseI("--critPolish=", par.critPolish);
        parseI("--critPolRounds=", par.critPolRounds);
        parseF("--critPolMinCrit=", par.critPolMinCrit);
        parseF("--critPolMaxS=", par.critPolMaxS);
        parseI("--noShare=", par.noShare);
        parseI("--frozenPool=", par.frozenPool);
        parseI("--jacobi=", par.jacobi);
        parseI("--noPolish=", par.noPolish);
        parseI("--t15=", par.useT15);
        parseI("--t15MaxPop=", par.t15MaxPop);
        parseI("--t15MinBatch=", par.t15MinBatch);
        parseI("--legalMaxIter=", par.legalMaxIter);
        parseF("--legalTimeSec=", par.legalTimeSec);
        if (strncmp(argv[i], "--solver=", 9) == 0) {
            const char* sv = argv[i] + 9;
            if (strcmp(sv, "fem") == 0 || strcmp(sv, "0") == 0) par.solverType = 0;
            else if (strcmp(sv, "simcim") == 0 || strcmp(sv, "1") == 0) par.solverType = 1;
            else if (strcmp(sv, "dsb") == 0 || strcmp(sv, "2") == 0) par.solverType = 2;
            else if (strcmp(sv, "potts_sa") == 0 || strcmp(sv, "sa") == 0 || strcmp(sv, "3") == 0) par.solverType = 3;
            else { fprintf(stderr, "Unknown --solver=%s\n", sv); return 1; }
        }
        parseI("--solverSteps=", par.solverSteps);
        if (strncmp(argv[i], "--anneal=", 9) == 0) {
            const char* av = argv[i] + 9;
            if (strcmp(av, "exp") == 0 || strcmp(av, "0") == 0) par.annealMode = 0;
            else if (strcmp(av, "lin") == 0 || strcmp(av, "1") == 0) par.annealMode = 1;
            else if (strcmp(av, "inv") == 0 || strcmp(av, "inverse") == 0 || strcmp(av, "2") == 0) par.annealMode = 2;
            else { fprintf(stderr, "Unknown --anneal=%s\n", av); return 1; }
        }
        parseI("--exactGrad=", par.exactGrad);
        parseI("--quadLoss=", par.quadLoss);
        if (strncmp(argv[i], "--dumpPreCrit=", 14) == 0) par.dumpPreCrit = argv[i] + 14;
        parseI("--poolK=", par.poolK);
        parseI("--noHUS=", par.noHUS);
        parseI("--critPolMaxOver=", par.critPolMaxOver);
        parseF("--fbHeur=", par.fbHeur);
        parseI("--cpuMaxPop=", par.cpuMaxPop);
        parseI("--lptGpu=", par.lptGpu);
        parseF("--t1Heur=", par.t1Heur);
        parseI("--t1HeurEnd=", par.t1HeurEnd);
    }
    if (par.noShare) par.shareExp = -1.0f;
    if (par.jacobi) par.preSweeps = 0;
    par.poolK = std::max(1, std::min(POOL_MAX, par.poolK));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU_FEMROUTE device=%s SMs=%d VRAM=%.1fGB\n", prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    double tLoad0 = now_s();
    Problem P;
    P.load(graphPath);
    if (par.reqPsOverride > 0.0f) P.timingReqPs = par.reqPsOverride;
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

    // Allocate & upload static graph to GPU (track exact self VRAM bytes)
    double tGpu0 = now_s();
    size_t selfVramBytes = 0;
    auto gpu_alloc = [&](auto*& ptr, size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        CUDA_CHECK(cudaMalloc(&ptr, sz));
        selfVramBytes += sz;
    };
    DevGraph dg{};
    dg.N = P.N; dg.E = P.E; dg.C = P.C; dg.M = P.M;
    dg.archFlags = P.archFlags; dg.maxColX = P.maxColX; dg.sllLength = P.sllLength;
    auto upload = [&](auto*& dptr, const auto& vec) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        gpu_alloc(dptr, bytes);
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
    int32_t initEp = 1;
    CUDA_CHECK(cudaMalloc(&dg.htEpochPtr, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dg.htEpochPtr, &initEp, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dg.htKey, htCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&dg.htEp,  htCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.htL,   htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htS,   htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htQ,    htCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg.htZero, htCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.htActiveList, htCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dg.htActiveCount, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(dg.htEp, 0, htCap * sizeof(int32_t)));
    dg.gradMode = (par.exactGrad > 0) ? par.exactGrad : (par.quadLoss ? 2 : 0);

    // Tier-0 GPU 1-Thread/Conn Short-BB A* Workspace (~320 MB VRAM when useT0=1)
    int32_t *t0WKey = nullptr, *t0WSeq = nullptr, *t0WPrev = nullptr, *t0HSlot = nullptr, *t0ThrSeq = nullptr;
    float *t0WG = nullptr, *t0HF = nullptr;
    int32_t *d_t0Next = nullptr, *d_t1List = nullptr, *d_t1Count = nullptr;
    if (par.useT0) {
        CUDA_CHECK(cudaMalloc(&t0WKey,   (size_t)T0_THREADS * T0_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t0WSeq,   (size_t)T0_THREADS * T0_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t0WG,     (size_t)T0_THREADS * T0_HASH_CAP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t0WPrev,  (size_t)T0_THREADS * T0_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t0HSlot,  (size_t)T0_THREADS * T0_HEAP_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t0HF,     (size_t)T0_THREADS * T0_HEAP_CAP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t0ThrSeq, T0_THREADS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_t0Next, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_t1Count, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(t0WSeq, 0, (size_t)T0_THREADS * T0_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(t0ThrSeq, 0, T0_THREADS * sizeof(int32_t)));
    }

    // Tier-1 GPU Per-Warp A* Workspace (~640 MB VRAM; handles medium/long Tier-0 overflows!)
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

    // Tier-1.5 GPU Large-Budget Per-Warp A* Workspace (~336 MB VRAM; zero-sync absorbs 75-90% of Tier-1 overflows!)
    int32_t *t15WKey = nullptr, *t15WSeq = nullptr, *t15WPrev = nullptr, *t15HSlot = nullptr, *t15WarpSeq = nullptr;
    float *t15WG = nullptr, *t15HF = nullptr;
    int32_t *d_t15Next = nullptr, *d_t15List = nullptr, *d_t15Count = nullptr;
    if (par.useT15) {
        CUDA_CHECK(cudaMalloc(&t15WKey,  (size_t)T15_WARPS * T15_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t15WSeq,  (size_t)T15_WARPS * T15_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t15WG,    (size_t)T15_WARPS * T15_HASH_CAP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t15WPrev, (size_t)T15_WARPS * T15_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t15HSlot, (size_t)T15_WARPS * T15_HEAP_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t15HF,    (size_t)T15_WARPS * T15_HEAP_CAP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t15WarpSeq, T15_WARPS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_t15Next,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_t15Count, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(t15WSeq, 0, (size_t)T15_WARPS * T15_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(t15WarpSeq, 0, T15_WARPS * sizeof(int32_t)));
    }

    // Build static net->connections CSR once for exact O(1) host fallback & Layer-2/3 polish!
    std::vector<int32_t> netOff(P.M + 1, 0);
    for (int c = 0; c < P.C; c++) netOff[P.connNet[c] + 1]++;
    for (int m = 0; m < P.M; m++) netOff[m + 1] += netOff[m];
    std::vector<int32_t> netConns(P.C), netCur = netOff;
    for (int c = 0; c < P.C; c++) netConns[netCur[P.connNet[c]]++] = c;

    int32_t lastActSlots = 0;

    // Batch pricing buffers (v0.19: compact variable-length D2H + pinned host DMA = 25x less PCIe!)
    int priceChunk = std::min(P.C, 32768);
    int outCompactCap = std::max(priceChunk * 48, 262144);
    int32_t *d_batchConns, *d_outCompact, *d_outOff, *d_outTotalLen, *d_outLens;
    float *d_outDelays;
    CUDA_CHECK(cudaMalloc(&d_batchConns, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outCompact, (size_t)outCompactCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outOff,     priceChunk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outTotalLen, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outLens,    priceChunk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outDelays,  priceChunk * sizeof(float)));

    // Dirty-only GPU pool patch staging buffers (only used for Tier-2 CPU fallback commits!)
    int32_t *d_dirtyConns, *d_dirtyCnt, *d_dirtyOff, *d_dirtyLen;
    float *d_dirtyDly, *d_dirtyProb;
    uint64_t *d_dirtyHash;
    int dirtyCap = std::min(P.C, 65536);
    CUDA_CHECK(cudaMalloc(&d_dirtyConns, dirtyCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirtyCnt,   dirtyCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirtyOff,   (size_t)dirtyCap * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirtyLen,   (size_t)dirtyCap * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirtyDly,   (size_t)dirtyCap * POOL_MAX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dirtyProb,  (size_t)dirtyCap * POOL_MAX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dirtyHash,  (size_t)dirtyCap * POOL_MAX * sizeof(uint64_t)));

    // Dedicated non-blocking CUDA stream for Graph Capture & Replay (v0.21 Q0)
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Fixed-pointer GPU-resident pool buffers (v0.21: eliminates dynamic arena realloc & host pool bottleneck!)
    HostPool hPool(P.C);
    hPool.maxK = par.poolK;
    int32_t *d_poolCount, *d_poolOff, *d_poolLen, *d_poolArena = nullptr;
    float *d_poolDelay, *d_poolP;
    uint64_t *d_poolHash;
    int32_t *d_arenaTop, *d_fbList, *d_fbCount, *d_newColsCnt;
    size_t d_arenaCap = std::max((size_t)1 << 22, (size_t)P.C * 64);
    CUDA_CHECK(cudaMalloc(&d_poolCount, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_poolCount, 0, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolOff,   (size_t)P.C * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolLen,   (size_t)P.C * POOL_MAX * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poolDelay, (size_t)P.C * POOL_MAX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_poolP,     (size_t)P.C * POOL_MAX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_poolHash,  (size_t)P.C * POOL_MAX * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_poolHash, 0, (size_t)P.C * POOL_MAX * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_poolArena, d_arenaCap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_arenaTop,  sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_arenaTop, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fbList,    priceChunk * sizeof(int32_t)));
    if (par.useT0) {
        CUDA_CHECK(cudaMalloc(&d_t1List, priceChunk * sizeof(int32_t)));
    }
    if (par.useT15) {
        CUDA_CHECK(cudaMalloc(&d_t15List, priceChunk * sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMalloc(&d_fbCount,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_newColsCnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_newColsCnt, 0, sizeof(int32_t)));

    int32_t *d_decodedCol, *d_over, *d_overNodes, *d_congConns;
    float *d_decodedDelay;
    uint8_t *d_isActive, *d_needsPrice;
    CUDA_CHECK(cudaMalloc(&d_decodedCol, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_decodedCol, -1, P.C * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_decodedDelay, P.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isActive, P.C));
    CUDA_CHECK(cudaMalloc(&d_needsPrice, P.C));
    CUDA_CHECK(cudaMalloc(&d_over, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_overNodes, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_congConns, sizeof(int32_t)));

    // Pinned host staging buffers for zero-copy DMA
    int32_t *h_outCompact = nullptr, *h_outOff = nullptr, *h_outLens = nullptr;
    float *h_outDelays = nullptr, *h_poolProbPin = nullptr;
    int32_t *h_fbCountPin = nullptr, *h_fbListPin = nullptr, *h_arenaTopPin = nullptr, *h_newColsPin = nullptr, *h_t1CountPin = nullptr, *h_t15CountPin = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_outCompact, (size_t)outCompactCap * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_outOff,     (size_t)priceChunk * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_outLens,    (size_t)priceChunk * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_outDelays,  (size_t)priceChunk * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_poolProbPin,(size_t)P.C * POOL_MAX * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_fbCountPin, sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_fbListPin,  (size_t)priceChunk * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_arenaTopPin,sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_newColsPin, sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_t1CountPin, sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_t15CountPin,sizeof(int32_t), cudaHostAllocDefault));
    std::vector<int32_t> h_dirtyConns, h_dirtyCnt, h_dirtyOff, h_dirtyLen;
    std::vector<float> h_dirtyDly, h_dirtyProb;
    std::vector<uint64_t> h_dirtyHash;
    std::vector<int32_t> h_decodedCol(P.C, -1);
    std::vector<uint8_t> h_isActive(P.C, 1), h_needsPrice(P.C, 1);

    // CUDA Graph capture for rebuild_meanfield_gpu (incremental clear & full clear variants)
    cudaGraph_t mfGraph = nullptr, mfFullGraph = nullptr;
    cudaGraphExec_t mfGraphExec = nullptr, mfFullGraphExec = nullptr;
    long long graphLaunches = 0;
    int blkC_mf = (P.C + 255) / 256;
    auto capture_mf_graphs = [&]() {
        if (mfGraphExec) { cudaGraphExecDestroy(mfGraphExec); mfGraphExec = nullptr; }
        if (mfGraph)     { cudaGraphDestroy(mfGraph); mfGraph = nullptr; }
        if (mfFullGraphExec) { cudaGraphExecDestroy(mfFullGraphExec); mfFullGraphExec = nullptr; }
        if (mfFullGraph)     { cudaGraphDestroy(mfFullGraph); mfFullGraph = nullptr; }
        // Graph 1: incremental mean-field rebuild (called 200-400x per run!)
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        gpu_clear_meanfield_nodes_kernel<<<456, 256, 0, stream>>>(dg);
        gpu_bump_epoch_kernel<<<1, 1, 0, stream>>>(dg.htEpochPtr);
        CUDA_CHECK(cudaMemsetAsync(dg.htActiveCount, 0, sizeof(int32_t), stream));
        gpu_scatter_meanfield_kernel<<<blkC_mf, 256, 0, stream>>>(dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP);
        gpu_finalize_meanfield_kernel<<<456, 256, 0, stream>>>(dg);
        CUDA_CHECK(cudaStreamEndCapture(stream, &mfGraph));
        CUDA_CHECK(cudaGraphInstantiate(&mfGraphExec, mfGraph, nullptr, nullptr, 0));
        // Graph 2: full-clear mean-field rebuild (after decode_and_mu_gpu!)
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemsetAsync(dg.sumQ, 0, P.N * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(dg.G,    0, P.N * sizeof(float), stream));
        gpu_bump_epoch_kernel<<<1, 1, 0, stream>>>(dg.htEpochPtr);
        CUDA_CHECK(cudaMemsetAsync(dg.htActiveCount, 0, sizeof(int32_t), stream));
        gpu_scatter_meanfield_kernel<<<blkC_mf, 256, 0, stream>>>(dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP);
        gpu_finalize_meanfield_kernel<<<456, 256, 0, stream>>>(dg);
        CUDA_CHECK(cudaStreamEndCapture(stream, &mfFullGraph));
        CUDA_CHECK(cudaGraphInstantiate(&mfFullGraphExec, mfFullGraph, nullptr, nullptr, 0));
    };
    capture_mf_graphs();

    // Ensure fixed GPU arena has headroom; if grown, cleanly re-capture CUDA Graphs!
    auto ensure_gpu_arena_cap = [&](size_t needSz) {
        if (needSz <= d_arenaCap) return;
        size_t newCap = std::max(needSz * 2, d_arenaCap * 2);
        int32_t curTop = 0;
        CUDA_CHECK(cudaMemcpyAsync(&curTop, d_arenaTop, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t* newBuf = nullptr;
        CUDA_CHECK(cudaMalloc(&newBuf, newCap * sizeof(int32_t)));
        if (curTop > 0) {
            CUDA_CHECK(cudaMemcpyAsync(newBuf, d_poolArena, (size_t)curTop * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CUDA_CHECK(cudaFree(d_poolArena));
        d_poolArena = newBuf;
        d_arenaCap = newCap;
        capture_mf_graphs();
    };

    // Lazy append-only GPU->Host pool sync (only invoked when Tier-2 CPU fallback fires, plus 1x at end of FEM!)
    size_t hArenaSynced = 0;
    auto pull_pool_from_gpu = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(h_arenaTopPin, d_arenaTop, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hPool.count.data(), d_poolCount, P.C * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hPool.off.data(),   d_poolOff,   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hPool.len.data(),   d_poolLen,   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hPool.delay.data(), d_poolDelay, (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_poolProbPin,      d_poolP,     (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hPool.hash.data(),  d_poolHash,  (size_t)P.C * POOL_MAX * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        memcpy(hPool.prob.data(), h_poolProbPin, (size_t)P.C * POOL_MAX * sizeof(float));
        size_t curTop = (size_t)(*h_arenaTopPin);
        if (curTop > d_arenaCap) curTop = d_arenaCap;
        if (curTop > hArenaSynced) {
            hPool.arena.resize(curTop);
            CUDA_CHECK(cudaMemcpyAsync(hPool.arena.data() + hArenaSynced, d_poolArena + hArenaSynced,
                                       (curTop - hArenaSynced) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            hArenaSynced = curTop;
        }
    };

    auto sync_pool_to_gpu = [&](size_t oldArenaSz, const std::vector<int32_t>& dirty) {
        ensure_gpu_arena_cap(hPool.arena.size() + 65536);
        if (hPool.arena.size() > oldArenaSz) {
            CUDA_CHECK(cudaMemcpyAsync(d_poolArena + oldArenaSz, hPool.arena.data() + oldArenaSz,
                                       (hPool.arena.size() - oldArenaSz) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            int32_t newTop = (int32_t)hPool.arena.size();
            CUDA_CHECK(cudaMemcpyAsync(d_arenaTop, &newTop, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            hArenaSynced = hPool.arena.size();
        }
        int nDirty = (int)dirty.size();
        if (nDirty == 0) return;
        if (nDirty > dirtyCap || nDirty * 4 >= P.C) {
            CUDA_CHECK(cudaMemcpyAsync(d_poolCount, hPool.count.data(), P.C * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_poolOff,   hPool.off.data(),   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_poolLen,   hPool.len.data(),   (size_t)P.C * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_poolDelay, hPool.delay.data(), (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_poolP,     hPool.prob.data(),  (size_t)P.C * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_poolHash,  hPool.hash.data(),  (size_t)P.C * POOL_MAX * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            return;
        }
        h_dirtyCnt.resize(nDirty);
        h_dirtyOff.resize((size_t)nDirty * POOL_MAX);
        h_dirtyLen.resize((size_t)nDirty * POOL_MAX);
        h_dirtyDly.resize((size_t)nDirty * POOL_MAX);
        h_dirtyProb.resize((size_t)nDirty * POOL_MAX);
        h_dirtyHash.resize((size_t)nDirty * POOL_MAX);
        for (int i = 0; i < nDirty; i++) {
            int c = dirty[i];
            int cnt = hPool.count[c];
            h_dirtyCnt[i] = cnt;
            int sb = c * POOL_MAX, db = i * POOL_MAX;
            for (int k = 0; k < cnt; k++) {
                h_dirtyOff[db + k]  = hPool.off[sb + k];
                h_dirtyLen[db + k]  = hPool.len[sb + k];
                h_dirtyDly[db + k]  = hPool.delay[sb + k];
                h_dirtyProb[db + k] = hPool.prob[sb + k];
                h_dirtyHash[db + k] = hPool.hash[sb + k];
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyConns, dirty.data(),       nDirty * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyCnt,   h_dirtyCnt.data(),  nDirty * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyOff,   h_dirtyOff.data(),  (size_t)nDirty * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyLen,   h_dirtyLen.data(),  (size_t)nDirty * POOL_MAX * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyDly,   h_dirtyDly.data(),  (size_t)nDirty * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyProb,  h_dirtyProb.data(), (size_t)nDirty * POOL_MAX * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dirtyHash,  h_dirtyHash.data(), (size_t)nDirty * POOL_MAX * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        gpu_patch_pool_kernel<<<(nDirty + 255) / 256, 256, 0, stream>>>(
            nDirty, d_dirtyConns, d_dirtyCnt, d_dirtyOff, d_dirtyLen, d_dirtyDly, d_dirtyProb, d_dirtyHash,
            d_poolCount, d_poolOff, d_poolLen, d_poolDelay, d_poolP, d_poolHash);
    };

    bool mfNeedFullClear = true;
    auto rebuild_meanfield_gpu = [&]() {
        CUDA_CHECK(cudaGraphLaunch(mfNeedFullClear ? mfFullGraphExec : mfGraphExec, stream));
        graphLaunches++;
        mfNeedFullClear = false;
    };

    auto decode_and_mu_gpu = [&](bool updateMu, float etaEff, int& over, int& overNodes, bool doRebuild) {
        // Use a temporary epoch in ht to count exact unique-net occupancy per node!
        gpu_bump_epoch_kernel<<<1, 1, 0, stream>>>(dg.htEpochPtr);
        CUDA_CHECK(cudaMemsetAsync(dg.occ, 0, P.N * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(dg.htActiveCount, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_over, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_overNodes, 0, sizeof(int32_t), stream));
        int blkC = (P.C + 255) / 256;
        gpu_decode_scatter_kernel<<<blkC, 256, 0, stream>>>(dg, d_poolCount, d_poolOff, d_poolLen, d_poolDelay,
                                                            d_poolArena, d_poolP, d_decodedCol, d_decodedDelay);
        gpu_count_occ_kernel<<<456, 256, 0, stream>>>(dg);
        int blkN = (P.N + 255) / 256;
        float muCap = (par.muMax > 0.0f) ? par.muMax : ((!par.noHUS && P.V > 0 && preCpd > 1.5f * P.timingReqPs) ? 60.0f : 12.0f);
        gpu_update_mu_and_stats_kernel<<<blkN, 256, 0, stream>>>(dg, etaEff, muCap, updateMu ? 1 : 0, d_over, d_overNodes);
        CUDA_CHECK(cudaMemcpyAsync(&over, d_over, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&overNodes, d_overNodes, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_decodedCol.data(), d_decodedCol, P.C * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(connDelay.data(), d_decodedDelay, P.C * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // htActiveList was overwritten by decode scatter, so next rebuild needs full clear
        mfNeedFullClear = true;
        if (doRebuild && over > 0) rebuild_meanfield_gpu();
    };

    long long totalPricing = 0, totalT0Overflow = 0, totalNewCols = 0, totalT15 = 0, totalT15Solved = 0, totalFallbacks = 0;
    double tPriceSum = 0, tT15Sum = 0, tFbSum = 0, tFbGatherSum = 0, tFbAstarSum = 0, tSweepSum = 0, tMfSum = 0, tDecodeSum = 0, tStaSum = 0;
    int maxThreads = omp_get_max_threads();
    std::vector<CpuAStarScratch> fbScratch(maxThreads);
    float* hSumQ = nullptr;
    CUDA_CHECK(cudaHostAlloc(&hSumQ, (size_t)P.N * sizeof(float), cudaHostAllocDefault));
    std::vector<float> hMu(P.N);
    int32_t hMuEpoch = 0, hMuSyncedEp = -1;

    auto price_batch_gpu = [&](std::vector<int32_t> conns, float lambda, float effCap, float t1Heur) {
        int total = (int)conns.size();
        if (total == 0) return;
        if (par.lptGpu && total > 64) {
            std::sort(conns.begin(), conns.end(), [&](int a, int b) {
                int aa = (int)(P.bbXMax[a] - P.bbXMin[a] + 1) * (int)(P.bbYMax[a] - P.bbYMin[a] + 1);
                int bb = (int)(P.bbXMax[b] - P.bbXMin[b] + 1) * (int)(P.bbYMax[b] - P.bbYMin[b] + 1);
                return aa > bb;
            });
        }
        bool pulledMeanField = false;
        std::vector<int32_t> fbConns;
        for (int off = 0; off < total; off += priceChunk) {
            int sz = std::min(priceChunk, total - off);
            double tp0 = now_s();
            CUDA_CHECK(cudaMemcpyAsync(d_batchConns, conns.data() + off, sz * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_gNext, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_outTotalLen, 0, sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_fbCount, 0, sizeof(int32_t), stream));
            if (par.useT15) {
                CUDA_CHECK(cudaMemsetAsync(d_t15Next, 0, sizeof(int32_t), stream));
                CUDA_CHECK(cudaMemsetAsync(d_t15Count, 0, sizeof(int32_t), stream));
            }
            if (par.useT0) {
                CUDA_CHECK(cudaMemsetAsync(d_t0Next, 0, sizeof(int32_t), stream));
                CUDA_CHECK(cudaMemsetAsync(d_t1Count, 0, sizeof(int32_t), stream));
                gpu_price_thread_kernel<T0_THREADS, T0_HASH_BITS, T0_HEAP_CAP><<<T0_THREADS / T0_BLOCK, T0_BLOCK, 0, stream>>>(
                    dg, d_batchConns, sz, d_t0Next,
                    d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP,
                    t0WKey, t0WSeq, t0WG, t0WPrev, t0HSlot, t0HF, t0ThrSeq,
                    d_outCompact, d_outOff, d_outTotalLen, outCompactCap, d_outLens, d_outDelays,
                    d_t1List, d_t1Count,
                    lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                    par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.t0MaxPop, t1Heur);
                gpu_price_warp_kernel<T1_WARPS, T1_HASH_BITS, T1_HEAP_CAP><<<T1_WARPS / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    dg, d_batchConns, sz, d_t1List, d_t1Count, d_gNext,
                    d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP,
                    t1WKey, t1WSeq, t1WG, t1WPrev, t1HSlot, t1HF, t1WarpSeq,
                    d_outCompact, d_outOff, d_outTotalLen, outCompactCap, d_outLens, d_outDelays,
                    par.useT15 ? d_t15List : nullptr, par.useT15 ? d_t15Count : nullptr,
                    lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                    par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.maxPop, t1Heur);
                CUDA_CHECK(cudaMemcpyAsync(h_t1CountPin, d_t1Count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            } else {
                gpu_price_warp_kernel<T1_WARPS, T1_HASH_BITS, T1_HEAP_CAP><<<T1_WARPS / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    dg, d_batchConns, sz, nullptr, nullptr, d_gNext,
                    d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP,
                    t1WKey, t1WSeq, t1WG, t1WPrev, t1HSlot, t1HF, t1WarpSeq,
                    d_outCompact, d_outOff, d_outTotalLen, outCompactCap, d_outLens, d_outDelays,
                    par.useT15 ? d_t15List : nullptr, par.useT15 ? d_t15Count : nullptr,
                    lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                    par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.maxPop, t1Heur);
            }
            if (par.useT15) {
                // Zero-sync GPU Tier-1.5 large-budget warp cascade (128 warps, 131k hash, 65k heap, 32k pop)!
                gpu_price_warp_kernel<T15_WARPS, T15_HASH_BITS, T15_HEAP_CAP><<<T15_WARPS / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    dg, d_batchConns, sz, d_t15List, d_t15Count, d_t15Next,
                    d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP,
                    t15WKey, t15WSeq, t15WG, t15WPrev, t15HSlot, t15HF, t15WarpSeq,
                    d_outCompact, d_outOff, d_outTotalLen, outCompactCap, d_outLens, d_outDelays,
                    nullptr, nullptr,
                    lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                    par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.t15MaxPop, t1Heur);
                CUDA_CHECK(cudaMemcpyAsync(h_t15CountPin, d_t15Count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            }
            // v0.21 GPU-resident pool commit (zero d_outCompact/d_poolP D2H, zero CPU add_path loop!)
            gpu_commit_pool_kernel<<<(sz + 255) / 256, 256, 0, stream>>>(
                sz, par.poolK, (int)d_arenaCap,
                d_batchConns, d_outCompact, d_outOff, d_outLens, d_outDelays, d_decodedCol,
                d_poolCount, d_poolOff, d_poolLen, d_poolDelay, d_poolP, d_poolHash,
                d_poolArena, d_arenaTop, d_fbList, d_fbCount, d_newColsCnt);
            // Copy ONLY 4 bytes (fbCount) D2H to check whether any Tier-2 CPU fallback is needed!
            CUDA_CHECK(cudaMemcpyAsync(h_fbCountPin, d_fbCount, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tPriceSum += now_s() - tp0;
            totalPricing += sz;
            if (par.useT0) totalT0Overflow += (long long)(*h_t1CountPin);
            if (par.useT15) {
                int t15n = *h_t15CountPin;
                int fbn  = *h_fbCountPin;
                totalT15 += t15n;
                if (t15n > fbn) totalT15Solved += (t15n - fbn);
            }

            int fbCnt = *h_fbCountPin;
            if (fbCnt > 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_fbListPin, d_fbList, (size_t)fbCnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fbConns.insert(fbConns.end(), h_fbListPin, h_fbListPin + fbCnt);
            }
        }
        // Coalesced Tier-2 OpenMP pass (ONLY executes on the tiny overflow tail!)
        if (!fbConns.empty()) {
            double tf0 = now_s();
            pull_pool_from_gpu();
            if (!pulledMeanField) {
                CUDA_CHECK(cudaMemcpyAsync(hSumQ, dg.sumQ, (size_t)P.N * sizeof(float), cudaMemcpyDeviceToHost, stream));
                if (hMuSyncedEp != hMuEpoch) {
                    CUDA_CHECK(cudaMemcpyAsync(hMu.data(), dg.mu, (size_t)P.N * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    hMuSyncedEp = hMuEpoch;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                pulledMeanField = true;
            }
            double tfA0 = now_s();
            tFbGatherSum += tfA0 - tf0;
            if (fbConns.size() > 16) {
                std::sort(fbConns.begin(), fbConns.end(), [&](int a, int b) {
                    int aa = (int)(P.bbXMax[a] - P.bbXMin[a] + 1) * (int)(P.bbYMax[a] - P.bbYMin[a] + 1);
                    int bb = (int)(P.bbXMax[b] - P.bbXMin[b] + 1) * (int)(P.bbYMax[b] - P.bbYMin[b] + 1);
                    return aa > bb;
                });
            }
            static int32_t fbBatchEp = 0;
            fbBatchEp++;
            totalFallbacks += (long long)fbConns.size();
            std::vector<std::vector<int32_t>> fbPaths(fbConns.size());
            std::vector<float> fbDlys(fbConns.size(), 0.0f);
            int nThr = std::min(maxThreads, std::max(1, (int)fbConns.size()));
            // Pure LPT schedule(dynamic, 1) + O(1) DirectAStarTable + opportunistic per-net netTab cache!
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nThr)
            for (int fi = 0; fi < (int)fbConns.size(); fi++) {
                int tid = omp_get_thread_num();
                int c = fbConns[fi];
                cpu_fallback_astar_impl(P, hSumQ, hMu,
                    netOff.data(), netConns.data(),
                    hPool.count.data(), hPool.off.data(), hPool.len.data(), hPool.arena.data(), hPool.prob.data(),
                    c, crit[c], lambda, effCap, par, fbBatchEp, fbScratch[tid], fbScratch[tid].direct, fbPaths[fi], fbDlys[fi]);
            }
            size_t oldArena = hPool.arena.size();
            h_dirtyConns.clear();
            for (int fi = 0; fi < (int)fbConns.size(); fi++) {
                if (!fbPaths[fi].empty()) {
                    int c = fbConns[fi];
                    if (hPool.add_path(c, fbPaths[fi].data(), (int)fbPaths[fi].size(), fbDlys[fi], h_decodedCol[c])) {
                        totalNewCols++;
                        h_dirtyConns.push_back(c);
                    }
                }
            }
            sync_pool_to_gpu(oldArena, h_dirtyConns);
            double tfEnd = now_s();
            tFbAstarSum += tfEnd - tfA0;
            tFbSum += tfEnd - tf0;
        }
    };

    // Optional persistent continuous spin buffers for pluggable Matrix-Free Ising solvers (SimCIM / dSB)
    float *d_spinX = nullptr, *d_spinY = nullptr;
    if (par.solverType == 1 || par.solverType == 2) {
        size_t spinCnt = (size_t)P.C * POOL_MAX;
        std::vector<float> initSpin(spinCnt, -2.0f); // sentinel triggers lazy sync from poolP
        CUDA_CHECK(cudaMalloc(&d_spinX, spinCnt * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_spinX, initSpin.data(), spinCnt * sizeof(float), cudaMemcpyHostToDevice));
        if (par.solverType == 2) {
            CUDA_CHECK(cudaMalloc(&d_spinY, spinCnt * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_spinY, 0, spinCnt * sizeof(float)));
        }
    }
    uint32_t solverStepCtr = 1u;

    // Criticality-ordered Gauss-Seidel sub-batch GPU sweep (dispatches FEM or pluggable Matrix-Free Ising solver!)
    auto sweep_gs_gpu = [&](const std::vector<int32_t>& list, int s, int e, float T, float lambda, float effCap, int nSub, float frac) {
        int len = e - s;
        if (len <= 0) return;
        int chunk = std::max(16, (len + nSub - 1) / std::max(1, nSub));
        int nInner = (par.solverType == 0) ? 1 : std::max(1, (par.solverType == 3 && par.solverSteps == 8) ? 4 : par.solverSteps);
        for (int p = s; p < e; p += chunk) {
            int clen = std::min(chunk, e - p);
            CUDA_CHECK(cudaMemcpyAsync(d_batchConns, list.data() + p, clen * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            for (int it = 0; it < nInner; it++) {
                double tw0 = now_s();
                if (par.solverType == 0) {
                    gpu_sweep_kernel<<<(clen + 255) / 256, 256, 0, stream>>>(
                        dg, d_batchConns, clen,
                        d_poolCount, d_poolOff, d_poolLen, d_poolDelay, d_poolArena, d_poolP,
                        T, par.damping, lambda, effCap, par.dlyBoost, par.congPower, par.wBaseFloor,
                        par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.critTemp, par.mixture);
                } else {
                    gpu_ising_step_kernel<<<(clen + 255) / 256, 256, 0, stream>>>(
                        dg, d_batchConns, clen,
                        d_poolCount, d_poolOff, d_poolLen, d_poolDelay, d_poolArena, d_poolP,
                        d_spinX, d_spinY, par.solverType, solverStepCtr++, frac,
                        T, lambda, par.dlyBoost, par.congPower, par.wBaseFloor,
                        par.wlWeight, par.timingWeight, par.shareExp, par.useBias, par.critTemp);
                }
                tSweepSum += now_s() - tw0;
                double tm0 = now_s();
                rebuild_meanfield_gpu();
                tMfSum += now_s() - tm0;
            }
        }
    };

    printf("GPU_INIT done in %.2fs (htCap=%uM, T0=%d/%d, T1_WARPS=%d, arenaCap=%zuM, cudaGraph=ON)\n",
           now_s() - tGpu0, htCap >> 20, par.useT0 ? T0_THREADS : 0, par.t0MaxPop, T1_WARPS, d_arenaCap >> 20);
    double tSolve0 = now_s();

    // ---- Round 0: zero-congestion initial columns across all C connections on GPU (exact t1Heur=1.0)!
    std::vector<int32_t> allConns(P.C);
    std::iota(allConns.begin(), allConns.end(), 0);
    price_batch_gpu(allConns, 0.0f, par.congCap, 1.0f);
    rebuild_meanfield_gpu();
    int over = 0, overNodes = 0;
    decode_and_mu_gpu(false, par.eta, over, overNodes, true);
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
        float T;
        if (par.annealMode == 1) {
            // Linear beta: beta(t) = beta_min + (beta_max - beta_min) * frac
            float bMin = 1.0f / par.T0, bMax = 1.0f / par.Tend;
            T = 1.0f / (bMin + (bMax - bMin) * frac);
        } else if (par.annealMode == 2) {
            // Inverse beta (linear T): T(t) = T0 - (T0 - Tend) * frac
            T = par.T0 + (par.Tend - par.T0) * frac;
        } else {
            // Exponential / geometric beta & T (default)
            T = par.T0 * std::pow(par.Tend / par.T0, frac);
        }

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
        CUDA_CHECK(cudaMemsetAsync(d_congConns, 0, sizeof(int32_t), stream));
        gpu_check_active_kernel<<<(P.C + 255) / 256, 256, 0, stream>>>(
            dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP, d_decodedCol,
            par.priceTh, par.lazyRatio, femMinCrit, doCritReroute,
            d_isActive, d_needsPrice, d_congConns);
        CUDA_CHECK(cudaMemcpyAsync(h_isActive.data(), d_isActive, P.C, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_needsPrice.data(), d_needsPrice, P.C, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        activeList.clear();
        for (int c = 0; c < P.C; c++) if (h_isActive[c]) activeList.push_back(c);
        if (par.critFirst && activeList.size() > 1) {
            std::sort(activeList.begin(), activeList.end(), [&](int a, int b) { return crit[a] > crit[b]; });
        }

        bool deepTiming = (!par.noHUS && P.V > 0 && preCpd > 1.5f * P.timingReqPs);
        float effCap = deepTiming
            ? ((overNodes > 200) ? par.congCap : (overNodes > 40 ? par.midCap : par.lowCap))
            : ((overNodes > 500) ? par.congCap : (overNodes > 50 ? 250.0f : 20000.0f));

        // Fast Gauss-Seidel chunked GPU pre-sweep on existing pools (r >= 2)
        if (par.preSweeps > 0 && r >= 2 && !activeList.empty()) {
            int nPreSub = 2;
            sweep_gs_gpu(activeList, 0, (int)activeList.size(), T, lambda, effCap, nPreSub, frac);
            // Re-check needsPrice after pre-sweep
            gpu_check_active_kernel<<<(P.C + 255) / 256, 256, 0, stream>>>(
                dg, d_poolCount, d_poolOff, d_poolLen, d_poolArena, d_poolP, d_decodedCol,
                par.priceTh, par.lazyRatio, femMinCrit, doCritReroute,
                d_isActive, d_needsPrice, d_congConns);
            CUDA_CHECK(cudaMemcpyAsync(h_needsPrice.data(), d_needsPrice, P.C, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Mini-batch GPU pricing + criticality-ordered Gauss-Seidel GPU softmax & mean-field update
        int totAct = (int)activeList.size();
        bool heavySLR = (crossSlrConns > 2000);
        int effMinB = heavySLR ? ((totAct <= 8192) ? 256 : std::min(par.minBatch, 1024)) : par.minBatch;
        int effMaxB = heavySLR ? std::min(par.maxBatch, 16384) : par.maxBatch;
        int effDiv  = heavySLR ? std::max(par.batchDiv, 16) : par.batchDiv;
        int bSize = par.jacobi ? std::max(1, totAct)
                               : std::max(effMinB, std::min(effMaxB, (totAct + effDiv - 1) / std::max(1, effDiv)));
        int nSub = par.jacobi ? 1 : ((totAct <= 1024) ? 4 : ((totAct <= 8192) ? 2 : 1));
        if (!par.jacobi && heavySLR && r >= 4 && over > 500) nSub = std::max(nSub, 4);
        bool allowPrice = (par.frozenPool == 0) || (r <= par.frozenPool);
        for (int s = 0; s < totAct; s += bSize) {
            int e = std::min(totAct, s + bSize);
            batchPriceList.clear();
            if (allowPrice) {
                for (int i = s; i < e; i++) {
                    int c = activeList[i];
                    if (h_needsPrice[c]) batchPriceList.push_back(c);
                }
            }
            if (!batchPriceList.empty()) {
                // v0.21: GPU-resident pool commit reads live d_poolP directly on GPU (zero d_poolP D2H stall!)
                float savedHeur = par.fbHeur; int savedCap = par.cpuMaxPop;
                if (r >= 16) { par.fbHeur = 1.0f; par.cpuMaxPop = std::max(par.cpuMaxPop, 180000); }
                else if (heavySLR) { par.fbHeur = 1.0f; par.cpuMaxPop = std::max(par.cpuMaxPop, 200000); }
                float curT1Heur = (r < par.t1HeurEnd) ? par.t1Heur : 1.0f;
                price_batch_gpu(batchPriceList, lambda, effCap, curT1Heur);
                par.fbHeur = savedHeur; par.cpuMaxPop = savedCap;
            }
            sweep_gs_gpu(activeList, s, e, T, lambda, effCap, nSub, frac);
        }

        double td0 = now_s();
        float etaEff = (deepTiming && overNodes <= 1000) ? par.husEta : par.eta;
        decode_and_mu_gpu(true, etaEff, over, overNodes, false);
        hMuEpoch++;
        tDecodeSum += now_s() - td0;

        if (over == 0 || over >= 200 || r % 3 == 0) {
            double ts1 = now_s();
            cpd = run_sta(P, connDelay, par, crit);
            CUDA_CHECK(cudaMemcpyAsync(dg.crit, crit.data(), P.C * sizeof(float), cudaMemcpyHostToDevice, stream));
            tStaSum += now_s() - ts1;
        }

        CUDA_CHECK(cudaMemcpyAsync(h_newColsPin, d_newColsCnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        long long dispCols = totalNewCols + (long long)(*h_newColsPin);
        printf("GPU_FEM round=%d T=%.4f lambda=%.2f over=%d overNodes=%d active=%d cpd=%.0f pricing=%lld newCols=%lld fb=%lld time=%.2fs\n",
               r, T, lambda, over, overNodes, totAct, cpd, totalPricing, dispCols, totalFallbacks, now_s() - tSolve0);
        fflush(stdout);

        if (over == 0) break;
        int earlyOver = std::min(60, std::max(5, P.C / 5000));
        if (r >= 18 && over <= earlyOver && stall >= 2) break;
        if (over < bestOver * 0.97f) {
            bestOver = over; stall = 0;
            lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow);
        } else {
            stall++;
            lambda = std::min(par.lambdaMax, lambda * par.lambdaGrow * (1.0f + 0.25f * stall));
        }
        if (r < maxRounds && !(r >= par.rounds && (over <= 500 || stall >= 3))) {
            double tm0 = now_s();
            rebuild_meanfield_gpu();
            tMfSum += now_s() - tm0;
        }
    }

    // Final single sync of GPU-resident pool to host for Layer-2/3 legalization & export
    pull_pool_from_gpu();
    CUDA_CHECK(cudaMemcpyAsync(h_newColsPin, d_newColsCnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&lastActSlots, dg.htActiveCount, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    totalNewCols += (long long)(*h_newColsPin);

    double solveTime = now_s() - tSolve0;
    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);
    double vramMB = (double)(totalMem - freeMem) / (1024.0 * 1024.0);
    size_t exactBytes = selfVramBytes
        + (size_t)P.N * (3 * sizeof(float) + sizeof(int32_t)) + (size_t)P.C * sizeof(float)
        + (size_t)htCap * (sizeof(uint64_t) + 3 * sizeof(int32_t) + 3 * sizeof(float))
        + (par.useT0 ? (size_t)T0_THREADS * (T0_HASH_CAP * (3 * sizeof(int32_t) + sizeof(float)) + T0_HEAP_CAP * (sizeof(int32_t) + sizeof(float))) + (size_t)priceChunk * sizeof(int32_t) : 0)
        + (size_t)T1_WARPS * (T1_HASH_CAP * (3 * sizeof(int32_t) + sizeof(float)) + T1_HEAP_CAP * (sizeof(int32_t) + sizeof(float)))
        + (par.useT15 ? (size_t)T15_WARPS * (T15_HASH_CAP * (3 * sizeof(int32_t) + sizeof(float)) + T15_HEAP_CAP * (sizeof(int32_t) + sizeof(float))) : 0)
        + (size_t)P.C * (sizeof(int32_t) + POOL_MAX * (2 * sizeof(int32_t) + 2 * sizeof(float) + sizeof(uint64_t)) + 2 * sizeof(int32_t) + sizeof(float) + 2)
        + (size_t)outCompactCap * sizeof(int32_t) + (size_t)priceChunk * (3 * sizeof(int32_t) + sizeof(float))
        + (size_t)dirtyCap * (2 * sizeof(int32_t) + POOL_MAX * (2 * sizeof(int32_t) + 2 * sizeof(float) + sizeof(uint64_t)))
        + d_arenaCap * sizeof(int32_t);
    double selfVramMB = (double)exactBytes / (1024.0 * 1024.0);
    double t0HitPct = (par.useT0 && totalPricing > 0) ? (100.0 * (double)(totalPricing - totalT0Overflow) / (double)totalPricing) : 0.0;
    printf("GPU_FEM_DONE over=%d overNodes=%d cpd=%.0f solve_s=%.2f (t1=%.2fs t15=%.2fs fbg=%.2fs fba=%.2fs fb=%.2fs sweep=%.2fs mf=%.2fs decode=%.2fs sta=%.2fs) pricing=%lld t0Hit=%.1f%% newCols=%lld t15=%lld/%lld fb=%lld graphs=%lld activePairs=%d arenaElems=%zu vramMB=%.0f selfVramMB=%.0f\n",
           over, overNodes, cpd, solveTime, tPriceSum, tT15Sum, tFbGatherSum, tFbAstarSum, tFbSum, tSweepSum, tMfSum, tDecodeSum, tStaSum,
           totalPricing, t0HitPct, totalNewCols, totalT15Solved, totalT15, totalFallbacks, graphLaunches, lastActSlots, hPool.arena.size(), vramMB, selfVramMB);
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

    // Self-contained Layer-2 C++ Complete 0-Overlap Legalizer (v0.20):
    // Phase 2A: Hard-block zero-overlap fast probe (<0.2s, clears 85-99% of residual FEM conflicts cleanly)
    // Phase 2B: Clean PathFinder escalation (decoupled hPol, deadlock tile neighbor rip-up, full-chip BB) -> 0 overlaps!
    int finalOver = over;
    if (!par.noPolish && over > 0) {
        double tp0 = now_s();
        int femOver = over;
        std::vector<int32_t> dOcc(P.N, 0);
        std::vector<int32_t> overList;
        std::vector<uint8_t> inOverList(P.N, 0);
        auto track_over = [&](int v) {
            if (dOcc[v] > 1 && !inOverList[v]) { inOverList[v] = 1; overList.push_back(v); }
        };
        // Persistent O(1) incremental (netId, node) -> count table for multi-fanout nets!
        // Eliminates O(fanout * pathLen) stamp_other_net_conns scans (16,000x faster on fanout=1356 nets!)
        struct PolCntSlot { uint64_t key; int32_t cnt; };
        size_t mfNodesEst = 0;
        for (int c = 0; c < P.C; c++) {
            if (P.netFanout[P.connNet[c]] > 1) mfNodesEst += finalPaths[c].size();
        }
        size_t pCntCap = 65536;
        while (pCntCap < mfNodesEst * 2 + 1024) pCntCap <<= 1;
        std::vector<PolCntSlot> pCntTab(pCntCap, {UINT64_MAX, 0});
        uint64_t pCntMask = pCntCap - 1;
        size_t pCntUsed = 0;
        auto pol_cnt_rehash = [&]() {
            size_t newCap = pCntCap << 1;
            std::vector<PolCntSlot> nt(newCap, {UINT64_MAX, 0});
            uint64_t nm = newCap - 1;
            size_t newUsed = 0;
            for (const auto& s : pCntTab) {
                if (s.key != UINT64_MAX && s.cnt > 0) {
                    uint64_t idx = (uint64_t)mix64_host(s.key) & nm;
                    while (nt[idx].key != UINT64_MAX) idx = (idx + 1) & nm;
                    nt[idx] = s;
                    newUsed++;
                }
            }
            pCntTab.swap(nt); pCntCap = newCap; pCntMask = nm; pCntUsed = newUsed;
        };
        auto pol_cnt_get = [&](int32_t netId, int32_t v) -> int32_t {
            uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
            uint64_t idx = (uint64_t)mix64_host(key) & pCntMask;
            while (true) {
                uint64_t k = pCntTab[idx].key;
                if (k == UINT64_MAX) return 0;
                if (k == key) return pCntTab[idx].cnt;
                idx = (idx + 1) & pCntMask;
            }
        };
        auto pol_cnt_add = [&](int32_t netId, int32_t v, int32_t delta) -> int32_t {
            if (pCntUsed * 5 >= pCntCap * 3) pol_cnt_rehash();
            uint64_t key = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
            uint64_t idx = (uint64_t)mix64_host(key) & pCntMask;
            while (true) {
                uint64_t k = pCntTab[idx].key;
                if (k == UINT64_MAX) {
                    pCntTab[idx].key = key;
                    pCntTab[idx].cnt = delta;
                    pCntUsed++;
                    return 0;
                }
                if (k == key) {
                    int32_t oldC = pCntTab[idx].cnt;
                    pCntTab[idx].cnt = oldC + delta;
                    return oldC;
                }
                idx = (idx + 1) & pCntMask;
            }
        };
        auto update_conn_occ = [&](int c, int delta) {
            const auto& path = finalPaths[c];
            int len = (int)path.size();
            if (len <= 0) return;
            int netId = P.connNet[c];
            int sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            bool mf = P.netFanout[netId] > 1;
            int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) {
                int v = path[p];
                if (!mf) {
                    dOcc[v] += delta;
                    if (delta > 0) track_over(v);
                } else {
                    int prevC = pol_cnt_add(netId, v, delta);
                    if (delta > 0 && prevC == 0) { dOcc[v]++; track_over(v); }
                    else if (delta < 0 && prevC == 1) { dOcc[v]--; }
                }
            }
        };
        for (int c = 0; c < P.C; c++) update_conn_occ(c, +1);

        std::vector<uint8_t> touched(P.C, 0);
        std::vector<int32_t> touchedList;
        std::vector<int32_t> extraPad(P.C, 0);
        CpuAStarScratch& polSc = fbScratch[0];
        polSc.init(P.N);
        if (polSc.hF.capacity() < 65536) { polSc.hF.reserve(65536); polSc.hNode.reserve(65536); }
        auto pol_heap_push = [&](float f, int32_t node) {
            size_t i = polSc.hF.size();
            polSc.hF.push_back(f); polSc.hNode.push_back(node);
            float* hf = polSc.hF.data(); int32_t* hn = polSc.hNode.data();
            while (i > 0) {
                size_t p = (i - 1) >> 1;
                if (hf[p] <= f) break;
                hf[i] = hf[p]; hn[i] = hn[p]; i = p;
            }
            hf[i] = f; hn[i] = node;
        };
        auto pol_heap_pop = [&]() -> int32_t {
            float* hf = polSc.hF.data(); int32_t* hn = polSc.hNode.data();
            int32_t res = hn[0];
            size_t n = polSc.hF.size() - 1;
            float lastF = hf[n]; int32_t lastN = hn[n];
            polSc.hF.pop_back(); polSc.hNode.pop_back();
            if (n > 0) {
                size_t i = 0, half = n >> 1;
                while (i < half) {
                    size_t l = (i << 1) + 1, r = l + 1;
                    if (r < n && hf[r] < hf[l]) l = r;
                    if (lastF <= hf[l]) break;
                    hf[i] = hf[l]; hn[i] = hn[l]; i = l;
                }
                hf[i] = lastF; hn[i] = lastN;
            }
            return res;
        };
        auto calc_dly_path = [&](const std::vector<int32_t>& path) -> float {
            if (path.empty()) return 0.0f;
            float d = P.delay[path.back()];
            for (int i = (int)path.size() - 2; i >= 0; i--) {
                bool lp = (P.nodeFlags[path[i + 1]] & 1) != 0;
                bool lc = (P.nodeFlags[path[i]] & 1) != 0;
                d += P.delay[path[i]] + ((lp && lc) ? 45.0f : 0.0f);
            }
            return d;
        };
        std::vector<uint8_t> isRipped(P.C, 0);
        auto is_conn_congested = [&](int c) -> bool {
            const auto& path = finalPaths[c];
            int len = (int)path.size();
            if (len <= 0) return true;
            int sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
            int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
            for (int p = uS; p < uE; p++) if (dOcc[path[p]] > 1) return true;
            return false;
        };
        auto recount_over = [&]() -> int {
            int ov = 0;
            size_t wr = 0;
            for (size_t idx = 0; idx < overList.size(); idx++) {
                int v = overList[idx];
                if (dOcc[v] > 1) { ov += dOcc[v] - 1; overList[wr++] = v; }
                else inOverList[v] = 0;
            }
            overList.resize(wr);
            return ov;
        };

        std::unordered_map<int32_t, std::vector<int32_t>> bestSavedPaths;
        std::unordered_map<int32_t, float> bestSavedDly;
        int curOver = femOver;
        double tpLoop0 = now_s();

        // ---- Phase 2A: Zero-Overlap Hard-Block Fast Probe (up to 3 fast passes, strictly non-increasing overlaps!)
        int probeSolved = 0;
        for (int pass = 1; pass <= 3 && curOver > 0 && (now_s() - tpLoop0) < 4.0; pass++) {
            std::vector<int> cong;
            for (int c = 0; c < P.C; c++) if (is_conn_congested(c)) cong.push_back(c);
            if (cong.empty()) break;
            std::sort(cong.begin(), cong.end(), [&](int a, int b) { return crit[a] < crit[b]; });
            int bbPad = 12 * pass;
            int maxPops = (pass == 1) ? 12000 : ((pass == 2) ? 24000 : 40000);
            int passMoved = 0;
            for (int c : cong) {
                if ((now_s() - tpLoop0) >= 4.0) break;
                if (!is_conn_congested(c)) continue;
                int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
                update_conn_occ(c, -1);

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
                float shareW = std::pow(rawW, par.shareExp);
                float wl = wBase * (1.0f - par.wlWeight), estWl = wBase * par.wlWeight;
                float dlyW = par.dlyBoost * cr * (1.0f - par.timingWeight) * 0.01f;
                float estDlyW = par.dlyBoost * cr * par.timingWeight;
                float polHeur = (cr > 0.85f) ? 1.0f : 1.12f;
                int fo = P.netFanout[netId], dHpwl = P.netDoubleHpwl[netId];
                bool applyBias = (par.useBias != 0) && (fo > 1) && (dHpwl > 0);
                float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
                float netXC = P.netXCenter[netId], netYC = P.netYCenter[netId];

                auto isTgt = [&](int v) {
                    if (v == sink) return true;
                    for (int i = 0; i < altC; i++) if (P.connAltSinks[altS + i] == v) return true;
                    return false;
                };
                polSc.direct.reset(P.N);
                polSc.hF.clear(); polSc.hNode.clear();
                polSc.direct.relax_and_insert(src, 0.0f, -1);
                pol_heap_push(0.0f, src);
                int found = -1, polPops = 0;
                while (!polSc.hF.empty() && polPops < maxPops) {
                    int u = pol_heap_pop();
                    float uG = 0.0f; int32_t uPrev = -1;
                    if (!polSc.direct.try_close(u, uG, uPrev)) continue;
                    polPops++;
                    if (isTgt(u)) { found = u; break; }
                    bool lp = (P.nodeFlags[u] & 1) != 0;
                    uint8_t uType = P.nodeType[u];
                    int32_t gpTile = (uPrev >= 0) ? P.tileAddr[uPrev] : -1;
                    for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
                        int ch = P.colIdx[e];
                        bool tgt = isTgt(ch);
                        if (!tgt) {
                            if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                                    sinkType, sinkTile, sinkTileX, sinkTileY,
                                                    sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
                        } else if (altC == 0) {
                            polSc.direct.force_set_prev(ch, u);
                            found = ch;
                            break;
                        }
                        int occV = dOcc[ch];
                        float sBase = 1.0f;
                        if (occV > 0) {
                            float myC = (fo > 1) ? (float)pol_cnt_get(netId, ch) : 0.0f;
                            int o = occV - (myC > 0.0f ? 1 : 0);
                            if (o > 0) continue; // Hard-block any node used by another net!
                            if (fo > 1 && myC > 0.0f) sBase = 1.0f / (1.0f + shareW * myC);
                        }
                        float base = P.baseCost[ch];
                        float nodeCost = base * wBase * sBase;
                        if (applyBias) {
                            float dist = std::fabs((float)P.endX[ch] - netXC) + std::fabs((float)P.endY[ch] - netYC);
                            nodeCost += std::min(biasCoeff * base * dist, nodeCost * 0.5f);
                        }
                        float pc = nodeCost + wl * P.length[ch] * sBase;
                        float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
                        float ng = uG + pc + dlyW * (P.delay[ch] + extra);
                        if (!polSc.direct.relax_and_insert(ch, ng, u)) continue;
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
                        float nf = ng + polHeur * (estWl * (dx + dy) + estDlyW * (0.32f * dx + 0.16f * dy));
                        pol_heap_push(nf, ch);
                    }
                    if (found >= 0) break;
                }
                if (found >= 0) {
                    std::vector<int32_t> np;
                    for (int cur = found; cur >= 0; cur = polSc.direct.get_prev(cur)) np.push_back(cur);
                    if (!np.empty() && np.back() == src) {
                        if (!touched[c]) {
                            touched[c] = 1;
                            touchedList.push_back(c);
                            bestSavedPaths[c] = finalPaths[c];
                            bestSavedDly[c] = connDelay[c];
                        }
                        finalPaths[c] = std::move(np);
                        connDelay[c] = calc_dly_path(finalPaths[c]);
                        passMoved++; probeSolved++;
                    }
                }
                update_conn_occ(c, +1);
            }
            curOver = recount_over();
            if (passMoved == 0) break;
        }

        // ---- Phase 2B: Dynamic Cascade-Ripple PathFinder Legalizer (v0.20)
        // Scans connections dynamically so bumped neighbors yield within the same pass, expands BB (+1 X, +2 Y)
        // only for still-congested connections, uses balanced wFloor>=0.25 + strong hStep=2.0 + single-visit A*.
        int bestPolOver = curOver, polStall = 0;
        if (curOver > 0) {
            for (int tc : touchedList) {
                bestSavedPaths[tc] = finalPaths[tc];
                bestSavedDly[tc] = connDelay[tc];
            }
            std::vector<int32_t> xMinA(P.C), xMaxA(P.C), yMinA(P.C), yMaxA(P.C);
            for (int c = 0; c < P.C; c++) {
                xMinA[c] = P.bbXMin[c]; xMaxA[c] = P.bbXMax[c];
                yMinA[c] = P.bbYMin[c]; yMaxA[c] = P.bbYMax[c];
            }
            std::vector<float> hPol(P.N, 1.0f);
            float pPres = 8.0f;
            float hStep = 2.0f;
            int maxPit = par.legalMaxIter;
            double maxSec = (double)par.legalTimeSec;
            const int polMaxPop = 2000000;
            for (int pit = 1; pit <= maxPit && curOver > 0 && (now_s() - tpLoop0) < maxSec; pit++) {
                int pitRouted = 0;
                for (int c = 0; c < P.C; c++) {
                    if (!is_conn_congested(c)) continue;
                    if ((now_s() - tpLoop0) >= maxSec) break;
                    pitRouted++;
                    int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
                    update_conn_occ(c, -1);

                    int altS = P.connAltStart[c], altC = P.connAltCount[c];
                    int xMin = xMinA[c], xMax = xMaxA[c];
                    int yMin = yMinA[c], yMax = yMaxA[c];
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
                    // Balanced congestion floor (>=0.25) ensures critical connections still yield to congestion;
                    // transactional Push-Aside (Layer 2.5) recovers/improves CPD immediately after 0-overlap closure.
                    float wBase = std::max(0.25f, rawW);
                    float effPres = pPres;
                    float shareW = std::pow(rawW, par.shareExp);
                    float wl = wBase * (1.0f - par.wlWeight), estWl = wBase * par.wlWeight;
                    float dlyScale = (pit <= 4) ? 0.5f : 0.15f;
                    float dlyW = dlyScale * cr * (1.0f - par.timingWeight) * 0.01f;
                    float estDlyW = dlyScale * cr * par.timingWeight;
                    float pH = (cr > 0.85f) ? 1.0f : 1.35f;
                    int fo = P.netFanout[netId], dHpwl = P.netDoubleHpwl[netId];
                    bool applyBias = (par.useBias != 0) && (fo > 1) && (dHpwl > 0);
                    float biasCoeff = applyBias ? (wBase / ((float)fo * (float)dHpwl)) : 0.0f;
                    float netXC = P.netXCenter[netId], netYC = P.netYCenter[netId];

                    auto isTgt = [&](int v) {
                        if (v == sink) return true;
                        for (int i = 0; i < altC; i++) if (P.connAltSinks[altS + i] == v) return true;
                        return false;
                    };
                    polSc.direct.reset(P.N);
                    polSc.hF.clear(); polSc.hNode.clear();
                    polSc.direct.visit_once(src, 0.0f, -1);
                    pol_heap_push(0.0f, src);
                    int found = -1, polPops = 0;
                    while (!polSc.hF.empty() && polPops < polMaxPop) {
                        int u = pol_heap_pop();
                        float uG = 0.0f; int32_t uPrev = -1;
                        if (!polSc.direct.try_close(u, uG, uPrev)) continue;
                        polPops++;
                        if (isTgt(u)) { found = u; break; }
                        bool lp = (P.nodeFlags[u] & 1) != 0;
                        uint8_t uType = P.nodeType[u];
                        int32_t gpTile = (uPrev >= 0) ? P.tileAddr[uPrev] : -1;
                        for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
                            int ch = P.colIdx[e];
                            if (polSc.direct.is_visited(ch)) continue;
                            bool tgt = isTgt(ch);
                            if (!tgt) {
                                if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                                        sinkType, sinkTile, sinkTileX, sinkTileY,
                                                        sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
                            } else if (altC == 0) {
                                polSc.direct.force_set_prev(ch, u);
                                found = ch;
                                break;
                            }
                            int occV = dOcc[ch];
                            float base = P.baseCost[ch], hist = hPol[ch];
                            float sBase = 1.0f, presTerm = 1.0f;
                            if (occV > 0) {
                                float myC = (fo > 1) ? (float)pol_cnt_get(netId, ch) : 0.0f;
                                float o = (float)(occV - (myC > 0.0f ? 1 : 0));
                                if (fo > 1 && myC > 0.0f) sBase = 1.0f / (1.0f + shareW * myC);
                                if (o > 0.0f) presTerm = 1.0f + effPres * o;
                            }
                            float nodeCost = base * hist * presTerm * wBase * sBase;
                            if (applyBias) {
                                float dist = std::fabs((float)P.endX[ch] - netXC) + std::fabs((float)P.endY[ch] - netYC);
                                nodeCost += std::min(biasCoeff * base * dist, nodeCost * 0.5f);
                            }
                            float pc = nodeCost + wl * P.length[ch] * sBase;
                            float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
                            float ng = uG + pc + dlyW * (P.delay[ch] + extra);
                            if (!polSc.direct.visit_once(ch, ng, u)) continue;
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
                            float nf = ng + pH * (estWl * (dx + dy) * sBase + estDlyW * (0.32f * dx + 0.16f * dy));
                            pol_heap_push(nf, ch);
                        }
                        if (found >= 0) break;
                    }
                    if (found >= 0) {
                        std::vector<int32_t> np;
                        for (int cur = found; cur >= 0; cur = polSc.direct.get_prev(cur)) np.push_back(cur);
                        if (!np.empty() && np.back() == src) {
                            if (!touched[c]) {
                                touched[c] = 1;
                                touchedList.push_back(c);
                                bestSavedPaths[c] = finalPaths[c];
                                bestSavedDly[c] = connDelay[c];
                            }
                            finalPaths[c] = std::move(np);
                            connDelay[c] = calc_dly_path(finalPaths[c]);
                        }
                    } else {
                        xMinA[c] -= 8; xMaxA[c] += 8; yMinA[c] -= 16; yMaxA[c] += 16;
                    }
                    update_conn_occ(c, +1);
                }
                if (pitRouted == 0) break;
                curOver = 0;
                size_t wr = 0;
                for (size_t idx = 0; idx < overList.size(); idx++) {
                    int v = overList[idx];
                    if (dOcc[v] > 1) {
                        curOver += dOcc[v] - 1;
                        hPol[v] += hStep * (float)(dOcc[v] - 1);
                        overList[wr++] = v;
                    } else {
                        inOverList[v] = 0;
                    }
                }
                overList.resize(wr);
                if (curOver > 0) {
                    for (int c = 0; c < P.C; c++) {
                        if (is_conn_congested(c)) {
                            xMinA[c] -= 1; xMaxA[c] += 1; yMinA[c] -= 2; yMaxA[c] += 2;
                        }
                    }
                }
                pPres = std::min(1e5f, pPres * 1.35f);
                if (curOver < bestPolOver) {
                    bestPolOver = curOver; polStall = 0;
                    if (curOver > 0) {
                        for (int tc : touchedList) {
                            bestSavedPaths[tc] = finalPaths[tc];
                            bestSavedDly[tc] = connDelay[tc];
                        }
                    }
                } else if (++polStall >= 20 && pit >= 50) break;
            }
            if (curOver > bestPolOver) {
                for (int tc : touchedList) {
                    finalPaths[tc] = std::move(bestSavedPaths[tc]);
                    connDelay[tc] = bestSavedDly[tc];
                }
                curOver = bestPolOver;
            }
        }
        finalOver = curOver;
        int polCnt = (int)touchedList.size();
        cpd = run_sta(P, connDelay, par, crit);
        printf("GPU_POLISH fem_over=%d final_over=%d probe_solved=%d polished_conns=%d fem_kept=%.4f%% cpd=%.0f polish_s=%.2f total_solve_s=%.2f\n",
               femOver, curOver, probeSolved, polCnt, 100.0 * (P.C - polCnt) / std::max(1, P.C), cpd,
               now_s() - tp0, now_s() - tSolve0);
    }

    // Optional paired-ablation snapshot of exact Layer-2 routes before Push-Aside polish
    if (par.dumpPreCrit && par.dumpPreCrit[0]) {
        FILE* fpre = fopen(par.dumpPreCrit, "wb");
        if (fpre) {
            std::vector<int32_t> rOff(P.C + 1, 0), rNodes;
            rNodes.reserve((size_t)P.C * 20);
            for (int c = 0; c < P.C; c++) {
                rOff[c] = (int32_t)rNodes.size();
                rNodes.insert(rNodes.end(), finalPaths[c].begin(), finalPaths[c].end());
            }
            rOff[P.C] = (int32_t)rNodes.size();
            int32_t rmagic = 0x52544531, L = (int32_t)rNodes.size();
            fwrite(&rmagic, 4, 1, fpre); fwrite(&P.C, 4, 1, fpre); fwrite(&L, 4, 1, fpre);
            fwrite(rOff.data(), 4, P.C + 1, fpre); fwrite(rNodes.data(), 4, L, fpre);
            fclose(fpre);
            printf("WROTE_PRE_CRIT %s (C=%d L=%d)\n", par.dumpPreCrit, P.C, L);
        }
    }

    // Post-Legalization Transactional Critical-Path Push-Aside Timing Polish (v16b)
    // Strictly preserves exact overlap count (0 new overlaps) via atomic commit/rollback!
    // Gated at finalOver <= 8 to preserve rapid clean convergence on all designs.
    if (!par.noPolish && par.critPolish && P.V > 0 && finalOver <= par.critPolMaxOver) {
        double tcp0 = now_s();
        float cpdBefore = run_sta(P, connDelay, par, crit);
        bool anyCritCand = false;
        for (int c = 0; c < P.C; c++) {
            if (crit[c] >= par.critPolMinCrit && connDelay[c] > 0.0f && !finalPaths[c].empty()) {
                anyCritCand = true; break;
            }
        }
        if (!anyCritCand) {
            printf("GPU_CRIT_POLISH passes=0 moves=0 push_moves=0 over_chk=%d cpd_before=%.0f cpd_after=%.0f delta_ps=0 time_s=%.2f total_solve_s=%.2f\n",
                   finalOver, cpdBefore, cpdBefore, now_s() - tcp0, now_s() - tSolve0);
            fflush(stdout);
        } else {
        std::vector<int32_t> dOcc(P.N, 0), nodeOwnerNet(P.N, -1);
        // Zero-malloc flat open-addressed table for multi-fanout nets only (1-fanout nets bypass hash map completely!)
        struct FlatCntSlot { uint64_t key; int32_t cnt; };
        size_t mfNodesEst = 0;
        for (int c = 0; c < P.C; c++) {
            if (P.netFanout[P.connNet[c]] > 1) mfNodesEst += finalPaths[c].size();
        }
        size_t cntCap = 65536;
        while (cntCap < mfNodesEst * 2 + 1024) cntCap <<= 1;
        std::vector<FlatCntSlot> cntTab(cntCap, {UINT64_MAX, 0});
        uint64_t cntMask = cntCap - 1;
        size_t cntUsed = 0;
        auto cnt_rehash = [&]() {
            size_t nc = cntTab.size() << 1;
            std::vector<FlatCntSlot> nt(nc, {UINT64_MAX, 0});
            uint64_t nm = nc - 1;
            size_t nu = 0;
            for (const auto& s : cntTab) {
                if (s.key != UINT64_MAX && s.cnt > 0) {
                    uint64_t idx = (uint64_t)mix64_host(s.key) & nm;
                    while (nt[idx].key != UINT64_MAX) idx = (idx + 1) & nm;
                    nt[idx] = s;
                    nu++;
                }
            }
            cntTab.swap(nt);
            cntMask = nm;
            cntUsed = nu;
        };
        auto cnt_add = [&](uint64_t k, int delta) -> int32_t {
            if (delta > 0 && cntUsed * 5 >= cntTab.size() * 3) cnt_rehash();
            uint64_t idx = (uint64_t)mix64_host(k) & cntMask;
            uint64_t firstZero = UINT64_MAX;
            while (true) {
                auto& s = cntTab[idx];
                if (s.key == UINT64_MAX) {
                    if (delta <= 0) return 0;
                    auto& dst = (firstZero != UINT64_MAX) ? cntTab[firstZero] : s;
                    if (firstZero == UINT64_MAX) cntUsed++;
                    dst.key = k;
                    dst.cnt = delta;
                    return delta;
                }
                if (s.key == k) {
                    s.cnt += delta;
                    return s.cnt;
                }
                if (s.cnt == 0 && firstZero == UINT64_MAX) firstZero = idx;
                idx = (idx + 1) & cntMask;
            }
        };

        auto calc_path_delay = [&](const std::vector<int32_t>& p) -> float {
            if (p.empty()) return 0.0f;
            float d = P.delay[p.back()];
            for (int i = (int)p.size() - 2; i >= 0; i--) {
                bool lp = (P.nodeFlags[p[i + 1]] & 1) != 0;
                bool lc = (P.nodeFlags[p[i]] & 1) != 0;
                d += P.delay[p[i]] + ((lp && lc) ? 45.0f : 0.0f);
            }
            return d;
        };
        auto path_range = [&](int c, const std::vector<int32_t>& path, int& uS, int& uE) {
            int len = (int)path.size();
            int sink = P.connSink[c];
            bool hasAlt = P.connAltCount[c] > 0;
            uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
            uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
        };
        auto add_occ = [&](int c, int delta) {
            const auto& path = finalPaths[c];
            if (path.empty()) return;
            int netId = P.connNet[c], uS = 0, uE = 0;
            path_range(c, path, uS, uE);
            if (P.netFanout[netId] <= 1) {
                if (delta > 0) {
                    for (int p = uS; p < uE; p++) {
                        int v = path[p];
                        dOcc[v]++;
                        nodeOwnerNet[v] = (dOcc[v] == 1) ? netId : -2;
                    }
                } else {
                    for (int p = uS; p < uE; p++) {
                        int v = path[p];
                        dOcc[v]--;
                        if (dOcc[v] == 0) nodeOwnerNet[v] = -1;
                        else if (dOcc[v] > 1) nodeOwnerNet[v] = -2;
                    }
                }
                return;
            }
            for (int p = uS; p < uE; p++) {
                int v = path[p];
                uint64_t k = ((uint64_t)(uint32_t)netId << 32) | (uint32_t)v;
                int32_t newCnt = cnt_add(k, delta);
                if (delta > 0) {
                    if (newCnt == 1) {
                        dOcc[v]++;
                        nodeOwnerNet[v] = (dOcc[v] == 1) ? netId : -2;
                    }
                } else {
                    if (newCnt == 0) {
                        dOcc[v]--;
                        if (dOcc[v] == 0) nodeOwnerNet[v] = -1;
                        else if (dOcc[v] > 1) nodeOwnerNet[v] = -2;
                    }
                }
            }
        };
        for (int c = 0; c < P.C; c++) add_occ(c, +1);

        std::vector<int32_t> netOff(P.M + 1, 0);
        for (int c = 0; c < P.C; c++) netOff[P.connNet[c] + 1]++;
        for (int m = 0; m < P.M; m++) netOff[m + 1] += netOff[m];
        std::vector<int32_t> netConns(P.C), netCur = netOff;
        for (int c = 0; c < P.C; c++) netConns[netCur[P.connNet[c]]++] = c;

        CpuAStarScratch& cpSc = fbScratch[0];
        cpSc.init(P.N);
        if (cpSc.hF.capacity() < 65536) { cpSc.hF.reserve(65536); cpSc.hNode.reserve(65536); }
        auto cp_heap_push = [&](float f, int32_t node) {
            size_t i = cpSc.hF.size();
            cpSc.hF.push_back(f); cpSc.hNode.push_back(node);
            float* hf = cpSc.hF.data(); int32_t* hn = cpSc.hNode.data();
            while (i > 0) {
                size_t p = (i - 1) >> 1;
                if (hf[p] <= f) break;
                hf[i] = hf[p]; hn[i] = hn[p]; i = p;
            }
            hf[i] = f; hn[i] = node;
        };
        auto cp_heap_pop = [&]() -> int32_t {
            float* hf = cpSc.hF.data(); int32_t* hn = cpSc.hNode.data();
            int32_t res = hn[0];
            size_t n = cpSc.hF.size() - 1;
            float lastF = hf[n]; int32_t lastN = hn[n];
            cpSc.hF.pop_back(); cpSc.hNode.pop_back();
            if (n > 0) {
                size_t i = 0, half = n >> 1;
                while (i < half) {
                    size_t l = (i << 1) + 1, r = l + 1;
                    if (r < n && hf[r] < hf[l]) l = r;
                    if (lastF <= hf[l]) break;
                    hf[i] = hf[l]; hn[i] = hn[l]; i = l;
                }
                hf[i] = lastF; hn[i] = lastN;
            }
            return res;
        };
        std::vector<float> netMaxCrit(P.M, 0.0f);
        int totalMoves = 0, totalPushMoves = 0, passesDone = 0;
        float curCpd = cpdBefore;

        for (int pr = 1; pr <= par.critPolRounds && (now_s() - tcp0) < par.critPolMaxS; pr++) {
            passesDone = pr;
            float passCpd0 = curCpd;
            std::fill(netMaxCrit.begin(), netMaxCrit.end(), 0.0f);
            for (int c = 0; c < P.C; c++) {
                int m = P.connNet[c];
                if (crit[c] > netMaxCrit[m]) netMaxCrit[m] = crit[c];
            }
            std::vector<int> cands;
            for (int c = 0; c < P.C; c++) {
                if (crit[c] < par.critPolMinCrit || connDelay[c] <= 0.0f || finalPaths[c].empty()) continue;
                int uS = 0, uE = 0;
                path_range(c, finalPaths[c], uS, uE);
                bool clean = true;
                for (int p = uS; p < uE; p++) if (dOcc[finalPaths[c][p]] > 1) { clean = false; break; }
                if (clean) cands.push_back(c);
            }
            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [&](int a, int b) {
                if (std::fabs(crit[a] - crit[b]) > 1e-4f) return crit[a] > crit[b];
                return connDelay[a] > connDelay[b];
            });
            int maxCands = std::max(120, std::min(600, P.C / 300));
            if ((int)cands.size() > maxCands) cands.resize(maxCands);

            int passMoves = 0;
            int passPushMoves = 0;
            struct PassUndo { int c; std::vector<int32_t> path; float dly; };
            std::vector<PassUndo> passUndo;
            std::unordered_set<int> passSaved;
            auto save_before_pass = [&](int cid) {
                if (passSaved.insert(cid).second) {
                    passUndo.push_back({cid, finalPaths[cid], connDelay[cid]});
                }
            };
            for (int c : cands) {
                if ((now_s() - tcp0) >= par.critPolMaxS) break;
                int netId = P.connNet[c], src = P.connSrc[c], sink = P.connSink[c];
                float cr = crit[c], oldDly = connDelay[c];
                save_before_pass(c);
                std::vector<int32_t> oldPath = finalPaths[c];
                add_occ(c, -1);

                // Step A: Pure-delay A* with push-aside permission on low-criticality nets
                int altS = P.connAltStart[c], altC = P.connAltCount[c];
                int bbPad = 8;
                int xMin = P.bbXMin[c] - bbPad, xMax = P.bbXMax[c] + bbPad;
                int yMin = P.bbYMin[c] - bbPad, yMax = P.bbYMax[c] + bbPad;
                if (P.maxColX > 0) { if (xMin < 0) xMin = 0; if (xMax > P.maxColX) xMax = P.maxColX; }
                uint8_t sinkType = P.nodeType[sink];
                int sinkTile = P.tileAddr[sink];
                int16_t sinkTileX = P.nodeTileX[sink], sinkTileY = P.nodeTileY[sink];
                int16_t sinkBegX = P.begX[sink], sinkBegY = P.begY[sink];
                int8_t connSLR = P.connSLRFlags[c], sinkSLR = P.nodeSLR[sink];
                float pushCritLimit = std::min(0.84f, cr - 0.05f);
                auto isTgt = [&](int v) {
                    if (v == sink) return true;
                    for (int i = 0; i < altC; i++) if (P.connAltSinks[altS + i] == v) return true;
                    return false;
                };

                cpSc.ht.reset();
                cpSc.hF.clear(); cpSc.hNode.clear();
                cpSc.ht.relax_and_insert(src, P.delay[src], -1);
                cp_heap_push(P.delay[src], src);
                int found = -1, pops = 0;
                while (!cpSc.hF.empty() && pops < 40000) {
                    int u = cp_heap_pop();
                    float uG = 0.0f; int32_t uPrev = -1;
                    if (!cpSc.ht.try_close(u, uG, uPrev)) continue;
                    pops++;
                    if (isTgt(u)) { found = u; break; }
                    if (uG >= oldDly - 12.0f) continue;
                    bool lp = (P.nodeFlags[u] & 1) != 0;
                    uint8_t uType = P.nodeType[u];
                    int32_t gpTile = (uPrev >= 0) ? P.tileAddr[uPrev] : -1;
                    for (int e = P.rowPtr[u]; e < P.rowPtr[u + 1]; e++) {
                        int ch = P.colIdx[e];
                        bool tgt = isTgt(ch);
                        if (!tgt) {
                            if (!is_accessible_host(P, ch, uType, gpTile, netId, connSLR, sinkSLR,
                                                    sinkType, sinkTile, sinkTileX, sinkTileY,
                                                    sinkBegX, sinkBegY, xMin, xMax, yMin, yMax)) continue;
                        }
                        float pushPen = 0.0f;
                        if (dOcc[ch] > 1) continue; // never touch pre-existing overlap nodes
                        if (dOcc[ch] == 1) {
                            int own = nodeOwnerNet[ch];
                            if (own != netId) {
                                if (own < 0 || netMaxCrit[own] >= pushCritLimit) continue;
                                if ((netOff[own + 1] - netOff[own]) > 16) continue;
                                pushPen = 15.0f + 100.0f * netMaxCrit[own];
                            }
                        }
                        float extra = (lp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
                        float ng = uG + P.delay[ch] + extra + pushPen + 0.02f * P.length[ch];
                        if (!cpSc.ht.relax_and_insert(ch, ng, u)) continue;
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
                        float nf = ng + 10.0f * dx + 6.0f * dy;
                        cp_heap_push(nf, ch);
                    }
                }
                if (found < 0) { add_occ(c, +1); continue; }
                std::vector<int32_t> newPath;
                for (int cur = found; cur >= 0; cur = cpSc.ht.get_prev(cur)) newPath.push_back(cur);
                if (newPath.empty() || newPath.back() != src) { add_occ(c, +1); continue; }
                float newDly = calc_path_delay(newPath);
                if (newDly >= oldDly - 15.0f) { add_occ(c, +1); continue; }

                // Step B: Collect any displaced non-critical victim connections on newPath
                std::vector<int> victims;
                int nuS = 0, nuE = 0;
                path_range(c, newPath, nuS, nuE);
                bool victimAbort = false;
                for (int p = nuS; p < nuE; p++) {
                    int v = newPath[p];
                    if (dOcc[v] > 0 && nodeOwnerNet[v] != netId) {
                        int own = nodeOwnerNet[v];
                        if (own < 0) { victimAbort = true; break; }
                        for (int ni = netOff[own]; ni < netOff[own + 1]; ni++) {
                            int oc = netConns[ni];
                            int ouS = 0, ouE = 0;
                            path_range(oc, finalPaths[oc], ouS, ouE);
                            bool usesV = false;
                            for (int q = ouS; q < ouE; q++) if (finalPaths[oc][q] == v) { usesV = true; break; }
                            if (usesV && std::find(victims.begin(), victims.end(), oc) == victims.end()) {
                                victims.push_back(oc);
                                if (victims.size() > 6) { victimAbort = true; break; }
                            }
                        }
                        if (victimAbort) break;
                    }
                }
                if (victimAbort) { add_occ(c, +1); continue; }

                if (victims.empty()) {
                    finalPaths[c] = std::move(newPath);
                    connDelay[c] = newDly;
                    add_occ(c, +1);
                    passMoves++; totalMoves++;
                    continue;
                }

                // Atomic push-aside transaction: backup victims, install c, reroute every victim conflict-free!
                std::vector<std::vector<int32_t>> oldVPaths(victims.size());
                std::vector<float> oldVDlys(victims.size());
                for (size_t vi = 0; vi < victims.size(); vi++) {
                    int vc = victims[vi];
                    save_before_pass(vc);
                    oldVPaths[vi] = finalPaths[vc];
                    oldVDlys[vi] = connDelay[vc];
                    add_occ(vc, -1);
                }
                finalPaths[c] = newPath;
                add_occ(c, +1);

                bool txOk = true;
                size_t installedVictims = 0;
                for (size_t vi = 0; vi < victims.size(); vi++) {
                    int vc = victims[vi];
                    int vNet = P.connNet[vc], vSrc = P.connSrc[vc], vSink = P.connSink[vc];
                    int vAltS = P.connAltStart[vc], vAltC = P.connAltCount[vc];
                    int vPad = 14;
                    int vxMin = P.bbXMin[vc] - vPad, vxMax = P.bbXMax[vc] + vPad;
                    int vyMin = P.bbYMin[vc] - vPad, vyMax = P.bbYMax[vc] + vPad;
                    if (P.maxColX > 0) { if (vxMin < 0) vxMin = 0; if (vxMax > P.maxColX) vxMax = P.maxColX; }
                    uint8_t vSinkType = P.nodeType[vSink];
                    int vSinkTile = P.tileAddr[vSink];
                    int16_t vSinkTileX = P.nodeTileX[vSink], vSinkTileY = P.nodeTileY[vSink];
                    int16_t vSinkBegX = P.begX[vSink], vSinkBegY = P.begY[vSink];
                    int8_t vConnSLR = P.connSLRFlags[vc], vSinkSLR = P.nodeSLR[vSink];
                    auto vIsTgt = [&](int v) {
                        if (v == vSink) return true;
                        for (int i = 0; i < vAltC; i++) if (P.connAltSinks[vAltS + i] == v) return true;
                        return false;
                    };
                    cpSc.ht.reset();
                    cpSc.hF.clear(); cpSc.hNode.clear();
                    cpSc.ht.relax_and_insert(vSrc, 0.0f, -1);
                    cp_heap_push(0.0f, vSrc);
                    int vFound = -1, vPops = 0;
                    while (!cpSc.hF.empty() && vPops < 40000) {
                        int vu = cp_heap_pop();
                        float vuG = 0.0f; int32_t vuPrev = -1;
                        if (!cpSc.ht.try_close(vu, vuG, vuPrev)) continue;
                        vPops++;
                        if (vIsTgt(vu)) { vFound = vu; break; }
                        bool vlp = (P.nodeFlags[vu] & 1) != 0;
                        uint8_t vuType = P.nodeType[vu];
                        int32_t vgpTile = (vuPrev >= 0) ? P.tileAddr[vuPrev] : -1;
                        for (int e = P.rowPtr[vu]; e < P.rowPtr[vu + 1]; e++) {
                            int ch = P.colIdx[e];
                            bool tgt = vIsTgt(ch);
                            if (!tgt) {
                                if (!is_accessible_host(P, ch, vuType, vgpTile, vNet, vConnSLR, vSinkSLR,
                                                        vSinkType, vSinkTile, vSinkTileX, vSinkTileY,
                                                        vSinkBegX, vSinkBegY, vxMin, vxMax, vyMin, vyMax)) continue;
                            }
                            if (dOcc[ch] > 0 && nodeOwnerNet[ch] != vNet) continue; // STRICTLY CONFLICT-FREE!
                            float extra = (vlp && ((P.nodeFlags[ch] & 1) != 0)) ? 45.0f : 0.0f;
                            float ng = vuG + P.baseCost[ch] * 4.0f + 0.25f * (P.delay[ch] + extra) + 0.5f * P.length[ch];
                            if (!cpSc.ht.relax_and_insert(ch, ng, vu)) continue;
                            int16_t hY = P.endY[ch];
                            int8_t  hSLR = P.nodeSLR[ch];
                            if (P.nodeType[ch] == 9 && vConnSLR != 0) {
                                hY = (int16_t)(P.endY[vu] + (vConnSLR > 0 ? P.sllLength : -P.sllLength));
                                hSLR = (int8_t)(P.nodeSLR[vu] + vConnSLR);
                            }
                            int dx = std::abs((int)P.endX[ch] - (int)vSinkBegX), dy = std::abs((int)hY - (int)vSinkBegY);
                            if (vConnSLR != 0) {
                                adjust_slr_delta(dx, dy, P.endX[ch], vSinkBegX, hSLR, vSinkSLR,
                                                 (int16_t)vxMin, (int16_t)vxMax, P.maxColX, P.sllLength,
                                                 P.nextLagunaCol.data(), P.prevLagunaCol.data());
                            }
                            float nf = ng + 4.0f * (dx + dy);
                            cp_heap_push(nf, ch);
                        }
                    }
                    if (vFound < 0) { txOk = false; break; }
                    std::vector<int32_t> vPath;
                    for (int cur = vFound; cur >= 0; cur = cpSc.ht.get_prev(cur)) vPath.push_back(cur);
                    if (vPath.empty() || vPath.back() != vSrc) { txOk = false; break; }
                    float vNewDly = calc_path_delay(vPath);
                    float maxAdd = std::max(250.0f, 0.30f * passCpd0 * std::max(0.05f, 1.0f - crit[vc]));
                    if (vNewDly > oldVDlys[vi] + maxAdd) { txOk = false; break; }
                    finalPaths[vc] = std::move(vPath);
                    connDelay[vc] = vNewDly;
                    add_occ(vc, +1);
                    installedVictims++;
                }

                if (txOk) {
                    connDelay[c] = newDly;
                    passMoves++; totalMoves++; passPushMoves++; totalPushMoves++;
                } else {
                    // Exact atomic rollback!
                    for (size_t vi = 0; vi < installedVictims; vi++) add_occ(victims[vi], -1);
                    add_occ(c, -1);
                    finalPaths[c] = std::move(oldPath);
                    connDelay[c] = oldDly;
                    add_occ(c, +1);
                    for (size_t vi = 0; vi < victims.size(); vi++) {
                        int vc = victims[vi];
                        finalPaths[vc] = std::move(oldVPaths[vi]);
                        connDelay[vc] = oldVDlys[vi];
                        add_occ(vc, +1);
                    }
                }
            }
            curCpd = run_sta(P, connDelay, par, crit);
            if (curCpd > passCpd0 + 1.0f && !passUndo.empty()) {
                // Roll back entire pass if global CPD regressed (strict non-worsening guarantee)
                for (auto& u : passUndo) add_occ(u.c, -1);
                for (auto& u : passUndo) {
                    finalPaths[u.c] = std::move(u.path);
                    connDelay[u.c] = u.dly;
                    add_occ(u.c, +1);
                }
                totalMoves -= passMoves;
                totalPushMoves -= passPushMoves;
                curCpd = run_sta(P, connDelay, par, crit);
                break;
            }
            if (passMoves == 0 || (passCpd0 - curCpd < 8.0f && pr >= 2)) break;
        }
        int overChk = 0;
        for (int v = 0; v < P.N; v++) if (dOcc[v] > 1) overChk += dOcc[v] - 1;
        cpd = curCpd;
        printf("GPU_CRIT_POLISH passes=%d moves=%d push_moves=%d over_chk=%d cpd_before=%.0f cpd_after=%.0f delta_ps=%.0f time_s=%.2f total_solve_s=%.2f\n",
               passesDone, totalMoves, totalPushMoves, overChk, cpdBefore, curCpd, curCpd - cpdBefore,
               now_s() - tcp0, now_s() - tSolve0);
        fflush(stdout);
        }
    }

    // Self-Contained Layer-3 C++ Delay-Optimal Cycle-Free Routing-Tree Builder & Verifier (v0.20)
    // Eliminates multi-driver nodes & routing cycles directly in C++ (<0.1s) and verifies exact 0-overlap legality!
    int32_t verifyOver = 0, verifyMultiDrv = 0, verifyUnrouted = 0;
    {
        double tt0 = now_s();
        std::vector<int32_t> netEp(P.N, 0), netPrev(P.N, -1), locId(P.N, -1);
        int32_t ep = 0, fixedNets = 0;
        std::vector<int32_t> locNodes;
        std::vector<std::vector<int32_t>> adj;
        std::vector<uint8_t> isSrc;
        std::vector<float> dist;
        std::vector<int32_t> prevLoc;

        for (int m = 0; m < P.M; m++) {
            int nStart = netOff[m], nEnd = netOff[m + 1];
            if (nEnd - nStart <= 1) continue;
            ep++;
            bool needsFix = false;
            for (int ni = nStart; ni < nEnd && !needsFix; ni++) {
                const auto& path = finalPaths[netConns[ni]];
                int len = (int)path.size();
                for (int i = len - 1; i > 0; i--) {
                    int32_t u = path[i], v = path[i - 1];
                    if (netEp[v] == ep) {
                        if (netPrev[v] != u) { needsFix = true; break; }
                    } else {
                        netEp[v] = ep;
                        netPrev[v] = u;
                    }
                }
            }
            if (!needsFix) continue;

            // Build net-induced subgraph and run strictly-positive delay-optimal Dijkstra from all net sources
            locNodes.clear();
            auto get_loc = [&](int32_t gn) -> int32_t {
                if (locId[gn] >= 0) return locId[gn];
                int32_t id = (int32_t)locNodes.size();
                locId[gn] = id;
                locNodes.push_back(gn);
                return id;
            };
            for (int ni = nStart; ni < nEnd; ni++) {
                const auto& path = finalPaths[netConns[ni]];
                for (int32_t gn : path) get_loc(gn);
            }
            int K = (int)locNodes.size();
            adj.assign(K, {});
            isSrc.assign(K, 0);
            for (int ni = nStart; ni < nEnd; ni++) {
                const auto& path = finalPaths[netConns[ni]];
                int len = (int)path.size();
                if (len <= 0) continue;
                isSrc[locId[path.back()]] = 1;
                for (int i = len - 1; i > 0; i--) {
                    int lu = locId[path[i]], lv = locId[path[i - 1]];
                    if (lu == lv) continue;
                    auto& nb = adj[lu];
                    if (std::find(nb.begin(), nb.end(), lv) == nb.end()) nb.push_back(lv);
                }
            }
            dist.assign(K, 1e30f);
            prevLoc.assign(K, -1);
            using QItem = std::pair<float, int32_t>;
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
            for (int lu = 0; lu < K; lu++) {
                if (isSrc[lu]) {
                    dist[lu] = std::max(1.0f, P.delay[locNodes[lu]]);
                    pq.push({dist[lu], lu});
                }
            }
            while (!pq.empty()) {
                auto [du, lu] = pq.top(); pq.pop();
                if (du > dist[lu]) continue;
                bool lp = (P.nodeFlags[locNodes[lu]] & 1) != 0;
                for (int lv : adj[lu]) {
                    int32_t gnv = locNodes[lv];
                    float extra = (lp && ((P.nodeFlags[gnv] & 1) != 0)) ? 45.0f : 0.0f;
                    float nd = du + std::max(1.0f, P.delay[gnv]) + extra;
                    if (nd < dist[lv]) {
                        dist[lv] = nd;
                        prevLoc[lv] = lu;
                        pq.push({nd, lv});
                    }
                }
            }
            for (int ni = nStart; ni < nEnd; ni++) {
                int c = netConns[ni];
                const auto& oldP = finalPaths[c];
                if (oldP.empty()) continue;
                int cur = locId[oldP[0]];
                std::vector<int32_t> np;
                np.reserve(oldP.size());
                int guard = K + 2;
                while (cur >= 0 && guard-- > 0) {
                    np.push_back(locNodes[cur]);
                    cur = prevLoc[cur];
                }
                if (!np.empty() && isSrc[locId[np.back()]]) {
                    finalPaths[c] = std::move(np);
                }
            }
            for (int32_t gn : locNodes) locId[gn] = -1;
            fixedNets++;
        }

        // Exact O(L) legality verification: cross-net overlaps + intra-net unique-driver tree + reachability
        std::vector<int32_t> vOcc(P.N, 0);
        std::fill(netEp.begin(), netEp.end(), 0);
        ep = 0;
        for (int m = 0; m < P.M; m++) {
            ep++;
            // Pass 1: unique-driver tree check
            for (int ni = netOff[m]; ni < netOff[m + 1]; ni++) {
                int c = netConns[ni];
                const auto& path = finalPaths[c];
                int len = (int)path.size();
                if (len <= 0 || path.back() != P.connSrc[c]) { verifyUnrouted++; continue; }
                for (int i = len - 1; i > 0; i--) {
                    int32_t u = path[i], v = path[i - 1];
                    if (netEp[v] == ep) {
                        if (netPrev[v] != u) verifyMultiDrv++;
                    } else {
                        netEp[v] = ep;
                        netPrev[v] = u;
                    }
                }
            }
            // Pass 2: cross-net occupancy check
            ep++;
            for (int ni = netOff[m]; ni < netOff[m + 1]; ni++) {
                int c = netConns[ni];
                const auto& path = finalPaths[c];
                int len = (int)path.size();
                if (len <= 0) continue;
                int sink = P.connSink[c];
                bool hasAlt = P.connAltCount[c] > 0;
                int uS = (len >= 2 && path[0] == sink && !hasAlt) ? 1 : 0;
                int uE = (len >= 2 && path[0] == sink && !hasAlt) ? (len - 1) : len;
                for (int p = uS; p < uE; p++) {
                    int v = path[p];
                    if (netEp[v] != ep) {
                        netEp[v] = ep;
                        vOcc[v]++;
                    }
                }
            }
        }
        for (int v = 0; v < P.N; v++) if (vOcc[v] > 1) verifyOver += vOcc[v] - 1;
        printf("GPU_TREE_VERIFY over=%d multi_drv=%d unrouted=%d fixed_nets=%d tree_s=%.3f total_solve_s=%.2f\n",
               verifyOver, verifyMultiDrv, verifyUnrouted, fixedNets, now_s() - tt0, now_s() - tSolve0);
        fflush(stdout);
    }

    // Export final routes to routes.bin (RTE2: carries verified C++ 0-overlap / cycle-free metadata for direct DCP writer)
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
    int32_t rmagic = 0x52544532, L = (int32_t)routeNodes.size();
    fwrite(&rmagic, 4, 1, fout);
    fwrite(&P.C, 4, 1, fout);
    fwrite(&L, 4, 1, fout);
    fwrite(&verifyOver, 4, 1, fout);
    fwrite(&verifyMultiDrv, 4, 1, fout);
    fwrite(routeOff.data(), 4, P.C + 1, fout);
    fwrite(routeNodes.data(), 4, L, fout);
    fclose(fout);
    printf("WROTE %s (RTE2 C=%d L=%d over=%d mdrv=%d) total_s=%.2f\n",
           routesPath, P.C, L, verifyOver, verifyMultiDrv, now_s() - tLoad0);
    return 0;
}
