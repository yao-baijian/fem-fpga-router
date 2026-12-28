/*
 * FEMRoute v13: High-Concurrency Timing-Driven Free-Energy Minimization FPGA Router.
 * Features:
 *  - Exact Pairwise Collision Energy E[C(N_v,2)] + Non-Vanishing Fair-Share Credit
 *  - Criticality-Scaled Free Energy (-T * sum_c (1 - crit_c) * H(p_c)) + Ghost-Tail Truncation
 *  - Overlap-Tolerant Lock-Free Parallel A* Pricing (per-thread primitive search arrays + binary min-heap)
 *  - Mini-Batch Critical-First Parallel Schedule (eliminates serial CUFRpartitionTree middle bottleneck)
 *  - Zero-Math.exp / Zero-Math.pow / Zero-String.equals A* inner loop + Incremental overUsedRnodes
 *  - Critical-path A* heuristic tightening (critEstScale) & critical centroid-bias bypass (critNoBias)
 * Built on a modified copy of RapidWright RWRoute (Apache-2.0, Xilinx/RapidWright v2025.1.3).
 */
package com.xilinx.rapidwright.rwroute;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.IntStream;

import com.xilinx.rapidwright.design.Design;
import com.xilinx.rapidwright.device.IntentCode;
import com.xilinx.rapidwright.device.Node;
import com.xilinx.rapidwright.device.Tile;
import com.xilinx.rapidwright.timing.delayestimator.DelayEstimatorBase;
import com.xilinx.rapidwright.timing.delayestimator.InterconnectInfo;
import com.xilinx.rapidwright.util.ParallelismTools;
import com.xilinx.rapidwright.util.RuntimeTracker;
import com.xilinx.rapidwright.util.Utils;

public class FEMRoute extends RWRoute {

    // ------------------------------------------------------------------ parameters
    static final Map<String, String> P = new HashMap<>();
    static String ps(String k, String d) { return P.getOrDefault(k, d); }
    static double pd(String k, double d) { return P.containsKey(k) ? Double.parseDouble(P.get(k)) : d; }
    static int pi(String k, int d) { return P.containsKey(k) ? Integer.parseInt(P.get(k)) : d; }

    final int rounds = pi("rounds", 30);
    final int inner = pi("inner", 1);
    final double damping = pd("damping", 0.75);
    final double T0 = pd("T0", 0.4), Tend = pd("Tend", 0.01);
    final boolean tempScale = pi("tempScale", 0) == 1;
    final boolean critTemp = pi("critTemp", 1) == 1;       // T_c = T * (1 - crit)
    final double lambda0 = pd("lambda0", 0.5), lambdaGrow = pd("lambdaGrow", 1.85), lambdaMax = pd("lambdaMax", 20000);
    final int poolMax = pi("pool", 6);
    final String penalty = ps("penalty", "quad");          // quad | exact | mean
    final String shareMode = ps("shareMode", "fair");      // fair | prod | none
    final boolean isQuad = penalty.equals("quad");
    final boolean isMean = penalty.equals("mean");
    final boolean isFair = shareMode.equals("fair");
    final boolean isProd = shareMode.equals("prod");
    final boolean isNone = shareMode.equals("none");
    final boolean isQuadFair = isQuad && isFair;
    final double congShare = pd("congShare", 1.0);
    final boolean useBias = pi("bias", 1) == 1;
    final boolean mixture = pi("mixture", 1) == 1;
    final boolean cg = pi("cg", 1) == 1;
    final int initCols = pi("initCols", 1);
    final double noise = pd("noise", 0.35);
    final double eta = pd("eta", 1.0);
    final String muMode = ps("muMode", "expected");        // expected | decoded
    final double muDecay = pd("muDecay", 1.0);
    final boolean priceAll = pi("priceAll", 0) == 1;
    final double priceThreshold = pd("priceThreshold", 0.25);
    final boolean lazyPool = pi("lazyPool", 1) == 1;
    final double lazyRatio = pd("lazyRatio", 0.15);
    final int preSweeps = pi("preSweeps", 1);
    final int rebuildEvery = pi("rebuildEvery", 4);
    final boolean parallel = pi("parallel", 1) == 1;
    final String schedule = ps("schedule", "batch");       // batch | async | jacobi
    final int batchDiv = pi("batchDiv", 64);               // fine mini-batches preserve Gauss-Seidel quality while saturating all cores
    final int minBatch = pi("minBatch", 256);
    final int maxBatch = pi("maxBatch", 1024);
    final double congCap = pd("congCap", 25.0);            // cap per-connection effective (wCong * lambda) to prevent A* bounding-box explosion
    final double muMax = pd("muMax", 10.0);                // cap dual multiplier hist = 1 + mu to bound late-round A* expansions
    final boolean stopEarly = pi("stopEarly", 1) == 1;
    final boolean incDecode = pi("incDecode", 1) == 1;
    // Timing-driven parameters
    final boolean distPreEst = pi("distPreEst", 1) == 1;
    final double dlyBoost = pd("dlyBoost", 1.5);
    final double congPower = pd("congPower", 1.25);
    final double wBaseFloor = pd("wBaseFloor", 0.02);
    final double foDelayPs = pd("foPs", 0.0);
    final double critRerouteMin = pd("critRerouteMin", 0.85);
    final double critReroutePct = pd("critReroutePct", 3.0);
    final boolean critFirst = pi("critFirst", 1) == 1;     // process high-criticality connections first
    final double critEstScale = pd("critEstScale", 0.65);  // less-greedy A* heuristic on top critical connections
    final double critEstTh = pd("critEstTh", 0.85);
    final boolean critNoBias = pi("critNoBias", 1) == 1;   // disable centroid bias on critical sinks
    final long seed = pi("seed", 11);

    // ------------------------------------------------------------------ state
    static final class Cand {
        final RouteNode[] path;   // sink ... source (RWRoute order)
        final RouteNode[] used;   // nodes that consume capacity
        final float delay;        // ps
        final String key;
        Cand(RouteNode[] path, RouteNode[] used, float delay, String key) {
            this.path = path; this.used = used; this.delay = delay; this.key = key;
        }
    }
    static final class CState {
        final ArrayList<Cand> pool = new ArrayList<>(4);
        double[] p = new double[0];
        Map<RouteNode, double[]> x = new IdentityHashMap<>(8);
        int applied = -1;
        String decodedKey;
    }

    /** Thread-private lock-free A* search state with primitive arrays and primitive binary min-heap. */
    static final class FemState extends ConnectionState {
        Map<RouteNode, double[]> L, X;
        double noise;
        long noiseSeed;
        // Precomputed per-connection pricing constants (zero Math.pow / zero division in A* inner loop)
        double wBase, wCong, effCong, shareW, wl, biasCoeff;
        float netXCenter, netYCenter;
        boolean applyBias;
        RouteNode target0;
        List<RouteNode> altTargets;
        boolean hasAltTargets;
        // Primitive lock-free search arrays indexed by RouteNode.femId
        int[] visited = new int[131072];
        RouteNode[] prev = new RouteNode[131072];
        float[] gCost = new float[131072];
        int localSeq = 1;
        // Primitive binary min-heap (zero PriorityQueue boxing)
        RouteNode[] heapNode = new RouteNode[4096];
        float[] heapF = new float[4096];
        int heapSize = 0;

        void ensureCap(int id) {
            if (id < visited.length) return;
            int n = visited.length;
            while (n <= id) n <<= 1;
            visited = Arrays.copyOf(visited, n);
            prev = Arrays.copyOf(prev, n);
            gCost = Arrays.copyOf(gCost, n);
        }
        void heapClear() { heapSize = 0; }
        void heapPush(RouteNode node, float f) {
            int i = heapSize++;
            if (i >= heapNode.length) {
                int n = heapNode.length << 1;
                heapNode = Arrays.copyOf(heapNode, n);
                heapF = Arrays.copyOf(heapF, n);
            }
            while (i > 0) {
                int p = (i - 1) >>> 1;
                if (heapF[p] <= f) break;
                heapNode[i] = heapNode[p];
                heapF[i] = heapF[p];
                i = p;
            }
            heapNode[i] = node;
            heapF[i] = f;
        }
        RouteNode heapPop() {
            if (heapSize == 0) return null;
            RouteNode res = heapNode[0];
            int n = --heapSize;
            if (n > 0) {
                RouteNode lastN = heapNode[n];
                float lastF = heapF[n];
                int i = 0, half = n >>> 1;
                while (i < half) {
                    int c = (i << 1) + 1;
                    int r = c + 1;
                    if (r < n && heapF[r] < heapF[c]) c = r;
                    if (lastF <= heapF[c]) break;
                    heapNode[i] = heapNode[c];
                    heapF[i] = heapF[c];
                    i = c;
                }
                heapNode[i] = lastN;
                heapF[i] = lastF;
            }
            heapNode[n] = null;
            return res;
        }
        boolean isTargetNode(RouteNode rn) {
            if (rn == target0) return true;
            if (!hasAltTargets) return false;
            for (int i = 0, sz = altTargets.size(); i < sz; i++) {
                if (altTargets.get(i) == rn) return true;
            }
            return false;
        }
    }

    /** Thread-safe RouteNodeGraph subclass: lock-free read fast path, striped lock only on first tile/node creation. */
    static final class FemRouteNodeGraphTD extends CUFR.RouteNodeGraphCUFRTimingDriven {
        private final Object[] tileLocks = new Object[1024];
        FemRouteNodeGraphTD(Design design, RWRouteConfig config, DelayEstimatorBase estimator) {
            super(design, config, estimator);
            for (int i = 0; i < tileLocks.length; i++) tileLocks[i] = new Object();
        }
        @Override
        public RouteNode getOrCreate(Node node, RouteNodeType type) {
            Tile tile = node.getTile();
            int wireIndex = node.getWireIndex();
            int tileAddress = tile.getUniqueAddress();
            RouteNode[] rnodes = nodesMap[tileAddress];
            if (rnodes != null) {
                RouteNode rn = rnodes[wireIndex];
                if (rn != null) return rn;
            }
            synchronized (tileLocks[tileAddress & 1023]) {
                return super.getOrCreate(node, type);
            }
        }
    }
    static final class FemRouteNodeGraphNT extends CUFR.RouteNodeGraphCUFR {
        private final Object[] tileLocks = new Object[1024];
        FemRouteNodeGraphNT(Design design, RWRouteConfig config) {
            super(design, config);
            for (int i = 0; i < tileLocks.length; i++) tileLocks[i] = new Object();
        }
        @Override
        public RouteNode getOrCreate(Node node, RouteNodeType type) {
            Tile tile = node.getTile();
            int wireIndex = node.getWireIndex();
            int tileAddress = tile.getUniqueAddress();
            RouteNode[] rnodes = nodesMap[tileAddress];
            if (rnodes != null) {
                RouteNode rn = rnodes[wireIndex];
                if (rn != null) return rn;
            }
            synchronized (tileLocks[tileAddress & 1023]) {
                return super.getOrCreate(node, type);
            }
        }
    }

    final Map<Connection, CState> cs = new IdentityHashMap<>();
    final Map<NetWrapper, Map<RouteNode, double[]>> netL = new IdentityHashMap<>();
    final ThreadLocal<FemState> tlState = ThreadLocal.withInitial(FemState::new);
    final Map<Thread, FemState> rwStates = new ConcurrentHashMap<>();
    int epoch = 0;
    double lambda;
    double ctxNoise = 0;
    int roundIndex = 0;
    final AtomicLong femPricingCalls = new AtomicLong(), femNewCols = new AtomicLong();
    final AtomicLong femLazySkips = new AtomicLong();
    long tRebuildNs = 0, tAsyncNs = 0, tDecodeNs = 0, tTimingNs = 0;
    long femDoneConnectionsRouted;

    public FEMRoute(Design design, RWRouteConfig config) {
        super(design, config);
    }

    @Override
    protected ConnectionState getConnectionState() {
        return rwStates.computeIfAbsent(Thread.currentThread(), k -> new FemState());
    }

    @Override
    protected RouteNodeGraph createRouteNodeGraph() {
        if (config.isTimingDriven()) {
            DelayEstimatorBase estimator = new DelayEstimatorBase<>(design.getDevice(), new InterconnectInfo(), config.isUseUTurnNodes(), 0);
            return new FemRouteNodeGraphTD(design, config, estimator);
        }
        return new FemRouteNodeGraphNT(design, config);
    }

    // ------------------------------------------------------------------ helpers
    static RouteNode[] usedNodes(Connection c, RouteNode[] path) {
        if (path.length >= 2 && path[0] == c.getSinkRnode() && !c.hasAltSinks()) {
            return Arrays.copyOfRange(path, 1, path.length - 1);
        }
        return path;
    }

    static float pathDelay(RouteNode[] path) {
        float d = path[path.length - 1].getDelay();
        for (int i = path.length - 2; i >= 0; i--) {
            d += path[i].getDelay() + DelayEstimatorBase.getExtraDelay(path[i], DelayEstimatorBase.isLong(path[i + 1]));
        }
        return d;
    }

    float fanoutSurcharge(Connection c) {
        if (foDelayPs <= 0) return 0f;
        int fo = c.getNetWrapper().getConnections().size();
        if (fo <= 4) return 0f;
        return (float) (foDelayPs * Math.log(fo / 4.0));
    }

    void updateConnDelay(Connection c, float routeDelayPs) {
        if (!config.isTimingDriven() || c.getRnodes().isEmpty()) return;
        c.setTimingEdgesDelay(routeDelayPs + fanoutSurcharge(c));
    }

    static String key(RouteNode[] path) {
        StringBuilder b = new StringBuilder(path.length * 10);
        for (RouteNode r : path) b.append(r.femId).append(',');
        return b.toString();
    }

    double G(RouteNode v) { return v.femEpoch == epoch ? v.femG : 0.0; }
    double expectedN(RouteNode v) { return v.femEpoch == epoch ? v.femSumQ : 0.0; }

    void preEstimateWithDistance(List<Connection> conns) {
        if (!config.isTimingDriven() || !distPreEst) return;
        for (Connection c : conns) {
            RouteNode src = c.getSourceRnode();
            RouteNode snk = c.getSinkRnode();
            if (src == null || snk == null) continue;
            int dx = Math.abs(src.getEndTileXCoordinate() - snk.getBeginTileXCoordinate());
            int dy = Math.abs(src.getEndTileYCoordinate() - snk.getBeginTileYCoordinate());
            float est = 113f + src.getDelay() + dx * 32f + dy * 16f + fanoutSurcharge(c);
            c.setTimingEdgesDelay(est);
        }
        updateTiming();
        System.out.printf("FEM distance pre-estimation CPD=%.0f ps%n",
                maxDelayAndTimingVertex == null ? 0f : maxDelayAndTimingVertex.getFirst());
    }

    /** Ultra-fast marginal node price using cached li[2]=q_iv and precomputed FemState constants. */
    final double priceFast(RouteNode v, FemState fs) {
        double[] li = fs.L == null ? null : fs.L.get(v);
        if (li == null && isQuadFair) {
            // 95%+ hot path: ZERO Math.exp, ZERO Math.pow, ZERO String.equals, ZERO X.get!
            double base = v.getBaseCost();
            double hist = 1.0 + v.femMu;
            double o = v.femEpoch == epoch ? v.femSumQ : 0.0;
            if (o < 0.0) o = 0.0;
            double nodeCost = base * hist * (fs.wBase + fs.effCong * o);
            if (fs.applyBias) {
                float distToCenter = Math.abs(v.getEndTileXCoordinate() - fs.netXCenter)
                                   + Math.abs(v.getEndTileYCoordinate() - fs.netYCenter);
                double biasCost = fs.biasCoeff * base * distToCenter;
                nodeCost += Math.min(biasCost, nodeCost * 0.5);
            }
            return nodeCost + fs.wl * v.getLength();
        }
        return priceGeneral(v, fs.wBase, fs.effCong, fs.wl, fs.shareW, fs.applyBias, fs.biasCoeff,
                fs.netXCenter, fs.netYCenter, li, fs.X);
    }

    final double priceGeneral(RouteNode v, double wBase, double effCong, double wl, double shareW,
                              boolean applyBias, double biasCoeff, float netXCenter, float netYCenter,
                              double[] li, Map<RouteNode, double[]> X) {
        double Liv = li == null ? 0.0 : li[0];
        double Siv = li == null ? 0.0 : li[1];
        double qiv = li == null ? 0.0 : li[2];
        double sBase, sCong;
        if (isFair) {
            double[] xi = (li == null || X == null) ? null : X.get(v);
            double xcv = xi == null ? 0.0 : xi[0];
            double sOther = Siv - xcv;
            if (sOther < 0.0) sOther = 0.0;
            sBase = 1.0 / (1.0 + shareW * sOther);
            sCong = congShare <= 0 ? 1.0 : 1.0 / (1.0 + congShare * shareW * sOther);
        } else if (isProd) {
            double[] xi = X == null ? null : X.get(v);
            double xcv = xi == null ? 0.0 : xi[0];
            double lx = xi == null ? 0.0 : Math.log1p(-Math.min(xcv, 1.0 - 1e-12));
            sBase = Math.exp(Liv - lx);
            sCong = sBase;
        } else {
            sBase = 1.0;
            sCong = 1.0;
        }

        double o;
        if (isQuad) {
            o = (v.femEpoch == epoch ? v.femSumQ : 0.0) - qiv;
            if (o < 0.0) o = 0.0;
        } else if (isMean) {
            o = (v.femEpoch == epoch ? v.femSumQ : 0.0) - 1.0;
            if (o < 0.0) o = 0.0;
        } else {
            o = 1.0 - Math.exp((v.femEpoch == epoch ? v.femG : 0.0) - Liv);
            if (o < 0.0) o = 0.0;
        }

        double base = v.getBaseCost();
        double hist = 1.0 + v.femMu;
        double nodeCost = base * hist * (wBase * sBase + effCong * sCong * o);
        if (applyBias) {
            float distToCenter = Math.abs(v.getEndTileXCoordinate() - netXCenter)
                               + Math.abs(v.getEndTileYCoordinate() - netYCenter);
            double biasCost = biasCoeff * base * distToCenter;
            nodeCost += Math.min(biasCost, nodeCost * 0.5);
        }
        return nodeCost + wl * v.getLength() * sBase;
    }

    double expectedConflictOfCand(Connection c, Cand cand) {
        Map<RouteNode, double[]> L = netL.get(c.getNetWrapper());
        double e = 0;
        if (isQuad) {
            for (RouteNode v : cand.used) {
                double sumQ = v.femEpoch == epoch ? v.femSumQ : 0.0;
                double[] li = L == null ? null : L.get(v);
                double qiv = li == null ? 0.0 : li[2];
                double o = sumQ - qiv;
                if (o > 0.0) e += o;
            }
        } else {
            for (RouteNode v : cand.used) {
                double[] li = L == null ? null : L.get(v);
                double Liv = li == null ? 0.0 : li[0];
                double o = 1.0 - Math.exp(G(v) - Liv);
                if (o > 0.0) e += o;
            }
        }
        return e;
    }

    double femMinCrit = 0.85;
    void computeFemRerouteCrit(List<Connection> conns) {
        femMinCrit = critRerouteMin;
        if (!config.isTimingDriven()) return;
        int cap = Math.max(1, (int) (conns.size() * 0.01 * critReroutePct));
        ArrayList<Float> crits = new ArrayList<>();
        for (Connection c : conns) {
            float cr = c.getCriticality();
            if (cr > critRerouteMin) crits.add(cr);
        }
        if (crits.size() > cap) {
            crits.sort(Collections.reverseOrder());
            femMinCrit = crits.get(cap);
        }
    }

    // ------------------------------------------------------------------ main hook
    @Override
    protected void preNegotiationHook() {
        if (pi("pfOnly", 0) == 1) {
            long sh = pi("shuffle", 0);
            if (sh != 0) Collections.shuffle(sortedIndirectConnections, new Random(sh));
            System.out.println("FEM disabled (pfOnly), shuffle=" + sh);
            return;
        }
        lambda = lambda0;
        List<Connection> conns = new ArrayList<>(sortedIndirectConnections);
        for (Connection c : conns) cs.put(c, new CState());
        long t0 = RuntimeTracker.now();
        System.out.printf("FEM v13 params schedule=%s penalty=%s shareMode=%s critTemp=%b eta=%.2f rounds=%d damping=%.2f T0=%.3f Tend=%.3f lambda0=%.2f grow=%.2f pool=%d priceTh=%.2f dlyBoost=%.2f congPow=%.2f critFirst=%b critEst=%.2f critNoBias=%b%n",
                schedule, penalty, shareMode, critTemp, eta, rounds, damping, T0, Tend, lambda0, lambdaGrow, poolMax,
                priceThreshold, dlyBoost, congPower, critFirst, critEstScale, critNoBias);

        preEstimateWithDistance(conns);

        // ---- round 0: lock-free full-parallel initial column generation (zero congestion)
        rebuildMeanField(conns);
        for (int k = 0; k < Math.max(1, initCols); k++) {
            ctxNoise = k == 0 ? 0 : noise;
            roundIndex = -1 - k;
            priceListParallel(conns);
        }
        ctxNoise = 0;
        for (Connection c : conns) {
            CState s = cs.get(c);
            if (!s.pool.isEmpty()) Arrays.fill(s.p, 1.0 / s.pool.size());
        }
        if (initCols > 1) {
            rebuildMeanField(conns);
            sweep(conns, T0, 1.0);
        }
        rebuildMeanField(conns);
        int over = decodeAndApply(conns, true);
        if (config.isTimingDriven()) updateTiming();
        report(0, T0, over, conns, t0);

        int best = over, stall = 0;
        for (int r = 1; r <= rounds; r++) {
            double frac = rounds == 1 ? 1.0 : (r - 1) / (double) (rounds - 1);
            double baseT = T0 * Math.pow(Tend / T0, frac);
            double T = tempScale ? baseT * (1.0 + 0.1 * lambda) : baseT;
            computeFemRerouteCrit(conns);

            long tStep = System.nanoTime();
            if (schedule.equals("batch")) {
                batchRound(conns, T, r);
                tAsyncNs += System.nanoTime() - tStep;
                if (r % Math.max(1, rebuildEvery) == 0 && over >= 200) {
                    long tr = System.nanoTime();
                    rebuildMeanField(conns);
                    tRebuildNs += System.nanoTime() - tr;
                }
            } else if (schedule.equals("async")) {
                asyncRound(conns, T, r);
                tAsyncNs += System.nanoTime() - tStep;
                if (r % Math.max(1, rebuildEvery) == 0 && over >= 200) {
                    long tr = System.nanoTime();
                    rebuildMeanField(conns);
                    tRebuildNs += System.nanoTime() - tr;
                }
            } else {
                if (cg) {
                    roundIndex = r;
                    List<Connection> todo = new ArrayList<>();
                    for (Connection c : conns) if (priceAll || needsPricing(c, true)) todo.add(c);
                    priceListParallel(todo);
                    rebuildMeanField(conns);
                }
                for (int m = 0; m < Math.max(1, inner); m++) {
                    sweep(conns, T, damping);
                    rebuildMeanField(conns);
                }
                tAsyncNs += System.nanoTime() - tStep;
            }
            long td = System.nanoTime();
            over = decodeAndApply(conns, !incDecode);
            updateMultipliers();
            tDecodeNs += System.nanoTime() - td;
            if (config.isTimingDriven() && (over == 0 || over >= 200 || r % 3 == 0)) {
                long tt = System.nanoTime();
                updateTiming();
                tTimingNs += System.nanoTime() - tt;
            }
            report(r, T, over, conns, t0);
            if (over == 0 && stopEarly) break;
            if (over < best * 0.97) {
                best = over; stall = 0;
                lambda = Math.min(lambdaMax, lambda * lambdaGrow);
            } else {
                stall++;
                lambda = Math.min(lambdaMax, lambda * lambdaGrow * (1.0 + 0.25 * stall));
            }
        }

        for (Connection c : conns) {
            CState s = cs.get(c);
            s.decodedKey = s.applied >= 0 ? s.pool.get(s.applied).key : null;
        }
        if (pi("diag", 0) == 1) diagnose(conns);
        System.out.printf("FEM_DONE over=%d overNodes=%d time=%.2f pricing_calls=%d new_columns=%d lazy_skips=%d (async=%.2fs decode=%.2fs timing=%.2fs rebuild=%.2fs)%n",
                over, overUsedRnodes.size(), RuntimeTracker.elapsed(t0) * 1e-9,
                femPricingCalls.get(), femNewCols.get(), femLazySkips.get(),
                tAsyncNs * 1e-9, tDecodeNs * 1e-9, tTimingNs * 1e-9, tRebuildNs * 1e-9);
        femDoneConnectionsRouted = connectionsRouted.get();

        double warmPres = pd("repairPres", 0);
        if (warmPres > 0) {
            presentCongestionFactor = (float) warmPres;
            routingGraph.updatePresentCongestionCosts(presentCongestionFactor);
        }
        if (pi("repairHist", 0) == 1) {
            for (RouteNode v : routingGraph.getRnodes()) {
                if (v.femMu > 0) v.setHistoricalCongestionCost(v.getHistoricalCongestionCost() + v.femMu);
            }
        }
    }

    boolean needsPricing(Connection c, boolean allowLazySkip) {
        CState s = cs.get(c);
        if (s.applied < 0) return true;
        boolean critDue = config.isTimingDriven() && overUsedRnodes.size() > 50 && c.getCriticality() > femMinCrit;
        int bestP = s.applied;
        for (int k = 0; k < s.pool.size(); k++) if (s.p[k] > s.p[bestP]) bestP = k;
        double curConf = expectedConflictOfCand(c, s.pool.get(bestP));
        boolean confDue = (bestP == s.applied && c.isCongested()) || curConf > priceThreshold;
        if (!critDue && !confDue) return false;
        if (allowLazySkip && lazyPool && !critDue && s.pool.size() > 1) {
            double thresh = Math.max(0.05, lazyRatio * curConf);
            for (int k = 0; k < s.pool.size(); k++) {
                if (k == bestP) continue;
                if (expectedConflictOfCand(c, s.pool.get(k)) < thresh) {
                    femLazySkips.incrementAndGet();
                    return false;
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------------------ mean field bookkeeping
    void rebuildMeanField(List<Connection> conns) {
        epoch++;
        netL.clear();
        (parallel ? conns.parallelStream() : conns.stream()).forEach(c -> {
            cs.get(c).x = buildX(cs.get(c));
        });
        for (Connection c : conns) {
            CState s = cs.get(c);
            Map<RouteNode, double[]> L = netL.computeIfAbsent(c.getNetWrapper(),
                    n -> schedule.equals("async") ? new ConcurrentHashMap<>() : new IdentityHashMap<>(16));
            for (Map.Entry<RouteNode, double[]> e : s.x.entrySet()) {
                RouteNode v = e.getKey();
                double xv = e.getValue()[0];
                double lx = Math.log1p(-Math.min(xv, 1.0 - 1e-12));
                double[] a = L.get(v);
                if (a == null) L.put(v, a = new double[3]);
                a[0] += lx;
                a[1] += xv;
                if (v.femEpoch != epoch) { v.femEpoch = epoch; v.femG = 0; v.femSumQ = 0; }
                v.femG += lx;
            }
        }
        for (Map<RouteNode, double[]> L : netL.values()) {
            for (Map.Entry<RouteNode, double[]> e : L.entrySet()) {
                RouteNode v = e.getKey();
                double[] a = e.getValue();
                double q = 1.0 - Math.exp(a[0]);
                a[2] = q;
                if (v.femEpoch != epoch) { v.femEpoch = epoch; v.femG = 0; v.femSumQ = 0; }
                v.femSumQ += q;
            }
        }
    }

    double candCost(Connection c, Cand k, Map<RouteNode, double[]> L, Map<RouteNode, double[]> X) {
        double crit = c.getCriticality();
        double rawW = 1.0 - crit;
        double wBase = Math.max(wBaseFloor, rawW);
        double wCong = Math.pow(rawW, congPower);
        double effCong = congCap > 0 ? Math.min(congCap, wCong * lambda) : (wCong * lambda);
        double shareW = Math.pow(rawW, config.getShareExponent());
        double wl = wBase * oneMinusWlWeight;
        NetWrapper net = c.getNetWrapper();
        int nConns = net.getConnections().size();
        short dHpwl = net.getDoubleHpwl();
        boolean applyBias = useBias && nConns > 1 && dHpwl > 0 && !(critNoBias && crit >= critEstTh);
        double biasCoeff = applyBias ? wBase / ((double) nConns * dHpwl) : 0.0;
        float xC = net.getXCenter(), yC = net.getYCenter();
        double cost = 0;
        for (RouteNode v : k.used) {
            double[] li = L == null ? null : L.get(v);
            cost += priceGeneral(v, wBase, effCong, wl, shareW, applyBias, biasCoeff, xC, yC, li, X);
        }
        if (config.isTimingDriven()) cost += dlyBoost * crit * oneMinusTimingWeight / 100.0 * k.delay;
        return cost;
    }

    void sweep(List<Connection> conns, double T, double alpha) {
        (parallel ? conns.parallelStream() : conns.stream()).forEach(c -> sweepOne(c, T, alpha));
    }

    void sweepOne(Connection c, double T, double alpha) {
        CState s = cs.get(c);
        int n = s.pool.size();
        if (n <= 1) { if (n == 1) s.p[0] = 1.0; return; }
        Map<RouteNode, double[]> L = netL.get(c.getNetWrapper());
        double[] cost = new double[n];
        double mn = Double.MAX_VALUE;
        for (int k = 0; k < n; k++) { cost[k] = candCost(c, s.pool.get(k), L, s.x); if (cost[k] < mn) mn = cost[k]; }
        double Tc = critTemp ? Math.max(1e-4, T * (1.0 - c.getCriticality())) : T;
        if (!mixture || Tc <= 1e-4) {
            int b = 0; for (int k = 1; k < n; k++) if (cost[k] < cost[b]) b = k;
            Arrays.fill(s.p, 0.0);
            s.p[b] = 1.0;
            return;
        }
        double[] tgt = new double[n];
        double z = 0;
        for (int k = 0; k < n; k++) { tgt[k] = Math.exp(-(cost[k] - mn) / Tc); z += tgt[k]; }
        double sumP = 0;
        for (int k = 0; k < n; k++) {
            s.p[k] = (1.0 - alpha) * s.p[k] + alpha * tgt[k] / z;
            if (T < 0.15 && s.p[k] < 1e-3) s.p[k] = 0.0;
            sumP += s.p[k];
        }
        if (sumP > 0) {
            for (int k = 0; k < n; k++) s.p[k] /= sumP;
        } else {
            int b = 0; for (int k = 1; k < n; k++) if (cost[k] < cost[b]) b = k;
            Arrays.fill(s.p, 0.0); s.p[b] = 1.0;
        }
    }

    void updateMultipliers() {
        if (eta <= 0) return;
        if (muDecay == 1.0 && muMode.equals("decoded")) {
            for (RouteNode v : overUsedRnodes) {
                int viol = v.getOccupancy() - RouteNode.capacity;
                if (viol > 0) v.femMu += (float) (eta * viol);
            }
            return;
        }
        for (RouteNode v : routingGraph.getRnodes()) {
            if (muDecay < 1.0 && v.femMu > 0) v.femMu *= (float) muDecay;
            double viol;
            if (muMode.equals("decoded")) {
                viol = Math.max(0, v.getOccupancy() - RouteNode.capacity);
            } else {
                viol = v.femEpoch == epoch ? Math.max(0.0, v.femSumQ - 1.0 + Math.exp(v.femG)) : 0.0;
            }
            if (viol > 1e-4) {
                v.femMu += (float) (eta * viol);
                if (muMax > 0 && v.femMu > muMax) v.femMu = (float) muMax;
            }
        }
    }

    // ------------------------------------------------------------------ mini-batch full-parallel FEM schedule
    void runPreSweeps(List<Connection> active, double T) {
        if (preSweeps <= 0) return;
        for (int ps = 0; ps < preSweeps; ps++) {
            for (int i = 0, sz = active.size(); i < sz; i++) {
                Connection c = active.get(i);
                CState s = cs.get(c);
                if (s.pool.size() <= 1) continue;
                Map<RouteNode, double[]> oldX = s.x;
                sweepOne(c, T, damping);
                Map<RouteNode, double[]> nx = buildX(s);
                applyDelta(c, oldX, nx);
                s.x = nx;
            }
        }
    }

    List<Connection> collectActive(List<Connection> conns) {
        List<Connection> active = new ArrayList<>();
        boolean checkCrit = config.isTimingDriven() && overUsedRnodes.size() > 50;
        for (Connection c : conns) {
            CState s = cs.get(c);
            if (s.applied < 0 || c.isCongested()
                    || (checkCrit && c.getCriticality() > femMinCrit)
                    || (s.pool.size() > 1 && s.p[s.applied] < 0.995)
                    || expectedConflictOfCand(c, s.pool.get(s.applied)) > priceThreshold * 0.5) {
                active.add(c);
            }
        }
        return active;
    }

    /**
     * Overlap-tolerant mini-batch parallel FEM round:
     * 1. Collect active set & run fast pre-sweeps.
     * 2. Sort active set by descending criticality so critical connections claim express wires FIRST.
     * 3. For each mini-batch: run 100% lock-free parallel A* pricing across ALL cores, then fast serial commit!
     */
    void batchRound(List<Connection> conns, double T, int r) {
        roundIndex = r;
        List<Connection> active = collectActive(conns);
        if (active.isEmpty()) return;
        if (r >= 2) runPreSweeps(active, T);
        if (critFirst && config.isTimingDriven() && active.size() > 1) {
            active.sort((a, b) -> Float.compare(b.getCriticality(), a.getCriticality()));
        }
        int total = active.size();
        int bSize = Math.max(minBatch, Math.min(maxBatch, (total + batchDiv - 1) / Math.max(1, batchDiv)));
        ArrayList<Connection> toPrice = new ArrayList<>(bSize);
        for (int start = 0; start < total; start += bSize) {
            int end = Math.min(total, start + bSize);
            if (cg) {
                toPrice.clear();
                for (int i = start; i < end; i++) {
                    Connection c = active.get(i);
                    if (priceAll || needsPricing(c, true)) toPrice.add(c);
                }
                int m = toPrice.size();
                if (m > 0) {
                    RouteNode[][] paths = new RouteNode[m][];
                    if (parallel && m >= 16) {
                        IntStream.range(0, m).parallel().forEach(idx -> {
                            paths[idx] = priceOnly(toPrice.get(idx));
                        });
                    } else {
                        for (int idx = 0; idx < m; idx++) paths[idx] = priceOnly(toPrice.get(idx));
                    }
                    for (int idx = 0; idx < m; idx++) {
                        if (paths[idx] != null) addPathToPool(toPrice.get(idx), paths[idx]);
                    }
                }
            }
            for (int i = start; i < end; i++) {
                Connection c = active.get(i);
                CState s = cs.get(c);
                if (s.pool.size() <= 1) continue;
                Map<RouteNode, double[]> oldX = s.x;
                sweepOne(c, T, damping);
                Map<RouteNode, double[]> nx = buildX(s);
                applyDelta(c, oldX, nx);
                s.x = nx;
            }
        }
    }

    // Legacy partition-tree async schedule (preserved for clean ablation vs batch mode)
    void asyncRound(List<Connection> conns, double T, int r) {
        roundIndex = r;
        List<Connection> active = collectActive(conns);
        if (active.isEmpty()) return;
        if (r >= 2) runPreSweeps(active, T);
        if (!parallel || active.size() < 256) {
            if (critFirst && config.isTimingDriven()) active.sort((a, b) -> Float.compare(b.getCriticality(), a.getCriticality()));
            for (Connection c : active) asyncUpdate(c, T);
            return;
        }
        CUFRpartitionTree tree = new CUFRpartitionTree(active, design.getDevice().getColumns(), design.getDevice().getRows());
        asyncPartition(tree.root, T);
    }
    void asyncPartition(CUFRpartitionTree.PartitionTreeNode node, double T) {
        if (node.left == null && node.right == null) {
            List<Connection> list = node.connections;
            if (critFirst && config.isTimingDriven() && list.size() > 1) {
                list = new ArrayList<>(list);
                list.sort((a, b) -> Float.compare(b.getCriticality(), a.getCriticality()));
            }
            for (Connection c : list) asyncUpdate(c, T);
            return;
        }
        if (node.middle != null) asyncPartition(node.middle, T);
        ParallelismTools.invokeAll(() -> asyncPartition(node.left, T), () -> asyncPartition(node.right, T));
    }
    void asyncUpdate(Connection c, double T) {
        CState s = cs.get(c);
        if (cg && (priceAll || needsPricing(c, true))) {
            RouteNode[] p = priceOnly(c);
            if (p != null) addPathToPool(c, p);
        }
        if (s.pool.size() <= 1) return;
        Map<RouteNode, double[]> oldX = s.x;
        sweepOne(c, T, damping);
        Map<RouteNode, double[]> nx = buildX(s);
        applyDelta(c, oldX, nx);
        s.x = nx;
    }

    static Map<RouteNode, double[]> buildX(CState s) {
        IdentityHashMap<RouteNode, double[]> x = new IdentityHashMap<>(16);
        for (int k = 0, sz = s.pool.size(); k < sz; k++) {
            double pk = s.p[k];
            if (pk < 1e-12) continue;
            for (RouteNode v : s.pool.get(k).used) {
                double[] a = x.get(v);
                if (a == null) x.put(v, a = new double[1]);
                a[0] += pk;
            }
        }
        return x;
    }

    /** Zero-allocation applyDelta: updates L[v] = {L_iv, S_iv, q_iv} and v.femG / v.femSumQ cleanly. */
    void applyDelta(Connection c, Map<RouteNode, double[]> oldX, Map<RouteNode, double[]> newX) {
        Map<RouteNode, double[]> L = netL.computeIfAbsent(c.getNetWrapper(), n -> new ConcurrentHashMap<>());
        for (Map.Entry<RouteNode, double[]> e : oldX.entrySet()) {
            RouteNode v = e.getKey();
            double xo = e.getValue()[0];
            double[] nArr = newX.get(v);
            double xn = nArr == null ? 0.0 : nArr[0];
            updateNodeField(L, v, xo, xn);
        }
        for (Map.Entry<RouteNode, double[]> e : newX.entrySet()) {
            RouteNode v = e.getKey();
            if (oldX.containsKey(v)) continue;
            updateNodeField(L, v, 0.0, e.getValue()[0]);
        }
    }

    void updateNodeField(Map<RouteNode, double[]> L, RouteNode v, double xo, double xn) {
        double dx = xn - xo;
        if (dx == 0.0) return;
        double lo = xo == 0.0 ? 0.0 : Math.log1p(-Math.min(xo, 1.0 - 1e-12));
        double ln = xn == 0.0 ? 0.0 : Math.log1p(-Math.min(xn, 1.0 - 1e-12));
        double d = ln - lo;
        double[] a = L.get(v);
        if (a == null) L.put(v, a = new double[3]);
        double qOld = a[2];
        a[0] += d;
        a[1] += dx;
        if (a[1] < 0.0) a[1] = 0.0;
        double qNew = 1.0 - Math.exp(a[0]);
        a[2] = qNew;
        if (v.femEpoch != epoch) { v.femEpoch = epoch; v.femG = 0; v.femSumQ = 0; }
        v.femG += d;
        v.femSumQ += qNew - qOld;
    }

    // ------------------------------------------------------------------ diagnostics
    void diagnose(List<Connection> conns) {
        Map<String, int[]> byIntent = new TreeMap<>();
        Map<RouteNode, List<Connection>> users = new IdentityHashMap<>();
        for (Connection c : conns) {
            CState s = cs.get(c);
            if (s.applied < 0) continue;
            for (RouteNode v : s.pool.get(s.applied).used) if (v.isOverUsed()) users.computeIfAbsent(v, k -> new ArrayList<>()).add(c);
        }
        for (RouteNode v : users.keySet()) byIntent.computeIfAbsent(v.getIntentCode() + "/" + v.getType(), k -> new int[1])[0]++;
        System.out.println("DIAG overused-node intent histogram: " + mapToString(byIntent));
    }
    static String mapToString(Map<String, int[]> m) {
        StringBuilder b = new StringBuilder();
        for (Map.Entry<String, int[]> e : m.entrySet()) b.append(e.getKey()).append('=').append(e.getValue()[0]).append(' ');
        return b.toString();
    }

    // ------------------------------------------------------------------ decode (incremental overUsedRnodes)
    int decodeAndApply(List<Connection> conns, boolean fullScan) {
        Set<RouteNode> dirty = fullScan ? null : Collections.newSetFromMap(new IdentityHashMap<>(overUsedRnodes.size() * 2 + 1024));
        if (!fullScan) dirty.addAll(overUsedRnodes);
        for (Connection c : conns) {
            CState s = cs.get(c);
            if (s.pool.isEmpty()) continue;
            int b = 0;
            for (int k = 1, sz = s.pool.size(); k < sz; k++) if (s.p[k] > s.p[b]) b = k;
            if (b == s.applied && c.isRouted()) continue;
            if (!fullScan) {
                for (RouteNode r : c.getRnodes()) dirty.add(r);
            }
            ripUp(c);
            c.resetRoute();
            for (RouteNode r : s.pool.get(b).path) {
                c.addRnode(r);
                if (!fullScan) dirty.add(r);
            }
            c.setRouted(true);
            updateUsersAndPresentCongestionCost(c);
            updateConnDelay(c, s.pool.get(b).delay);
            s.applied = b;
        }
        int over = 0;
        overUsedRnodes.clear();
        Iterable<RouteNode> scan = fullScan ? routingGraph.getRnodes() : dirty;
        for (RouteNode rn : scan) {
            int o = rn.getOccupancy() - RouteNode.capacity;
            if (o > 0) { over += o; overUsedRnodes.add(rn); }
        }
        return over;
    }

    void report(int r, double T, int over, List<Connection> conns, long t0) {
        int congested = 0; double ent = 0; int pool = 0;
        for (Connection c : conns) {
            CState s = cs.get(c);
            if (c.isCongested()) congested++;
            pool += s.pool.size();
            for (double q : s.p) if (q > 1e-12) ent -= q * Math.log(q);
        }
        float cpd = (maxDelayAndTimingVertex == null) ? 0 : maxDelayAndTimingVertex.getFirst();
        System.out.printf("FEM round=%d T=%.4f lambda=%.2f over=%d overNodes=%d congestedConn=%d meanPool=%.2f meanEntropy=%.4f cpd=%.0f pricing=%d lazySkips=%d time=%.2f%n",
                r, T, lambda, over, overUsedRnodes.size(), congested, pool / (double) conns.size(), ent / conns.size(), cpd,
                femPricingCalls.get(), femLazySkips.get(), RuntimeTracker.elapsed(t0) * 1e-9);
    }

    // ------------------------------------------------------------------ lock-free parallel pricing
    void priceListParallel(List<Connection> list) {
        int n = list.size();
        if (n == 0) return;
        RouteNode[][] paths = new RouteNode[n][];
        if (parallel && n >= 32) {
            IntStream.range(0, n).parallel().forEach(i -> {
                paths[i] = priceOnly(list.get(i));
            });
        } else {
            for (int i = 0; i < n; i++) paths[i] = priceOnly(list.get(i));
        }
        for (int i = 0; i < n; i++) {
            if (paths[i] != null) addPathToPool(list.get(i), paths[i]);
        }
    }

    RouteNode[] priceOnly(Connection c) {
        CState s = cs.get(c);
        FemState st = tlState.get();
        st.L = netL.get(c.getNetWrapper());
        st.X = s.x;
        st.noise = ctxNoise;
        st.noiseSeed = (long) c.hashCode() * 1000003L + roundIndex * 7919L + seed;
        RouteNode[] path = fastPricePath(c, st);
        femPricingCalls.incrementAndGet();
        return path;
    }

    void addPathToPool(Connection c, RouteNode[] path) {
        CState s = cs.get(c);
        String k = key(path);
        for (int i = 0, sz = s.pool.size(); i < sz; i++) if (s.pool.get(i).key.equals(k)) return;
        Cand nc = new Cand(path, usedNodes(c, path), pathDelay(path), k);
        if (s.pool.size() >= poolMax) {
            int drop = -1;
            for (int i = 0; i < s.pool.size(); i++) {
                if (i == s.applied) continue;
                if (drop < 0 || s.p[i] < s.p[drop]) drop = i;
            }
            s.pool.remove(drop);
            double[] np = new double[s.pool.size()];
            for (int i = 0, j = 0; i < s.p.length; i++) if (i != drop) np[j++] = s.p[i];
            if (s.applied > drop) s.applied--;
            double z = 0; for (double q : np) z += q;
            if (z > 0) for (int i = 0; i < np.length; i++) np[i] /= z; else Arrays.fill(np, 1.0 / np.length);
            s.p = np;
        }
        s.pool.add(nc);
        s.p = Arrays.copyOf(s.p, s.pool.size());
        s.p[s.pool.size() - 1] = 0.0;
        if (s.pool.size() == 1) s.p[0] = 1.0;
        femNewCols.incrementAndGet();
    }

    /**
     * 100% Lock-Free Thread-Private A* Pricing:
     * Never mutates RouteNode.{visited, prev, isTarget, upstreamPathCost, lowerBoundTotalPathCost}.
     * Safe to run across all CPU cores even on 100% overlapping bounding boxes!
     */
    RouteNode[] fastPricePath(Connection connection, FemState st) {
        st.connection = connection;
        connectionsRouted.incrementAndGet();
        float crit = connection.getCriticality();
        double rawW = 1.0 - crit;
        st.wBase = Math.max(wBaseFloor, rawW);
        st.wCong = Math.pow(rawW, congPower);
        st.effCong = congCap > 0 ? Math.min(congCap, st.wCong * lambda) : (st.wCong * lambda);
        st.shareW = Math.pow(rawW, config.getShareExponent());
        st.wl = st.wBase * oneMinusWlWeight;
        float estMult = (config.isTimingDriven() && crit >= critEstTh) ? (float) critEstScale : 1.0f;
        st.estWlWeight = (float) (st.wBase * wlWeight) * estMult;
        st.dlyWeight = (float) (dlyBoost * crit * oneMinusTimingWeight / 100.0);
        st.estDlyWeight = (float) (dlyBoost * crit * timingWeight) * estMult;

        NetWrapper net = connection.getNetWrapper();
        int nConns = net.getConnections().size();
        short dHpwl = net.getDoubleHpwl();
        st.applyBias = useBias && nConns > 1 && dHpwl > 0 && !(critNoBias && crit >= critEstTh);
        st.biasCoeff = st.applyBias ? st.wBase / ((double) nConns * dHpwl) : 0.0;
        st.netXCenter = net.getXCenter();
        st.netYCenter = net.getYCenter();

        st.target0 = connection.getSinkRnode();
        st.altTargets = connection.getAltSinkRnodes();
        st.hasAltTargets = !st.altTargets.isEmpty();
        st.earlyTermination = false;

        int seq = ++st.localSeq;
        if (seq == Integer.MAX_VALUE) { Arrays.fill(st.visited, 0); seq = st.localSeq = 1; }
        st.heapClear();

        RouteNode src = connection.getSourceRnode();
        st.ensureCap(src.femId);
        st.visited[src.femId] = seq;
        st.prev[src.femId] = null;
        st.gCost[src.femId] = 0f;
        st.heapPush(src, 0f);

        RouteNode rnode;
        while ((rnode = st.heapPop()) != null) {
            if (st.isTargetNode(rnode)) break;
            expandFast(st, rnode, st.gCost[rnode.femId], seq);
        }
        st.heapClear();

        if (rnode != null && isValidSink(connection, rnode)) {
            ArrayList<RouteNode> list = new ArrayList<>(16);
            RouteNode r = rnode;
            int guard = 0;
            while (r != null && guard++ < 100000) {
                list.add(r);
                if (r == src) break;
                r = st.prev[r.femId];
            }
            if (!list.isEmpty() && list.get(list.size() - 1) == src) {
                return list.toArray(new RouteNode[0]);
            }
        }
        return null;
    }

    private void expandFast(FemState st, RouteNode rnode, float parentG, int seq) {
        final boolean td = config.isTimingDriven();
        final boolean longParent = td && DelayEstimatorBase.isLong(rnode);
        final Connection connection = st.connection;
        final NetWrapper netWrapper = connection.getNetWrapper();
        final boolean rnodeIsLaguna = Utils.isLaguna(rnode.getTile().getTileTypeEnum());
        final RouteNode sinkRnode = st.target0;
        final int sinkX = sinkRnode.getBeginTileXCoordinate();
        final int sinkY = sinkRnode.getBeginTileYCoordinate();
        final boolean useUTurn = config.isUseUTurnNodes();

        for (RouteNode child : rnode.getChildren(routingGraph)) {
            int cid = child.femId;
            st.ensureCap(cid);
            if (st.visited[cid] == seq) continue;

            boolean lookahead = false;
            if (st.isTargetNode(child)) {
                if (child.getType().isAnyExclusiveSink()) {
                    st.earlyTermination = true;
                } else {
                    st.earlyTermination = !child.willOverUse(netWrapper);
                }
                if (st.earlyTermination) st.heapClear();
            } else {
                if (!isAccessible(child, connection)) continue;
                RouteNodeType childType = child.getType();
                switch (childType) {
                    case LOCAL_EAST_LEADING_TO_NORTHBOUND_LAGUNA:
                    case LOCAL_EAST_LEADING_TO_SOUTHBOUND_LAGUNA:
                    case LOCAL_WEST_LEADING_TO_NORTHBOUND_LAGUNA:
                    case LOCAL_WEST_LEADING_TO_SOUTHBOUND_LAGUNA:
                        lookahead = !child.willOverUse(netWrapper);
                        // fall-through
                    case LOCAL_BOTH:
                    case LOCAL_EAST:
                    case LOCAL_WEST:
                    case LOCAL_RESERVED:
                        if (!routingGraph.isAccessible(child, rnode, connection)) continue;
                        break;
                    case NON_LOCAL_LEADING_TO_NORTHBOUND_LAGUNA:
                    case NON_LOCAL_LEADING_TO_SOUTHBOUND_LAGUNA:
                        if (connection.isCrossSLR()
                                && sinkRnode.getSLRIndex(routingGraph) != child.getSLRIndex(routingGraph)
                                && ((connection.isCrossSLRnorth() && childType == RouteNodeType.NON_LOCAL_LEADING_TO_NORTHBOUND_LAGUNA)
                                 || (connection.isCrossSLRsouth() && childType == RouteNodeType.NON_LOCAL_LEADING_TO_SOUTHBOUND_LAGUNA))) {
                            lookahead = !child.willOverUse(netWrapper);
                        }
                        // fall-through
                    case NON_LOCAL:
                        if (!routingGraph.isAccessible(child, rnode, connection)) continue;
                        if (!useUTurn && child.getDelay() > 10000) continue;
                        lookahead |= (rnodeIsLaguna || Utils.isLaguna(child.getTile().getTileTypeEnum()));
                        break;
                    case EXCLUSIVE_SINK_BOTH:
                    case EXCLUSIVE_SINK_EAST:
                    case EXCLUSIVE_SINK_WEST:
                    case EXCLUSIVE_SINK_NON_LOCAL:
                        if (child.countConnectionsOfUser(netWrapper) == 0
                                || child.getIntentCode() != IntentCode.NODE_PINBOUNCE) continue;
                        break;
                    case SUPER_LONG_LINE:
                        break;
                    default:
                        throw new RuntimeException("Unexpected rnode type: " + childType);
                }
            }

            double pc = priceFast(child, st);
            if (st.noise > 0) {
                long h = st.noiseSeed ^ (cid * 0x9E3779B97F4A7C15L);
                h ^= (h >>> 33); h *= 0xff51afd7ed558ccdL; h ^= (h >>> 33);
                pc *= (1.0 + st.noise * ((h >>> 11) * 0x1.0p-53));
            }
            float newG = parentG + (float) pc;
            if (td) {
                newG += st.dlyWeight * (child.getDelay() + DelayEstimatorBase.getExtraDelay(child, longParent));
            }
            int dx = Math.abs(child.getEndTileXCoordinate() - sinkX);
            int dy = Math.abs(child.getEndTileYCoordinate() - sinkY);
            float newF = newG + st.estWlWeight * (dx + dy);
            if (td) newF += st.estDlyWeight * (dx * 0.32f + dy * 0.16f);

            st.visited[cid] = seq;
            st.prev[cid] = rnode;
            st.gCost[cid] = newG;
            if (lookahead) {
                expandFast(st, child, newG, seq);
            } else {
                st.heapPush(child, newF);
            }
            if (st.earlyTermination) break;
        }
    }

    // ------------------------------------------------------------------ repair accounting
    @Override
    protected void postRouteProcess() {
        int kept = 0, total = 0;
        for (Map.Entry<Connection, CState> e : cs.entrySet()) {
            Connection c = e.getKey();
            if (e.getValue().decodedKey == null) continue;
            total++;
            List<RouteNode> rn = c.getRnodes();
            if (!rn.isEmpty() && key(rn.toArray(new RouteNode[0])).equals(e.getValue().decodedKey)) kept++;
        }
        System.out.printf("FEM_REPAIR_SUMMARY connections=%d kept_fem_route=%d repair_reroutes=%d%n", total, kept,
                connectionsRouted.get() - femDoneConnectionsRouted);
        super.postRouteProcess();
    }

    // ------------------------------------------------------------------ entry point
    public static void main(String[] args) {
        if (args.length < 2) {
            System.out.println("USAGE: <input.dcp> <output.dcp> [RWRoute args] [--fem.key=value ...]");
            return;
        }
        List<String> rw = new ArrayList<>();
        for (int i = 2; i < args.length; i++) {
            if (args[i].startsWith("--fem.")) {
                String[] kv = args[i].substring(6).split("=", 2);
                P.put(kv[0], kv.length > 1 ? kv[1] : "1");
            } else rw.add(args[i]);
        }
        if (pi("fixMuxTiming", 0) == 1) {
            com.xilinx.rapidwright.timing.TimingGraph.fixMuxTiming = true;
            System.out.println("INFO: TimingGraph.fixMuxTiming=true (MUXF7/8/9 + RAMD/RAMS/SRL + BRAM parity + DSP fix enabled)");
        }
        long t = System.nanoTime();
        Design input = Design.readCheckpoint(args[0]);
        RWRouteConfig config = new RWRouteConfig(rw.toArray(new String[0]));
        Design routed = routeDesign(new FEMRoute(input, config));
        System.out.printf("ROUTE_WALL_S %.2f%n", (System.nanoTime() - t) * 1e-9);
        routed.writeCheckpoint(args[1]);
        System.out.printf("WROTE %s total_s=%.2f%n", args[1], (System.nanoTime() - t) * 1e-9);
    }
}
