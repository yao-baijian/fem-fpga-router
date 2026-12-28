/*
 * FEMBridge: Fast Binary Exporter & Importer between RapidWright (UltraScale+ RRG + TimingGraph)
 * and the CUDA GPU-FEMRoute Solver (gpu_femroute.cu).
 *
 * Export mode:
 *   FEMBridge export <start.dcp> <out_dir> [RWRoute args...]
 *   Writes <out_dir>/graph.bin (CSR RRG + Connections + TimingGraph DAG)
 *   and    <out_dir>/node_map.bin (tileUniqueAddr, wireIndex per dense nodeId)
 *
 * Import mode:
 *   FEMBridge import <start.dcp> <out_dir>/node_map.bin <routes.bin> <routed.dcp> [RWRoute args...]
 *   Loads GPU-computed routes into RapidWright, checks legality/overflow (0 repair if over==0,
 *   or warm-repair if residual > 0), runs postRouteProcess (RouteFixer), and writes <routed.dcp>.
 */
package com.xilinx.rapidwright.rwroute;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import com.xilinx.rapidwright.design.Design;
import com.xilinx.rapidwright.device.Device;
import com.xilinx.rapidwright.device.IntentCode;
import com.xilinx.rapidwright.device.Node;
import com.xilinx.rapidwright.device.Series;
import com.xilinx.rapidwright.device.Tile;
import com.xilinx.rapidwright.device.TileTypeEnum;
import com.xilinx.rapidwright.timing.TimingEdge;
import com.xilinx.rapidwright.timing.TimingGraph;
import com.xilinx.rapidwright.timing.TimingVertex;
import com.xilinx.rapidwright.timing.delayestimator.DelayEstimatorBase;
import com.xilinx.rapidwright.timing.delayestimator.InterconnectInfo;
import com.xilinx.rapidwright.util.Utils;
import com.xilinx.rapidwright.util.RuntimeTracker;

public class FEMBridge extends RWRoute {

    static String mode;
    static String exportDir;
    static String nodeMapPath;
    static String routesPath;
    static double repairPres = 16.0;

    public FEMBridge(Design design, RWRouteConfig config) {
        super(design, config);
    }

    @Override
    protected RouteNodeGraph createRouteNodeGraph() {
        if (config.isTimingDriven()) {
            DelayEstimatorBase estimator = new DelayEstimatorBase<>(design.getDevice(), new InterconnectInfo(), config.isUseUTurnNodes(), 0);
            return new FEMRoute.FemRouteNodeGraphTD(design, config, estimator);
        }
        return new FEMRoute.FemRouteNodeGraphNT(design, config);
    }

    static byte encodeType(RouteNodeType t) {
        switch (t) {
            case NON_LOCAL: return 0;
            case LOCAL_BOTH: return 1;
            case LOCAL_EAST: return 2;
            case LOCAL_WEST: return 3;
            case LOCAL_RESERVED: return 4;
            case EXCLUSIVE_SINK_EAST: return 5;
            case EXCLUSIVE_SINK_WEST: return 6;
            case EXCLUSIVE_SINK_BOTH: return 7;
            case EXCLUSIVE_SINK_NON_LOCAL: return 8;
            case SUPER_LONG_LINE: return 9;
            case NON_LOCAL_LEADING_TO_NORTHBOUND_LAGUNA: return 10;
            case NON_LOCAL_LEADING_TO_SOUTHBOUND_LAGUNA: return 11;
            case LOCAL_EAST_LEADING_TO_NORTHBOUND_LAGUNA: return 12;
            case LOCAL_EAST_LEADING_TO_SOUTHBOUND_LAGUNA: return 13;
            case LOCAL_WEST_LEADING_TO_NORTHBOUND_LAGUNA: return 14;
            case LOCAL_WEST_LEADING_TO_SOUTHBOUND_LAGUNA: return 15;
            default: return 0;
        }
    }

    static int encodeVersalIntentTag(IntentCode ic) {
        switch (ic) {
            case NODE_INODE: return 1;
            case NODE_CLE_BNODE:
            case NODE_INTF_BNODE:
            case NODE_CLE_CNODE:
            case NODE_INTF_CNODE: return 2;
            case NODE_SLL_INPUT: return 3;
            default: return 0;
        }
    }

    static void writeIntLE(BufferedOutputStream out, int v) throws IOException {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 24) & 0xFF);
    }
    static void writeShortLE(BufferedOutputStream out, short v) throws IOException {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
    }
    static void writeFloatLE(BufferedOutputStream out, float f) throws IOException {
        writeIntLE(out, Float.floatToRawIntBits(f));
    }

    @Override
    protected void preNegotiationHook() {
        try {
            if ("export".equals(mode)) {
                doExport();
                // Stop RWRoute from actually running PathFinder after export
                System.exit(0);
            } else if ("import".equals(mode)) {
                doImport();
            }
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    void doExport() throws IOException {
        long t0 = System.nanoTime();
        List<Connection> conns = new ArrayList<>(sortedIndirectConnections);
        int C = conns.size();

        // Map NetWrapper -> netId (0..M-1)
        Map<NetWrapper, Integer> netToId = new IdentityHashMap<>();
        List<NetWrapper> nets = new ArrayList<>();
        int gMinX = Integer.MAX_VALUE, gMaxX = Integer.MIN_VALUE;
        int gMinY = Integer.MAX_VALUE, gMaxY = Integer.MIN_VALUE;
        for (Connection c : conns) {
            netToId.computeIfAbsent(c.getNetWrapper(), nw -> {
                int id = nets.size();
                nets.add(nw);
                return id;
            });
            if (c.getXMinBB() < gMinX) gMinX = c.getXMinBB();
            if (c.getXMaxBB() > gMaxX) gMaxX = c.getXMaxBB();
            if (c.getYMinBB() < gMinY) gMinY = c.getYMinBB();
            if (c.getYMaxBB() > gMaxY) gMaxY = c.getYMaxBB();
        }
        int M = nets.size();
        System.out.printf("EXPORT conns=%d nets=%d unionBB=[%d..%d, %d..%d]%n", C, M, gMinX, gMaxX, gMinY, gMaxY);

        // Materialize all reachable RouteNodes within the union of connection bounding boxes via BFS
        Map<RouteNode, Integer> nodeToId = new IdentityHashMap<>(2000000);
        ArrayList<RouteNode> nodes = new ArrayList<>(2000000);
        ArrayDeque<RouteNode> q = new ArrayDeque<>(262144);
        boolean useUTurn = config.isUseUTurnNodes();

        java.util.function.Consumer<RouteNode> addNode = rn -> {
            if (rn == null) return;
            if (!nodeToId.containsKey(rn)) {
                nodeToId.put(rn, nodes.size());
                nodes.add(rn);
                q.add(rn);
            }
        };
        for (Connection c : conns) {
            addNode.accept(c.getSourceRnode());
            addNode.accept(c.getSinkRnode());
            for (RouteNode alt : c.getAltSinkRnodes()) addNode.accept(alt);
        }

        // Track exclusive sink ownership (netId of sole owner, or -1)
        Map<RouteNode, Integer> exclOwner = new IdentityHashMap<>();
        for (Connection c : conns) {
            int nid = netToId.get(c.getNetWrapper());
            RouteNode snk = c.getSinkRnode();
            if (snk.getType().isAnyExclusiveSink()) exclOwner.put(snk, nid);
        }

        boolean isVersalExport = routingGraph.isVersal;
        while (!q.isEmpty()) {
            RouteNode u = q.poll();
            if (u.getType().isAnyExclusiveSink() && u.getIntentCode() != IntentCode.NODE_PINBOUNCE) continue;
            if (isVersalExport && u.getIntentCode() == IntentCode.NODE_SLL_INPUT) continue;
            for (RouteNode v : u.getChildren(routingGraph)) {
                if (!useUTurn && v.getType() == RouteNodeType.NON_LOCAL && v.getDelay() > 10000) continue;
                int vx = v.getEndTileXCoordinate();
                int vy = v.getEndTileYCoordinate();
                boolean inBB = (vx >= gMinX && vx <= gMaxX && vy >= gMinY && vy <= gMaxY);
                if (!inBB && !exclOwner.containsKey(v)) continue;
                if (!nodeToId.containsKey(v)) {
                    nodeToId.put(v, nodes.size());
                    nodes.add(v);
                    q.add(v);
                }
            }
        }
        int N = nodes.size();
        System.out.printf("EXPORT BFS materialized N=%d RouteNodes in %.2fs%n", N, (System.nanoTime() - t0) * 1e-9);

        // Build CSR arrays (filtering edges to nodes in [0..N-1] and non-UTurn)
        int[] rowPtr = new int[N + 1];
        long totalE = 0;
        for (int i = 0; i < N; i++) {
            RouteNode u = nodes.get(i);
            rowPtr[i] = (int) totalE;
            if (u.getType().isAnyExclusiveSink() && u.getIntentCode() != IntentCode.NODE_PINBOUNCE) continue;
            if (isVersalExport && u.getIntentCode() == IntentCode.NODE_SLL_INPUT) continue;
            for (RouteNode v : u.getChildren(routingGraph)) {
                if (!useUTurn && v.getType() == RouteNodeType.NON_LOCAL && v.getDelay() > 10000) continue;
                if (nodeToId.containsKey(v)) totalE++;
            }
        }
        rowPtr[N] = (int) totalE;
        int E = (int) totalE;
        int[] colIdx = new int[E];
        int ptr = 0;
        for (int i = 0; i < N; i++) {
            RouteNode u = nodes.get(i);
            if (u.getType().isAnyExclusiveSink() && u.getIntentCode() != IntentCode.NODE_PINBOUNCE) continue;
            if (isVersalExport && u.getIntentCode() == IntentCode.NODE_SLL_INPUT) continue;
            for (RouteNode v : u.getChildren(routingGraph)) {
                if (!useUTurn && v.getType() == RouteNodeType.NON_LOCAL && v.getDelay() > 10000) continue;
                Integer vid = nodeToId.get(v);
                if (vid != null) colIdx[ptr++] = vid;
            }
        }
        System.out.printf("EXPORT CSR built E=%d (avgDeg=%.1f) in %.2fs%n", E, E / (double) Math.max(1, N), (System.nanoTime() - t0) * 1e-9);

        // Build altSinks flat array
        ArrayList<Integer> altSinksFlat = new ArrayList<>();
        int[] connAltStart = new int[C];
        int[] connAltCount = new int[C];
        for (int i = 0; i < C; i++) {
            connAltStart[i] = altSinksFlat.size();
            List<RouteNode> alts = conns.get(i).getAltSinkRnodes();
            for (RouteNode a : alts) {
                Integer id = nodeToId.get(a);
                if (id != null) altSinksFlat.add(id);
            }
            connAltCount[i] = altSinksFlat.size() - connAltStart[i];
        }
        int A = altSinksFlat.size();

        // Build TimingGraph DAG (topologically ordered)
        int V = 0, TE = 0, superSrcId = -1, superSnkId = -1;
        float timingReqPs = 10000.0f;
        int[] teSrc = new int[0], teDst = new int[0], teConn = new int[0];
        float[] teFixedDelay = new float[0];
        int[] connTEStart = new int[C], connTECount = new int[C];
        ArrayList<Integer> connTEFlat = new ArrayList<>();
        if (config.isTimingDriven() && timingManager != null) {
            TimingGraph tg = timingManager.getTimingGraph();
            timingReqPs = timingManager.getTimingRequirementPs();
            List<TimingVertex> order = tg.getOrderedTimingVertices();
            V = order.size();
            Map<TimingVertex, Integer> vToId = new IdentityHashMap<>(V * 2);
            for (int i = 0; i < V; i++) vToId.put(order.get(i), i);
            superSrcId = vToId.getOrDefault(tg.superSource, 0);
            superSnkId = vToId.getOrDefault(tg.superSink, V - 1);

            // Map TimingEdge -> connIdx
            Map<TimingEdge, Integer> teToConn = new IdentityHashMap<>();
            for (int i = 0; i < C; i++) {
                List<TimingEdge> tes = conns.get(i).getTimingEdges();
                if (tes != null) {
                    for (TimingEdge e : tes) teToConn.put(e, i);
                }
            }

            List<TimingEdge> allTE = new ArrayList<>(tg.edgeSet());
            TE = allTE.size();
            teSrc = new int[TE];
            teDst = new int[TE];
            teConn = new int[TE];
            teFixedDelay = new float[TE];
            Map<TimingEdge, Integer> teToIdx = new IdentityHashMap<>(TE * 2);
            for (int i = 0; i < TE; i++) {
                TimingEdge e = allTE.get(i);
                teToIdx.put(e, i);
                teSrc[i] = vToId.getOrDefault(e.getSrc(), 0);
                teDst[i] = vToId.getOrDefault(e.getDst(), 0);
                Integer ci = teToConn.get(e);
                if (ci != null) {
                    teConn[i] = ci;
                    // TimingEdge.setRouteDelay(d) computes delay = logicDelay + intraSiteDelay + d!
                    teFixedDelay[i] = e.getLogicDelay() + e.getIntraSiteDelay();
                } else {
                    teConn[i] = -1;
                    teFixedDelay[i] = e.getDelay();
                }
            }
            for (int i = 0; i < C; i++) {
                connTEStart[i] = connTEFlat.size();
                List<TimingEdge> tes = conns.get(i).getTimingEdges();
                if (tes != null) {
                    for (TimingEdge e : tes) {
                        Integer idx = teToIdx.get(e);
                        if (idx != null) connTEFlat.add(idx);
                    }
                }
                connTECount[i] = connTEFlat.size() - connTEStart[i];
            }
        }
        int CTE = connTEFlat.size();

        // Write graph.bin in unified multi-architecture FEM2 format (UltraScale, UltraScale+ 1/Multi-SLR, Versal)
        boolean isVersal = routingGraph.isVersal;
        boolean isMultiSLR = (design.getDevice().getNumOfSLRs() > 1) && (routingGraph.nextLagunaColumn != null);
        boolean isUltraScale = (design.getSeries() == Series.UltraScale);
        int archFlags = (isVersal ? 1 : 0) | (isMultiSLR ? 2 : 0) | (config.isTimingDriven() ? 4 : 0) | (isUltraScale ? 8 : 0);
        int maxColX = (isMultiSLR && routingGraph.nextLagunaColumn != null) ? routingGraph.nextLagunaColumn.length : 0;
        int sllLength = RouteNodeGraph.SUPER_LONG_LINE_LENGTH_IN_TILES;
        int crossSlrCount = 0;
        for (Connection c : conns) if (c.isCrossSLR()) crossSlrCount++;
        System.out.printf("EXPORT arch=%s SLRs=%d isVersal=%b isMultiSLR=%b td=%b crossSLRConns=%d%n",
                design.getPartName(), design.getDevice().getNumOfSLRs(), isVersal, isMultiSLR, config.isTimingDriven(), crossSlrCount);

        File dir = new File(exportDir);
        dir.mkdirs();
        File graphFile = new File(dir, "graph.bin");
        try (BufferedOutputStream out = new BufferedOutputStream(new FileOutputStream(graphFile), 1 << 20)) {
            writeIntLE(out, 0x46454D32); // magic "FEM2"
            writeIntLE(out, N);
            writeIntLE(out, E);
            writeIntLE(out, C);
            writeIntLE(out, M);
            writeIntLE(out, A);
            writeIntLE(out, V);
            writeIntLE(out, TE);
            writeIntLE(out, CTE);
            writeFloatLE(out, timingReqPs);
            writeIntLE(out, superSrcId);
            writeIntLE(out, superSnkId);
            // Multi-architecture header extension
            writeIntLE(out, archFlags);
            writeIntLE(out, maxColX);
            writeIntLE(out, sllLength);
            if (maxColX > 0) {
                for (int x = 0; x < maxColX; x++) writeIntLE(out, routingGraph.nextLagunaColumn[x]);
                for (int x = 0; x < maxColX; x++) writeIntLE(out, routingGraph.prevLagunaColumn[x]);
            }

            for (int i = 0; i <= N; i++) writeIntLE(out, rowPtr[i]);
            for (int i = 0; i < E; i++) writeIntLE(out, colIdx[i]);
            for (int i = 0; i < N; i++) writeFloatLE(out, nodes.get(i).getBaseCost());
            for (int i = 0; i < N; i++) writeFloatLE(out, nodes.get(i).getDelay());
            for (int i = 0; i < N; i++) writeShortLE(out, nodes.get(i).getEndTileXCoordinate());
            for (int i = 0; i < N; i++) writeShortLE(out, nodes.get(i).getEndTileYCoordinate());
            for (int i = 0; i < N; i++) writeShortLE(out, nodes.get(i).getBeginTileXCoordinate());
            for (int i = 0; i < N; i++) writeShortLE(out, nodes.get(i).getBeginTileYCoordinate());
            for (int i = 0; i < N; i++) writeShortLE(out, nodes.get(i).getLength());
            for (int i = 0; i < N; i++) writeIntLE(out, nodes.get(i).getTile().getUniqueAddress());
            for (int i = 0; i < N; i++) out.write(encodeType(nodes.get(i).getType()) & 0xFF);
            for (int i = 0; i < N; i++) {
                RouteNode rn = nodes.get(i);
                int fl = 0;
                if (config.isTimingDriven() && DelayEstimatorBase.isLong(rn)) fl |= 1;
                if (rn.getIntentCode() == IntentCode.NODE_PINBOUNCE) fl |= 2;
                TileTypeEnum tte = rn.getTile().getTileTypeEnum();
                if (Utils.isLaguna(tte)) fl |= 4;
                if (tte == TileTypeEnum.INT) fl |= 8;
                if (isVersal) fl |= (encodeVersalIntentTag(rn.getIntentCode()) << 4);
                out.write(fl & 0xFF);
            }
            for (int i = 0; i < N; i++) {
                RouteNode rn = nodes.get(i);
                Integer ow = exclOwner.get(rn);
                if (ow == null && rn.getIntentCode() == IntentCode.NODE_PINBOUNCE && rn.getUsersConnectionCounts() != null && !rn.getUsersConnectionCounts().isEmpty()) {
                    NetWrapper nw = rn.getUsersConnectionCounts().keySet().iterator().next();
                    ow = netToId.get(nw);
                }
                writeIntLE(out, ow == null ? -1 : ow);
            }

            // Net arrays
            for (int i = 0; i < M; i++) writeFloatLE(out, nets.get(i).getXCenter());
            for (int i = 0; i < M; i++) writeFloatLE(out, nets.get(i).getYCenter());
            for (int i = 0; i < M; i++) writeIntLE(out, nets.get(i).getConnections().size());
            for (int i = 0; i < M; i++) writeIntLE(out, nets.get(i).getDoubleHpwl());

            // Connection arrays
            for (int i = 0; i < C; i++) writeIntLE(out, netToId.get(conns.get(i).getNetWrapper()));
            for (int i = 0; i < C; i++) writeIntLE(out, nodeToId.get(conns.get(i).getSourceRnode()));
            for (int i = 0; i < C; i++) writeIntLE(out, nodeToId.get(conns.get(i).getSinkRnode()));
            for (int i = 0; i < C; i++) writeIntLE(out, connAltStart[i]);
            for (int i = 0; i < C; i++) writeIntLE(out, connAltCount[i]);
            for (int i = 0; i < C; i++) writeShortLE(out, conns.get(i).getXMinBB());
            for (int i = 0; i < C; i++) writeShortLE(out, conns.get(i).getXMaxBB());
            for (int i = 0; i < C; i++) writeShortLE(out, conns.get(i).getYMinBB());
            for (int i = 0; i < C; i++) writeShortLE(out, conns.get(i).getYMaxBB());
            for (int i = 0; i < A; i++) writeIntLE(out, altSinksFlat.get(i));

            // TimingGraph DAG
            for (int i = 0; i < TE; i++) writeIntLE(out, teSrc[i]);
            for (int i = 0; i < TE; i++) writeIntLE(out, teDst[i]);
            for (int i = 0; i < TE; i++) writeFloatLE(out, teFixedDelay[i]);
            for (int i = 0; i < TE; i++) writeIntLE(out, teConn[i]);
            for (int i = 0; i < C; i++) writeIntLE(out, connTEStart[i]);
            for (int i = 0; i < C; i++) writeIntLE(out, connTECount[i]);
            for (int i = 0; i < CTE; i++) writeIntLE(out, connTEFlat.get(i));

            // FEM2 multi-architecture tail: per-node SLR & tile coords + per-connection SLR crossing direction
            for (int i = 0; i < N; i++) {
                int slr = isMultiSLR ? nodes.get(i).getSLRIndex(routingGraph) : 0;
                out.write(slr & 0xFF);
            }
            for (int i = 0; i < N; i++) writeShortLE(out, (short) nodes.get(i).getTile().getTileXCoordinate());
            for (int i = 0; i < N; i++) writeShortLE(out, (short) nodes.get(i).getTile().getTileYCoordinate());
            for (int i = 0; i < C; i++) {
                Connection c = conns.get(i);
                int sf = !c.isCrossSLR() ? 0 : (c.isCrossSLRnorth() ? 1 : -1);
                out.write(sf & 0xFF);
            }
        }

        // Write node_map.bin (tileUniqueAddress, wireIndex per dense nodeId)
        File mapFile = new File(dir, "node_map.bin");
        try (BufferedOutputStream out = new BufferedOutputStream(new FileOutputStream(mapFile), 1 << 20)) {
            writeIntLE(out, 0x4D415031); // "MAP1"
            writeIntLE(out, N);
            for (int i = 0; i < N; i++) writeIntLE(out, nodes.get(i).getTile().getUniqueAddress());
            for (int i = 0; i < N; i++) writeIntLE(out, nodes.get(i).getWireIndex());
        }

        System.out.printf("EXPORT_DONE %s (%.1f MB) N=%d E=%d C=%d M=%d V=%d TE=%d time=%.2fs%n",
                graphFile.getAbsolutePath(), graphFile.length() / 1e6, N, E, C, M, V, TE,
                (System.nanoTime() - t0) * 1e-9);
    }

    static int readIntLE(DataInputStream in) throws IOException {
        int b0 = in.readUnsignedByte();
        int b1 = in.readUnsignedByte();
        int b2 = in.readUnsignedByte();
        int b3 = in.readUnsignedByte();
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    void doImport() throws IOException {
        long t0 = System.nanoTime();
        // Read node_map.bin
        int N;
        int[] tileAddr, wireIdx;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(nodeMapPath), 1 << 20))) {
            int magic = readIntLE(in);
            if (magic != 0x4D415031) throw new IOException("Bad node_map magic: " + Integer.toHexString(magic));
            N = readIntLE(in);
            tileAddr = new int[N];
            wireIdx = new int[N];
            for (int i = 0; i < N; i++) tileAddr[i] = readIntLE(in);
            for (int i = 0; i < N; i++) wireIdx[i] = readIntLE(in);
        }

        // Read routes.bin
        int C, L;
        int[] routeOff, routeNodes;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(routesPath), 1 << 20))) {
            int magic = readIntLE(in);
            if (magic != 0x52544531) throw new IOException("Bad routes magic: " + Integer.toHexString(magic));
            C = readIntLE(in);
            L = readIntLE(in);
            routeOff = new int[C + 1];
            routeNodes = new int[L];
            for (int i = 0; i <= C; i++) routeOff[i] = readIntLE(in);
            for (int i = 0; i < L; i++) routeNodes[i] = readIntLE(in);
        }

        List<Connection> conns = new ArrayList<>(sortedIndirectConnections);
        if (C != conns.size()) {
            throw new IOException("Connection count mismatch: routes=" + C + " design=" + conns.size());
        }

        Device dev = design.getDevice();
        RouteNode[] idToRnode = new RouteNode[N];
        int imported = 0;
        for (int i = 0; i < C; i++) {
            Connection c = conns.get(i);
            int s = routeOff[i], e = routeOff[i + 1];
            if (e <= s) continue;
            c.resetRoute();
            for (int p = s; p < e; p++) {
                int nid = routeNodes[p];
                RouteNode rn = idToRnode[nid];
                if (rn == null) {
                    Tile t = dev.getTile(tileAddr[nid]);
                    rn = routingGraph.getOrCreate(Node.getNode(t, wireIdx[nid]));
                    idToRnode[nid] = rn;
                }
                c.addRnode(rn);
            }
            c.setRouted(true);
            updateUsersAndPresentCongestionCost(c);
            if (config.isTimingDriven()) {
                List<RouteNode> rns = c.getRnodes();
                float d = rns.get(rns.size() - 1).getDelay();
                for (int k = rns.size() - 2; k >= 0; k--) {
                    d += rns.get(k).getDelay() + DelayEstimatorBase.getExtraDelay(rns.get(k), DelayEstimatorBase.isLong(rns.get(k + 1)));
                }
                c.setTimingEdgesDelay(d);
            }
            imported++;
        }

        int over = 0;
        overUsedRnodes.clear();
        for (RouteNode rn : routingGraph.getRnodes()) {
            int o = rn.getOccupancy() - RouteNode.capacity;
            if (o > 0) { over += o; overUsedRnodes.add(rn); }
        }
        if (config.isTimingDriven()) updateTiming();
        System.out.printf("GPU_IMPORT imported=%d/%d over=%d overNodes=%d cpd=%.0f time=%.2fs%n",
                imported, C, over, overUsedRnodes.size(),
                maxDelayAndTimingVertex == null ? 0f : maxDelayAndTimingVertex.getFirst(),
                (System.nanoTime() - t0) * 1e-9);

        if (over > 0 && repairPres > 0) {
            presentCongestionFactor = (float) repairPres;
            routingGraph.updatePresentCongestionCosts(presentCongestionFactor);
        }
    }

    public static void main(String[] args) {
        if (args.length < 4) {
            System.out.println("USAGE:\n  FEMBridge export <start.dcp> <out_dir> [RWRoute args]\n  FEMBridge import <start.dcp> <node_map.bin> <routes.bin> <routed.dcp> [RWRoute args]");
            return;
        }
        TimingGraph.fixMuxTiming = true;
        mode = args[0];
        String startDcp = args[1];
        List<String> rw = new ArrayList<>();
        String outDcp = null;
        int optStart;
        if ("export".equals(mode)) {
            exportDir = args[2];
            optStart = 3;
        } else if ("import".equals(mode)) {
            nodeMapPath = args[2];
            routesPath = args[3];
            outDcp = args[4];
            optStart = 5;
        } else {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }
        for (int i = optStart; i < args.length; i++) {
            if (args[i].startsWith("--repairPres=")) {
                repairPres = Double.parseDouble(args[i].substring(13));
            } else {
                rw.add(args[i]);
            }
        }
        long t = System.nanoTime();
        Design input = Design.readCheckpoint(startDcp);
        RWRouteConfig config = new RWRouteConfig(rw.toArray(new String[0]));
        Design routed = routeDesign(new FEMBridge(input, config));
        if ("import".equals(mode)) {
            System.out.printf("IMPORT_ROUTE_WALL_S %.2f%n", (System.nanoTime() - t) * 1e-9);
            routed.writeCheckpoint(outDcp);
            System.out.printf("WROTE %s total_s=%.2f%n", outDcp, (System.nanoTime() - t) * 1e-9);
        }
    }
}
