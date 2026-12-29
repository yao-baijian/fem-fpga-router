/*
 * VersalTimingBuilder: Architecture-agnostic lightweight EDIF Timing DAG & calibrated
 * wire-delay builder for FPGA families lacking bundled RapidWright timing tables
 * (e.g., 7 nm Versal ACAP Alveo V80 and 20 nm UltraScale VCU108).
 *
 * Uses ONLY the placed unrouted Design netlist + physical IntentCode/wire-length physics
 * (zero Vivado routing leakage).
 */
package com.xilinx.rapidwright.rwroute;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import com.xilinx.rapidwright.design.Cell;
import com.xilinx.rapidwright.design.Design;
import com.xilinx.rapidwright.design.Net;
import com.xilinx.rapidwright.design.SiteInst;
import com.xilinx.rapidwright.design.SitePinInst;
import com.xilinx.rapidwright.device.IntentCode;
import com.xilinx.rapidwright.edif.EDIFHierCellInst;
import com.xilinx.rapidwright.edif.EDIFHierNet;
import com.xilinx.rapidwright.edif.EDIFHierPortInst;
import com.xilinx.rapidwright.edif.EDIFNetlist;

public class VersalTimingBuilder {

    public static class Result {
        public int V, TE, superSrcId, superSnkId;
        public float timingReqPs;
        public int[] teSrc, teDst, teConn;
        public float[] teFixedDelay;
        public int[] connTEStart, connTECount;
        public ArrayList<Integer> connTEFlat;
        public float[] nodeDelay;
        public boolean[] nodeIsLong;
    }

    static boolean isSequentialCell(String t) {
        if (t == null) return false;
        return t.startsWith("FD") || t.startsWith("LD") || t.startsWith("RAMB")
            || t.startsWith("URAM") || t.startsWith("SRL") || t.startsWith("FIFO")
            || t.startsWith("RAMD") || t.startsWith("RAMS")
            || t.equals("DSP_A_B_DATA58") || t.equals("DSP_M_DATA58")
            || t.equals("DSP_OUTPUT58") || t.equals("DSP48E2");
    }

    static float getCellLogicDelayPs(String t, boolean isVersal) {
        float scale = isVersal ? 1.0f : 1.35f; // 7 nm Versal vs 20 nm UltraScale
        if (t == null) return 80.0f * scale;
        if (t.startsWith("FD") || t.startsWith("LD")) return 90.0f * scale;
        if (t.startsWith("RAMB") || t.startsWith("URAM")) return 320.0f * scale;
        if (t.startsWith("LUT1") || t.startsWith("LUT2") || t.startsWith("LUT3")
         || t.startsWith("LUT4") || t.startsWith("LUT5") || t.startsWith("LUT6")) return 115.0f * scale;
        if (t.startsWith("LUTCY")) return 62.0f * scale;
        if (t.startsWith("LOOKAHEAD") || t.startsWith("CARRY")) return 55.0f * scale;
        if (t.startsWith("MUXF")) return 50.0f * scale;
        if (t.contains("MULTIPLIER")) return 440.0f * scale;
        if (t.contains("ALUADD")) return 340.0f * scale;
        if (t.startsWith("DSP_")) return 140.0f * scale;
        return 75.0f * scale;
    }

    public static float estimateNodeDelayPs(RouteNode rn, boolean isVersal) {
        float scale = isVersal ? 1.0f : 1.35f;
        IntentCode ic = rn.getIntentCode();
        int len = Math.max(0, (int) rn.getLength());
        if (ic == null) return (35.0f + 16.0f * len) * scale;
        String nm = ic.name();
        if (nm.contains("PINFEED") || nm.contains("PINBOUNCE") || nm.contains("LOCAL")
         || nm.contains("BNODE") || nm.contains("CNODE") || nm.contains("INODE")
         || nm.contains("IMUX") || nm.contains("CTRL")) {
            return 26.0f * scale;
        }
        if (nm.contains("SINGLE")) return 42.0f * scale;
        if (nm.contains("DOUBLE")) return 56.0f * scale;
        if (nm.contains("QUAD") || nm.contains("LONG") || nm.contains("GLOBAL")) {
            return (44.0f + 14.0f * len) * scale;
        }
        return (34.0f + 16.0f * len) * scale;
    }

    public static Result build(Design design, List<Connection> conns, List<RouteNode> nodes,
                               boolean isVersal, float timingReqPs) {
        long t0 = System.nanoTime();
        int C = conns.size();
        int N = nodes.size();
        Result res = new Result();
        res.timingReqPs = timingReqPs;
        res.nodeDelay = new float[N];
        res.nodeIsLong = new boolean[N];
        for (int i = 0; i < N; i++) {
            RouteNode rn = nodes.get(i);
            res.nodeDelay[i] = estimateNodeDelayPs(rn, isVersal);
            IntentCode ic = rn.getIntentCode();
            res.nodeIsLong[i] = (rn.getLength() >= 6) || (ic != null && ic.name().contains("LONG"));
        }

        // Map physical Net + sink SiteInst -> list of Connection indices for exact matching
        Map<String, List<Integer>> netNameToConns = new HashMap<>(C);
        Map<SitePinInst, Integer> sinkPinToConn = new IdentityHashMap<>(C * 2);
        for (int ci = 0; ci < C; ci++) {
            Connection c = conns.get(ci);
            Net net = c.getNetWrapper().getNet();
            if (net != null) {
                netNameToConns.computeIfAbsent(net.getName(), k -> new ArrayList<>(4)).add(ci);
            }
            if (c.getSink() != null) sinkPinToConn.put(c.getSink(), ci);
        }

        // Map EDIFHierCellInst full name -> placed SiteInst + cell type
        Map<String, SiteInst> cellNameToSite = new HashMap<>(design.getCells().size() * 2);
        for (Cell cell : design.getCells()) {
            if (cell.getSiteInst() != null) {
                cellNameToSite.put(cell.getName(), cell.getSiteInst());
            }
        }

        EDIFNetlist netlist = design.getNetlist();
        List<EDIFHierCellInst> leaves = netlist.getAllLeafHierCellInstances();
        int numLeaves = leaves.size();
        // Raw vertex IDs: 0 = superSource, 1 = superSink, 2..numLeaves+1 = leaf cells
        int rawV = numLeaves + 2;
        Map<String, Integer> cellToRawV = new HashMap<>(rawV * 2);
        boolean[] isSeq = new boolean[rawV];
        float[] cellDly = new float[rawV];
        for (int i = 0; i < numLeaves; i++) {
            EDIFHierCellInst ehci = leaves.get(i);
            String fullName = ehci.getFullHierarchicalInstName();
            String typeName = ehci.getCellType().getName();
            int vid = i + 2;
            cellToRawV.put(fullName, vid);
            isSeq[vid] = isSequentialCell(typeName);
            cellDly[vid] = getCellLogicDelayPs(typeName, isVersal);
        }

        // Collect raw directed edges: (u, v, fixedDelay, connIdx)
        ArrayList<Integer> eU = new ArrayList<>(C * 3);
        ArrayList<Integer> eV = new ArrayList<>(C * 3);
        ArrayList<Float>   eD = new ArrayList<>(C * 3);
        ArrayList<Integer> eC = new ArrayList<>(C * 3);

        // Sequential startpoints: superSource(0) -> seqCell(vid)
        for (int vid = 2; vid < rawV; vid++) {
            if (isSeq[vid]) {
                eU.add(0); eV.add(vid); eD.add(cellDly[vid]); eC.add(-1);
            }
        }

        // Walk all physical nets in the EDIF netlist to connect driver -> loads
        Map<EDIFHierNet, List<EDIFHierPortInst>> netPinMap = netlist.getPhysicalNetPinMap();
        int matchedConns = 0;
        for (Map.Entry<EDIFHierNet, List<EDIFHierPortInst>> entry : netPinMap.entrySet()) {
            String physNetName = entry.getKey().getHierarchicalNetName();
            List<EDIFHierPortInst> pins = entry.getValue();
            if (pins == null || pins.size() < 2) continue;

            // Find driver cell vertex (or superSource=0 for primary input ports)
            int srcV = -1;
            float srcDly = 0.0f;
            for (EDIFHierPortInst pi : pins) {
                if (pi.isOutput() && !pi.getPortInst().isTopLevelPort()) {
                    EDIFHierCellInst cInst = pi.getFullHierarchicalInst();
                    if (cInst != null) {
                        Integer vid = cellToRawV.get(cInst.getFullHierarchicalInstName());
                        if (vid != null) {
                            srcV = vid;
                            srcDly = isSeq[vid] ? 0.0f : cellDly[vid]; // seq delay already on 0->vid
                            break;
                        }
                    }
                } else if (pi.getPortInst().isTopLevelPort() && pi.isInput()) {
                    srcV = 0;
                    srcDly = 0.0f;
                }
            }
            if (srcV < 0) continue;

            // Build quick SiteInst -> Connection index lookup for this physical net
            List<Integer> netConns = netNameToConns.get(physNetName);
            Map<SiteInst, Integer> siteToConn = null;
            if (netConns != null && !netConns.isEmpty()) {
                siteToConn = new IdentityHashMap<>(netConns.size() * 2);
                for (int ci : netConns) {
                    SitePinInst sp = conns.get(ci).getSink();
                    if (sp != null && sp.getSiteInst() != null) {
                        siteToConn.putIfAbsent(sp.getSiteInst(), ci);
                    }
                }
            }

            for (EDIFHierPortInst pi : pins) {
                if (pi.getPortInst().isTopLevelPort() && pi.isOutput()) {
                    eU.add(srcV); eV.add(1); eD.add(srcDly); eC.add(-1);
                    continue;
                }
                if (!pi.isInput() || pi.getPortInst().isTopLevelPort()) continue;
                EDIFHierCellInst cInst = pi.getFullHierarchicalInst();
                if (cInst == null) continue;
                String loadName = cInst.getFullHierarchicalInstName();
                Integer loadV = cellToRawV.get(loadName);
                if (loadV == null || loadV == srcV) continue;

                // Ignore clock pins (C/CLK/CLKARDCLK/CLKBWRCLK)
                String pName = pi.getPortInst().getName();
                if (pName.equals("C") || pName.equals("CLK") || pName.startsWith("CLK")) continue;

                int dstV = isSeq[loadV] ? 1 : loadV; // break paths cleanly at flip-flops/BRAM/DSP regs!
                int ci = -1;
                if (siteToConn != null) {
                    SiteInst si = cellNameToSite.get(loadName);
                    if (si != null) {
                        Integer foundCi = siteToConn.get(si);
                        if (foundCi != null) {
                            ci = foundCi;
                            matchedConns++;
                        }
                    }
                }
                eU.add(srcV); eV.add(dstV); eD.add(srcDly); eC.add(ci);
            }
        }

        // Kahn's topological sort (drops any rare back-edges to guarantee strict DAG for GPU run_sta!)
        int rawE = eU.size();
        int[] outHead = new int[rawV + 1];
        int[] inDeg = new int[rawV];
        for (int i = 0; i < rawE; i++) {
            outHead[eU.get(i) + 1]++;
            inDeg[eV.get(i)]++;
        }
        for (int i = 0; i < rawV; i++) outHead[i + 1] += outHead[i];
        int[] outEdges = new int[rawE];
        int[] cur = Arrays.copyOf(outHead, rawV);
        for (int i = 0; i < rawE; i++) outEdges[cur[eU.get(i)]++] = i;

        int[] oldToNew = new int[rawV];
        Arrays.fill(oldToNew, -1);
        ArrayDeque<Integer> q = new ArrayDeque<>(rawV);
        for (int v = 0; v < rawV; v++) {
            if (inDeg[v] == 0) q.add(v);
        }
        int nextId = 0;
        while (!q.isEmpty()) {
            int u = q.poll();
            if (u == 1) continue; // place superSink last!
            oldToNew[u] = nextId++;
            for (int p = outHead[u]; p < outHead[u + 1]; p++) {
                int v = eV.get(outEdges[p]);
                if (--inDeg[v] == 0) q.add(v);
            }
        }
        // Assign remaining cycle-participating vertices before superSink
        for (int v = 0; v < rawV; v++) {
            if (v != 1 && oldToNew[v] < 0) oldToNew[v] = nextId++;
        }
        oldToNew[1] = nextId++;
        res.V = nextId;
        res.superSrcId = oldToNew[0];
        res.superSnkId = oldToNew[1];

        // Keep strictly forward DAG edges (oldToNew[u] < oldToNew[v])
        ArrayList<Integer> dagSrc = new ArrayList<>(rawE);
        ArrayList<Integer> dagDst = new ArrayList<>(rawE);
        ArrayList<Float>   dagDly = new ArrayList<>(rawE);
        ArrayList<Integer> dagCon = new ArrayList<>(rawE);
        @SuppressWarnings("unchecked")
        ArrayList<Integer>[] connEdges = new ArrayList[C];
        int droppedCycles = 0;
        for (int i = 0; i < rawE; i++) {
            int nu = oldToNew[eU.get(i)];
            int nv = oldToNew[eV.get(i)];
            if (nu < nv) {
                int idx = dagSrc.size();
                dagSrc.add(nu);
                dagDst.add(nv);
                dagDly.add(eD.get(i));
                int ci = eC.get(i);
                dagCon.add(ci);
                if (ci >= 0) {
                    if (connEdges[ci] == null) connEdges[ci] = new ArrayList<>(2);
                    connEdges[ci].add(idx);
                }
            } else {
                droppedCycles++;
            }
        }

        res.TE = dagSrc.size();
        res.teSrc = new int[res.TE];
        res.teDst = new int[res.TE];
        res.teFixedDelay = new float[res.TE];
        res.teConn = new int[res.TE];
        for (int i = 0; i < res.TE; i++) {
            res.teSrc[i] = dagSrc.get(i);
            res.teDst[i] = dagDst.get(i);
            res.teFixedDelay[i] = dagDly.get(i);
            res.teConn[i] = dagCon.get(i);
        }
        res.connTEStart = new int[C];
        res.connTECount = new int[C];
        res.connTEFlat = new ArrayList<>(res.TE);
        int coveredConns = 0;
        for (int ci = 0; ci < C; ci++) {
            res.connTEStart[ci] = res.connTEFlat.size();
            if (connEdges[ci] != null) {
                coveredConns++;
                res.connTEFlat.addAll(connEdges[ci]);
            }
            res.connTECount[ci] = res.connTEFlat.size() - res.connTEStart[ci];
        }
        System.out.printf("SYNTH_TIMING built V=%d TE=%d coveredConns=%d/%d (%.1f%%) droppedBackEdges=%d req=%.0fps in %.2fs%n",
                res.V, res.TE, coveredConns, C, 100.0 * coveredConns / Math.max(1, C),
                droppedCycles, timingReqPs, (System.nanoTime() - t0) * 1e-9);
        return res;
    }
}
