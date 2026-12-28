package com.xilinx.rapidwright.rwroute;

import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import com.xilinx.rapidwright.design.Design;
import com.xilinx.rapidwright.design.Net;
import com.xilinx.rapidwright.design.SitePinInst;
import com.xilinx.rapidwright.device.Node;
import com.xilinx.rapidwright.device.PIP;
import com.xilinx.rapidwright.device.TileTypeEnum;
import com.xilinx.rapidwright.timing.delayestimator.DelayEstimatorBase;
import com.xilinx.rapidwright.timing.delayestimator.InterconnectInfo;

/**
 * Dump, for every routed sink pin of a routed DCP, the RWRoute model interconnect delay and the node
 * composition (intent-code counts, long-long transitions, side branches) of its route.
 * Used to calibrate the delay model against Vivado get_net_delays on our own routes.
 * Columns: net  SITE/PIN  model_ps  hops  sidebranches  netSinks  IC:count,...
 */
public class DelayDump {
    public static void main(String[] args) throws Exception {
        Design d = Design.readCheckpoint(args[0]);
        DelayEstimatorBase<InterconnectInfo> est = new DelayEstimatorBase<>(d.getDevice(), new InterconnectInfo(), false, 0);
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(Paths.get(args[1])))) {
            int n = 0, bad = 0;
            for (Net net : d.getNets()) {
                if (net.isClockNet() || net.isStaticNet() || net.getPIPs().isEmpty() || net.getSource() == null) continue;
                Map<Node, Node> parent = new HashMap<>();
                Map<Node, List<Node>> children = new HashMap<>();
                for (PIP p : net.getPIPs()) {
                    Node a = p.getStartNode(), b = p.getEndNode();
                    if (a == null || b == null) continue;
                    parent.putIfAbsent(b, a);
                    children.computeIfAbsent(a, k -> new ArrayList<>()).add(b);
                }
                for (SitePinInst sink : net.getSinkPins()) {
                    Node sn = sink.getConnectedNode();
                    if (sn == null) { bad++; continue; }
                    if (sn.getTile().getTileTypeEnum() != TileTypeEnum.INT) {
                        Node p = parent.get(sn);
                        while (p != null && p.getTile().getTileTypeEnum() != TileTypeEnum.INT) p = parent.get(p);
                        if (p == null) { bad++; continue; }
                        sn = p;
                    }
                    TreeMap<String, Integer> cnt = new TreeMap<>();
                    double delay = 0; int hops = 0, branch = 0;
                    Node cur = sn;
                    while (cur != null && hops < 1000) {
                        Node up = parent.get(cur);
                        short nd = RouterHelper.computeNodeDelay(est, cur);
                        short ex = up == null ? 0 : DelayEstimatorBase.getExtraDelay(cur, DelayEstimatorBase.isLong(up));
                        delay += nd + ex;
                        cnt.merge(cur.getIntentCode().toString(), 1, Integer::sum);
                        if (ex > 0) cnt.merge("LONGLONG", 1, Integer::sum);
                        List<Node> ch = children.get(cur);
                        if (ch != null && ch.size() > 1) branch += ch.size() - 1;
                        cur = up; hops++;
                    }
                    StringBuilder b = new StringBuilder();
                    for (Map.Entry<String, Integer> e : cnt.entrySet()) b.append(e.getKey()).append(':').append(e.getValue()).append(',');
                    w.println(net.getName() + "\t" + sink.getSite().getName() + "/" + sink.getName() + "\t" + (int) delay + "\t"
                            + hops + "\t" + branch + "\t" + net.getSinkPins().size() + "\t" + b);
                    n++;
                }
            }
            System.out.println("DUMPED " + n + " bad=" + bad);
        }
    }
}
