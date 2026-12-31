#!/usr/bin/env python3
"""Master aggregator for v0.21 (dyFEMRoute / DyFEM) results.
Reads verified v0.21 GPU logs + Direct .dcp import logs + Vivado 2023.2 zero-assist STA qor.json,
merges with preserved verified baseline records (Vivado 4t/8t, RWRoute 1t, CUFR 8t, RWRoute-TD)
from docs/data/p0_master_results_v18e.json, and writes:
  - docs/data/p0_master_results.json (updated single source of truth for plots & paper!)
  - docs/data/p0_master_zcu106.csv
  - Comprehensive console report of EVERY metric needed for Tables 2-7 & Figs. 3-5!
"""
import csv
import json
import math
import os
import re
import statistics

W = "/home/byao/fexp/routing_solver_1221/femroute_1227"
DATA_DIR = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/data"
V18E_PATH = f"{DATA_DIR}/p0_master_results_v18e.json"
OUT_JSON = f"{DATA_DIR}/p0_master_results.json"
OUT_CSV = f"{DATA_DIR}/p0_master_zcu106.csv"

ZCU27 = [
    "gemm_layer", "rocket4_full", "clstm_med", "tpu_large_ws", "lu64pe", "rocket2",
    "clstm_small", "rocket8_small", "dla_small", "mcml", "lstm", "lu32pe", "rocket4_med",
    "stereovision2", "lu8pe", "bgm", "attention_layer", "eltwise_layer", "biriscv",
    "conv_layer", "softmax", "spmv", "mkDelayWorker32B", "or1200", "raygentop",
    "mkSMAdapter4B", "sha",
]
TIGHT5 = ["conv_layer", "dla_small", "lstm", "clstm_med", "rocket4_med"]
U50_5 = ["u50_or1200", "u50_bgm", "u50_rocket4_med", "u50_lstm", "u50_lu32pe"]
VCU108_4 = ["vcu108_or1200", "vcu108_bgm", "vcu108_rocket4_med", "vcu108_lu32pe"]
V80_5 = ["v80_or1200", "v80_bgm", "v80_rocket4_med", "v80_lstm", "v80_lu32pe"]
ABL4 = ["biriscv", "lu32pe", "mcml", "rocket2"]
PLACE7 = [
    "biriscv_p_Quick", "dla_small_p_Quick", "dla_small_p_ExtraNetDelay_high",
    "lu32pe_p_Quick", "lu32pe_p_ExtraNetDelay_high",
    "rocket4_med_p_Quick", "rocket4_med_p_ExtraNetDelay_high",
]


def gmean(xs):
    xs = [float(x) for x in xs if x is not None and float(x) > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fv(x):
    if x is None or x in ("", "-", "NA", "inf", "-inf"):
        return None
    try:
        return float(x)
    except Exception:
        return None


def parse_master_gpu_logs(paths):
    """Parse >>> RUN <tag> blocks from one or more master logs (later overrides earlier for same tag)."""
    recs = {}
    cur_tag = None
    cur_lines = []

    def flush():
        nonlocal cur_tag, cur_lines
        if not cur_tag:
            return
        txt = "\n".join(cur_lines)
        d = {"tag": cur_tag}
        m = re.search(
            r"GPU_FEM_DONE over=(\d+) overNodes=(\d+) cpd=([0-9.]+) solve_s=([0-9.]+) \(([^)]+)\) "
            r"pricing=(\d+)(?: t0Hit=[0-9.]+%)? newCols=(\d+) t15=\d+/\d+ fb=(\d+)(.*)",
            txt,
        )
        if m:
            d["fem_over"] = int(m.group(1))
            d["fem_over_nodes"] = int(m.group(2))
            d["fem_cpd_ps"] = float(m.group(3))
            d["fem_solve_s"] = float(m.group(4))
            sub = m.group(5)
            for k in ("t1", "t15", "fbg", "fba", "fb", "sweep", "mf", "decode", "sta"):
                mk = re.search(rf"\b{k}=([0-9.]+)s", sub)
                if mk:
                    d[f"{k}_s"] = float(mk.group(1))
            d["pricing"] = int(m.group(6))
            d["new_cols"] = int(m.group(7))
            d["fb_conns"] = int(m.group(8))
            tail = m.group(9)
            for k, ok in (
                ("graphs", "graphs"),
                ("activePairs", "active_pairs"),
                ("arenaElems", "arena_elems"),
                ("vramMB", "gpu_used_vram_mb"),
                ("selfVramMB", "self_vram_mb"),
            ):
                mk = re.search(rf"\b{k}=([0-9.]+)", tail)
                if mk:
                    d[ok] = float(mk.group(1)) if "mb" in ok else int(mk.group(1))
        mp = re.search(
            r"GPU_POLISH fem_over=(\d+) final_over=(\d+)(?: probe_solved=(\d+))? polished_conns=(\d+) "
            r"fem_kept=([0-9.]+)% cpd=([0-9.]+) polish_s=([0-9.]+) total_solve_s=([0-9.]+)",
            txt,
        )
        if mp:
            d["final_over"] = int(mp.group(2))
            d["polished_conns"] = int(mp.group(4))
            d["fem_kept_pct"] = float(mp.group(5))
            d["polish_s"] = float(mp.group(7))
            d["gpu_total_s"] = float(mp.group(8))
        mc = re.search(
            r"GPU_CRIT_POLISH passes=(\d+) moves=(\d+) push_moves=(\d+) over_chk=(\d+) "
            r"cpd_before=([0-9.]+) cpd_after=([0-9.]+) delta_ps=([-0-9.]+) time_s=([0-9.]+) total_solve_s=([0-9.]+)",
            txt,
        )
        if mc:
            d["push_moves"] = int(mc.group(3))
            d["cpd_before_push"] = float(mc.group(5))
            d["cpd_after_push"] = float(mc.group(6))
            d["crit_pol_delta_ps"] = float(mc.group(7))
            d["crit_pol_s"] = float(mc.group(8))
            d["gpu_total_s"] = float(mc.group(9))
        mt = re.search(
            r"GPU_TREE_VERIFY over=(\d+) multi_drv=(\d+) unrouted=(\d+) fixed_nets=(\d+) "
            r"tree_s=([0-9.]+) total_solve_s=([0-9.]+)",
            txt,
        )
        if mt:
            d["tree_over"] = int(mt.group(1))
            d["tree_mdrv"] = int(mt.group(2))
            d["tree_s"] = float(mt.group(5))
            d["gpu_total_s"] = float(mt.group(6))
        mw = re.search(r"WROTE \S+ \(RTE2 C=(\d+) L=(\d+) over=(\d+) mdrv=(\d+)\) total_s=([0-9.]+)", txt)
        if mw:
            d["C"] = int(mw.group(1))
            d["rte2_L"] = int(mw.group(2))
            d["rte2_over"] = int(mw.group(3))
            d["gpu_wall_s"] = float(mw.group(5))
        if "gpu_total_s" not in d and "fem_solve_s" in d:
            d["gpu_total_s"] = d["fem_solve_s"]
        if "fem_kept_pct" not in d and "fem_over" in d and d["fem_over"] == 0:
            d["fem_kept_pct"] = 100.0
        # Record last round overlaps if diverged before GPU_FEM_DONE
        if "fem_over" not in d:
            rs = re.findall(r"GPU_FEM round=\d+ .*?over=(\d+)", txt)
            if rs:
                d["fem_over"] = int(rs[-1])
                d["diverged"] = True
        recs[cur_tag] = d
        cur_tag = None
        cur_lines = []

    for path in paths:
        if not os.path.exists(path):
            continue
        for line in open(path):
            m = re.match(r"^>>> RUN (\S+)\s+\|", line)
            if m:
                flush()
                cur_tag = m.group(1)
                cur_lines = [line]
            elif cur_tag:
                cur_lines.append(line)
        flush()
    return recs


def parse_audit_dir(rdir, exp_name):
    out = {"dir": rdir}
    qp = f"{rdir}/vivado/qor.json"
    if os.path.exists(qp):
        j = json.load(open(qp))
        sta = j.get("sta", {})
        rt = j.get("route", {})
        out["bad_signal_nets"] = j.get("bad_signal_nets", rt.get("route_errors"))
        out["wns"] = fv(sta.get("wns"))
        out["tns"] = fv(sta.get("tns"))
        out["setup_fail"] = int(sta["setup_fail"]) if str(sta.get("setup_fail", "")).isdigit() else None
        out["whs"] = fv(sta.get("whs"))
        out["hold_fail"] = int(sta["hold_fail"]) if str(sta.get("hold_fail", "")).isdigit() else None
    elog = f"{W}/gpu_export/{exp_name}/export.log"
    if os.path.exists(elog):
        et = open(elog).read()
        m = re.search(r"EXPORT_DONE.*N=(\d+) E=(\d+) C=(\d+) M=(\d+).*time=([0-9.]+)s", et)
        if m:
            out["N"] = int(m.group(1))
            out["E"] = int(m.group(2))
            out["C"] = int(m.group(3))
            out["M"] = int(m.group(4))
            out["export_s"] = float(m.group(5))
    ilog = f"{rdir}/import.log"
    if os.path.exists(ilog):
        it = open(ilog).read()
        md = re.search(r"GPU_DIRECT_IMPORT imported=(\d+)/(\d+) verifyOver=(\d+) verifyMultiDrv=(\d+) time=([0-9.]+)s", it)
        if md:
            out["direct_import"] = True
            out["import_load_s"] = float(md.group(5))
            out["import_over"] = int(md.group(3))
        else:
            ml = re.search(r"GPU_IMPORT imported=(\d+)/(\d+) over=(\d+) overNodes=(\d+) cpd=[0-9.]+ time=([0-9.]+)s", it)
            if ml:
                out["direct_import"] = False
                out["import_load_s"] = float(ml.group(5))
                out["import_over"] = int(ml.group(3))
        mp = re.search(r"Nodes popped:\s+(\d+)", it)
        if mp:
            out["java_popped"] = int(mp.group(1))
        mr = re.search(r"Route design:\s+([0-9.]+)s", it)
        if mr:
            out["l3_route_s"] = float(mr.group(1))
        mw = re.search(r"Total wirelength:\s+(\d+)", it)
        if mw:
            out["wl"] = int(mw.group(1))
        mt = re.search(r"IMPORT_ROUTE_WALL_S ([0-9.]+)", it)
        if mt:
            out["import_wall_s"] = float(mt.group(1))
        mtot = re.search(r"WROTE .* total_s=([0-9.]+)", it)
        if mtot:
            out["import_total_s"] = float(mtot.group(1))
    return out


def merge_gpu_audit(gpu_d, aud_d):
    m = dict(aud_d)
    if gpu_d:
        m.update(gpu_d)
    if "gpu_total_s" in m:
        l3 = m.get("l3_route_s", m.get("import_load_s", 0.0))
        m["legal_route_s"] = round(m["gpu_total_s"] + l3, 2)
        m["e2e_s"] = round(m.get("export_s", 0.0) + m["gpu_total_s"] + m.get("import_wall_s", l3), 2)
    return m


def main():
    base = json.load(open(V18E_PATH))
    gpu_logs = parse_master_gpu_logs([
        f"{W}/runs/v021_logs/master_v021.log",
        f"{W}/runs/v021_logs/master_v021_p4b5.log",
        f"{W}/runs/v021_logs/master_v021_finish.log",
    ])
    print(f"Parsed {len(gpu_logs)} GPU run records from v0.21 logs.\n")

    # ---- 1. ZCU106 (27 circuits) ----
    print("=" * 110)
    print("ZCU106 27 CIRCUITS (v0.21 vs Baselines)")
    print("=" * 110)
    print(f"{'Circuit':<18} {'bad':>3} {'WNS':>8} {'RW_WNS':>8} {'CU_WNS':>8} {'VivWNS':>8} | "
          f"{'Core':>6} {'L3':>5} {'Leg':>6} {'E2E':>6} {'Viv':>6} {'RW':>6} {'CU':>6} | {'SpV':>5} {'Kept':>7} {'VRAM':>5}")
    sp_v_core, sp_v_leg, sp_v_e2e = [], [], []
    sp_r_core, sp_r_leg, sp_r_e2e = [], [], []
    sp_c_core, sp_c_leg, sp_c_e2e = [], [], []
    sp_v_mass, sp_r_mass, sp_c_mass = [], [], []
    wns_rw_d, wns_cu_d = [], []
    wl_overheads = []
    vram_max = 0.0
    hold_pass_zcu = 0
    kept_min = 100.0
    massive13 = set(ZCU27[:13])

    for b in ZCU27:
        rec = base["zcu27"][b]
        g = merge_gpu_audit(gpu_logs.get(f"zcu27:{b}"), parse_audit_dir(f"{W}/runs/v021_zcu27_{b}", b))
        # Keep old keys compatible with plot scripts (`gpu_v18e` updated to v0.21, also store `gpu_v021`)
        rec["gpu_v021"] = g
        rec["gpu_v18e"] = g  # plots read rec["gpu_v18e"]
        vv = rec["vivado"]
        rw = rec["rwroute"] or {}
        c8 = rec["cufr8"] or {}
        ok_open = (rw.get("bad_signal_nets") == 0) and (c8.get("bad_signal_nets") == 0)

        v_t = vv["wall_s"]
        g_core = g["gpu_total_s"]
        g_leg = g["legal_route_s"]
        g_e2e = g["e2e_s"]
        sp_v_core.append(v_t / g_core)
        sp_v_leg.append(v_t / g_leg)
        sp_v_e2e.append(v_t / g_e2e)
        if b in massive13:
            sp_v_mass.append(v_t / g_core)

        if ok_open:
            r_core = rw.get("route_design_s", rw["wall_s"])
            c_core = c8.get("route_design_s", c8["wall_s"])
            r_e2e = rw["wall_s"]
            c_e2e = c8["wall_s"]
            sp_r_core.append(r_core / g_core)
            sp_r_leg.append(r_core / g_leg)
            sp_r_e2e.append(r_e2e / g_e2e)
            sp_c_core.append(c_core / g_core)
            sp_c_leg.append(c_core / g_leg)
            sp_c_e2e.append(c_e2e / g_e2e)
            if b in massive13:
                sp_r_mass.append(r_core / g_core)
                sp_c_mass.append(c_core / g_core)
            if g.get("wns") is not None and rw.get("wns") is not None:
                wns_rw_d.append(g["wns"] - rw["wns"])
            if g.get("wns") is not None and c8.get("wns") is not None:
                wns_cu_d.append(g["wns"] - c8["wns"])
            if g.get("wl") and rw.get("wl"):
                wl_overheads.append((g["wl"] - rw["wl"]) / rw["wl"] * 100.0)
            elif g.get("rte2_L") and rw.get("wl"):
                wl_overheads.append((g["rte2_L"] - rw["wl"]) / rw["wl"] * 100.0)

        vram_max = max(vram_max, g.get("self_vram_mb", 0.0))
        if (g.get("whs") is not None) and g["whs"] >= 0.0:
            hold_pass_zcu += 1
        kept_min = min(kept_min, g.get("fem_kept_pct", 100.0))

        fmt = lambda x: f"{x:+8.3f}" if x is not None else f"{'---':>8}"
        r_s = rw.get("route_design_s", rw.get("wall_s")) if ok_open else None
        c_s = c8.get("route_design_s", c8.get("wall_s")) if ok_open else None
        print(f"{b:<18} {str(g.get('bad_signal_nets')):>3} {fmt(g.get('wns'))} {fmt(rw.get('wns') if ok_open else None)} "
              f"{fmt(c8.get('wns') if ok_open else None)} {fmt(vv.get('wns'))} | "
              f"{g_core:6.1f} {g.get('l3_route_s',0):5.1f} {g_leg:6.1f} {g_e2e:6.1f} {v_t:6.1f} "
              f"{(f'{r_s:6.1f}' if r_s else '   ---')} {(f'{c_s:6.1f}' if c_s else '   ---')} | "
              f"{v_t/g_core:5.1f} {g.get('fem_kept_pct',100):6.2f}% {g.get('self_vram_mb',0):5.0f}")

    print(f"\nZCU106 Summary (n=27 Viv / n=24 Open):")
    print(f"  vs Vivado 4t : Core={gmean(sp_v_core):.2f}x | Leg={gmean(sp_v_leg):.2f}x | E2E={gmean(sp_v_e2e):.2f}x | Massive={gmean(sp_v_mass):.2f}x")
    print(f"  vs RWRoute 1t: Core={gmean(sp_r_core):.2f}x | Leg={gmean(sp_r_leg):.2f}x | E2E={gmean(sp_r_e2e):.2f}x | Massive={gmean(sp_r_mass):.2f}x")
    print(f"  vs CUFR 8t   : Core={gmean(sp_c_core):.2f}x | Leg={gmean(sp_c_leg):.2f}x | E2E={gmean(sp_c_e2e):.2f}x | Massive={gmean(sp_c_mass):.2f}x")
    print(f"  WNS vs RW (n={len(wns_rw_d)}): wins={sum(d>0.0005 for d in wns_rw_d)}, ties={sum(abs(d)<=0.0005 for d in wns_rw_d)}, mean={statistics.mean(wns_rw_d):+.3f}ns, med={statistics.median(wns_rw_d):+.3f}ns")
    print(f"  WNS vs CU (n={len(wns_cu_d)}): wins={sum(d>0.0005 for d in wns_cu_d)}, ties={sum(abs(d)<=0.0005 for d in wns_cu_d)}, mean={statistics.mean(wns_cu_d):+.3f}ns, med={statistics.median(wns_cu_d):+.3f}ns")
    print(f"  Hold pass ZCU106: {hold_pass_zcu}/27 | Min FEM kept: {kept_min:.2f}% | Max selfVRAM ZCU: {vram_max:.0f} MB")
    if wl_overheads:
        print(f"  WL overhead vs RW (n={len(wl_overheads)}): mean={statistics.mean(wl_overheads):+.2f}%, med={statistics.median(wl_overheads):+.2f}%")

    # ---- 2. Multi-Arch (U50, VCU108, V80 NTD, V80 TD) ----
    print("\n" + "=" * 110)
    print("MULTI-ARCHITECTURE (U50 5, VCU108 4, V80 NTD 5, V80 TD 5)")
    print("=" * 110)
    ma_stats = {}
    for suite, keys, suffix in [
        ("u50", U50_5, ""),
        ("vcu108", VCU108_4, ""),
        ("v80_ntd", V80_5, ""),
        ("v80_td", V80_5, "_td"),
    ]:
        sv_c, sv_l, sv_e = [], [], []
        sr_c, sr_l, sr_e = [], [], []
        sc_c, sc_l, sc_e = [], [], []
        hold_ok = 0
        print(f"\n--- {suite.upper()} ---")
        for b in keys:
            rec = base[suite][b]
            tag = f"{b}{suffix}"
            g = merge_gpu_audit(gpu_logs.get(f"multiarch:{tag}"), parse_audit_dir(f"{W}/runs/v021_ma_{tag}", tag))
            rec["gpu_v021"] = g
            rec["gpu_v18e"] = g
            vv = rec["vivado"]
            rw = rec.get("rwroute") or rec.get("rwroute_v26") or {}
            c8 = rec.get("cufr8") or {}
            vram_max = max(vram_max, g.get("self_vram_mb", 0.0))
            if (g.get("whs") is not None) and g["whs"] >= 0.0:
                hold_ok += 1

            v_t = vv["wall_s"]
            gc, gl, ge = g["gpu_total_s"], g["legal_route_s"], g["e2e_s"]
            sv_c.append(v_t / gc); sv_l.append(v_t / gl); sv_e.append(v_t / ge)
            if suite == "v80_td" and rec.get("rw26_td"):
                r26 = rec["rw26_td"]
                rc = r26.get("route_design_s", r26["wall_s"])
                re2e = r26["wall_s"]
                sr_c.append(rc / gc); sr_l.append(rc / gl); sr_e.append(re2e / ge)
            elif suite in ("u50", "vcu108"):
                rc = rw.get("route_design_s", rw.get("wall_s"))
                re2e = rw.get("wall_s")
                cc = c8.get("route_design_s", c8.get("wall_s"))
                ce2e = c8.get("wall_s")
                if rc: sr_c.append(rc / gc); sr_l.append(rc / gl)
                if re2e: sr_e.append(re2e / ge)
                if cc: sc_c.append(cc / gc); sc_l.append(cc / gl)
                if ce2e: sc_e.append(ce2e / ge)
            elif suite == "v80_ntd":
                re2e = rw.get("wall_s")
                ce2e = c8.get("wall_s")
                if re2e: sr_e.append(re2e / ge)
                if ce2e: sc_e.append(ce2e / ge)
                if rw.get("route_design_s"): sr_c.append(rw["route_design_s"] / gc); sr_l.append(rw["route_design_s"] / gl)
                if c8.get("route_design_s"): sc_c.append(c8["route_design_s"] / gc); sc_l.append(c8["route_design_s"] / gl)

            print(f"  {tag:<18} bad={g.get('bad_signal_nets')} wns={g.get('wns')} whs={g.get('whs')} "
                  f"core={gc:.2f}s l3={g.get('l3_route_s',0):.2f}s popped={g.get('java_popped')} "
                  f"e2e={ge:.2f}s viv={v_t:.1f}s spV={v_t/gc:.1f}x")
        ma_stats[suite] = (sv_c, sv_l, sv_e, sr_c, sr_l, sr_e, sc_c, sc_l, sc_e, hold_ok)
        print(f"  GM {suite}: vsViv={gmean(sv_c):.2f}/{gmean(sv_l):.2f}/{gmean(sv_e):.2f}x | "
              f"vsRW={gmean(sr_c) or 0:.2f}/{gmean(sr_l) or 0:.2f}/{gmean(sr_e) or 0:.2f}x | "
              f"vsCU={gmean(sc_c) or 0:.2f}/{gmean(sc_l) or 0:.2f}/{gmean(sc_e) or 0:.2f}x | hold={hold_ok}/{len(keys)}")

    # All-Suite (41 Vivado: ZCU27+VCU4+U50_5+V80TD_5; and with V80 NTD; 38 Open: ZCU24+VCU4+U50_5+V80NTD_5)
    all_v_core_td = sp_v_core + ma_stats["vcu108"][0] + ma_stats["u50"][0] + ma_stats["v80_td"][0]
    all_v_leg_td  = sp_v_leg  + ma_stats["vcu108"][1] + ma_stats["u50"][1] + ma_stats["v80_td"][1]
    all_v_e2e_td  = sp_v_e2e  + ma_stats["vcu108"][2] + ma_stats["u50"][2] + ma_stats["v80_td"][2]
    all_v_core_nt = sp_v_core + ma_stats["vcu108"][0] + ma_stats["u50"][0] + ma_stats["v80_ntd"][0]
    all_v_leg_nt  = sp_v_leg  + ma_stats["vcu108"][1] + ma_stats["u50"][1] + ma_stats["v80_ntd"][1]
    all_v_e2e_nt  = sp_v_e2e  + ma_stats["vcu108"][2] + ma_stats["u50"][2] + ma_stats["v80_ntd"][2]
    all_r_core = sp_r_core + ma_stats["vcu108"][3] + ma_stats["u50"][3] + ma_stats["v80_ntd"][3]
    all_r_leg  = sp_r_leg  + ma_stats["vcu108"][4] + ma_stats["u50"][4] + ma_stats["v80_ntd"][4]
    all_r_e2e  = sp_r_e2e  + ma_stats["vcu108"][5] + ma_stats["u50"][5] + ma_stats["v80_ntd"][5]
    all_c_core = sp_c_core + ma_stats["vcu108"][6] + ma_stats["u50"][6] + ma_stats["v80_ntd"][6]
    all_c_leg  = sp_c_leg  + ma_stats["vcu108"][7] + ma_stats["u50"][7] + ma_stats["v80_ntd"][7]
    all_c_e2e  = sp_c_e2e  + ma_stats["vcu108"][8] + ma_stats["u50"][8] + ma_stats["v80_ntd"][8]
    print("\n" + "=" * 110)
    print(f"ALL-SUITE GEOMEANS (Peak selfVRAM={vram_max/1024.0:.2f} GB [{vram_max:.0f} MB]):")
    print(f"  vs Vivado 4t (41, V80 TD) : Core={gmean(all_v_core_td):.2f}x | Leg={gmean(all_v_leg_td):.2f}x | E2E={gmean(all_v_e2e_td):.2f}x")
    print(f"  vs Vivado 4t (41, V80 NTD): Core={gmean(all_v_core_nt):.2f}x | Leg={gmean(all_v_leg_nt):.2f}x | E2E={gmean(all_v_e2e_nt):.2f}x")
    print(f"  vs RWRoute 1t (n={len(all_r_core)}/{len(all_r_e2e)}): Core={gmean(all_r_core):.2f}x | Leg={gmean(all_r_leg):.2f}x | E2E={gmean(all_r_e2e):.2f}x")
    print(f"  vs CUFR 8t    (n={len(all_c_core)}/{len(all_c_e2e)}): Core={gmean(all_c_core):.2f}x | Leg={gmean(all_c_leg):.2f}x | E2E={gmean(all_c_e2e):.2f}x")
    # Also 8t Vivado subset (5 designs)
    v8t_5 = ["biriscv", "dla_small", "rocket4_med", "lu32pe", "gemm_layer"]
    sp_v8t = []
    for b in v8t_5:
        v8 = base.get("vivado_8t", {}).get(b)
        if v8 and v8.get("wall_s"):
            sp_v8t.append(v8["wall_s"] / base["zcu27"][b]["gpu_v021"]["gpu_total_s"])
    if sp_v8t:
        print(f"  vs Vivado 8t (n={len(sp_v8t)}): Core={gmean(sp_v8t):.2f}x")

    # ---- 3. Tight-Clock 5 ----
    print("\n" + "=" * 110)
    print("TIGHT-CLOCK Fmax (5 circuits x {default, --reqPs})")
    print("=" * 110)
    t5_sv, t5_sr, t5_sc = [], [], []
    for b in TIGHT5:
        tr = base["tight5"][b]
        gd = merge_gpu_audit(gpu_logs.get(f"tight5_def:{b}_tight"), parse_audit_dir(f"{W}/runs/v021_t5_{b}_tight_def", f"{b}_tight"))
        gr = merge_gpu_audit(gpu_logs.get(f"tight5_req:{b}_tight"), parse_audit_dir(f"{W}/runs/v021_t5_{b}_tight_req", f"{b}_tight"))
        tr["tight_v021_def"] = gd
        tr["tight_v021_req"] = gr
        tr["tight_v18e"] = gd  # plots read tr["tight_v18e"]
        tv = tr["tight_vivado"]["wall_s"]
        trw = tr["tight_rw"]["route_design_s"]
        tcu = tr["tight_cufr8"]["route_design_s"]
        t5_sv.append(tv / gd["gpu_total_s"])
        t5_sr.append(trw / gd["gpu_total_s"])
        t5_sc.append(tcu / gd["gpu_total_s"])
        print(f"  {b:<14} DEF: bad={gd.get('bad_signal_nets')} wns={gd.get('wns')} tns={gd.get('tns')} fail={gd.get('setup_fail')} t={gd['gpu_total_s']:.1f}s ({tv/gd['gpu_total_s']:.1f}/{trw/gd['gpu_total_s']:.1f}/{tcu/gd['gpu_total_s']:.1f}x) | "
              f"REQ: bad={gr.get('bad_signal_nets')} wns={gr.get('wns')} tns={gr.get('tns')} fail={gr.get('setup_fail')} whs={gr.get('whs')} t={gr['gpu_total_s']:.1f}s")
    print(f"  Tight5 GM Core Speedup: vsViv={gmean(t5_sv):.2f}x / vsRW={gmean(t5_sr):.2f}x / vsCU={gmean(t5_sc):.2f}x")

    # ---- 4. 4-Solvers ----
    print("\n" + "=" * 110)
    print("4-SOLVER COMPARISON (fem / potts_sa / simcim / dsb)")
    print("=" * 110)
    for sv in ["fem", "potts_sa", "simcim", "dsb"]:
        row_s = []
        ts = []
        for c in ABL4:
            g = gpu_logs.get(f"solver:{c}:{sv}") or (gpu_logs.get(f"zcu27:{c}") if sv == "fem" else {})
            aud = parse_audit_dir(f"{W}/runs/v021_zcu27_{c}" if sv == "fem" else f"{W}/runs/v021_sv_{c}_{sv}", c)
            m = merge_gpu_audit(g, aud)
            ts.append(m.get("gpu_total_s"))
            row_s.append(f"{c}:ov={m.get('fem_over')}/wns={m.get('wns')}/t={m.get('gpu_total_s',0):.1f}s")
        print(f"  {sv:<10} GM={gmean(ts):.1f}s | " + " | ".join(row_s))

    # ---- 5. Ablations + Annealing + ExactGrad + S6 Push-Aside ----
    print("\n" + "=" * 110)
    print("ABLATIONS, ANNEALING (inv/exp/lin), EXACTGRAD (eg1/eg3/eg4), S6 PUSH-ASIDE")
    print("=" * 110)
    abl_specs = [
        ("Full (inv)",     lambda c: (f"zcu27:{c}",           f"v021_zcu27_{c}")),
        ("Pre-Push (S6)",  lambda c: (f"s6_push:{c}:r1",      f"v021_abl_{c}_prepush_r1")),
        ("Post-Push (S6)", lambda c: (f"s6_push:{c}:r1",      f"v021_abl_{c}_postpush_r1")),
        ("w/o Push (clean)",lambda c:(f"clean_abl:{c}:noPush",f"v021_abl_{c}_prepush_r1")),
        ("Anneal exp",     lambda c: (f"clean_abl:{c}:anneal_exp", f"v021_abl_{c}_exp")),
        ("Anneal lin",     lambda c: (f"clean_abl:{c}:anneal_lin", f"v021_abl_{c}_lin")),
        ("w/o AHS",        lambda c: (f"clean_abl:{c}:noAHS", f"v021_abl_{c}_noAHS")),
        ("w/o Finite-T",   lambda c: (f"clean_abl:{c}:mix0",  f"v021_abl_{c}_mix0")),
        ("Jacobi Sync",    lambda c: (f"clean_abl:{c}:jac1",  f"v021_abl_{c}_jac1")),
        ("Pool Cap K=1",   lambda c: (f"clean_abl:{c}:poolK1",f"v021_abl_{c}_poolK1")),
        ("eg1 (exAdd)",    lambda c: (f"clean_abl:{c}:eg1_exAdd", f"v021_abl_{c}_eg1")),
        ("eg3 (exMul)",    lambda c: (f"clean_abl:{c}:eg3_exMul", f"v021_abl_{c}_eg3")),
        ("eg4 (suAdd)",    lambda c: (f"clean_abl:{c}:eg4_suAdd", f"v021_abl_{c}_eg4")),
        ("w/o ColGen",     lambda c: (f"abl:{c}:frozen",      None)),
        ("w/o Sharing",    lambda c: (f"abl:{c}:noShare",     None)),
        ("Quad Loss",      lambda c: (f"abl:{c}:quadLoss",    None)),
    ]
    for label, fn in abl_specs:
        cells = []
        ts = []
        for c in ABL4:
            gtag, adir = fn(c)
            g = gpu_logs.get(gtag) or gpu_logs.get(gtag.replace("clean_abl:", "abl:")) or {}
            aud = parse_audit_dir(f"{W}/runs/{adir}", c) if adir else {}
            ov = g.get("fem_over")
            wns = aud.get("wns")
            t = g.get("gpu_total_s")
            if t and label not in ("w/o ColGen", "w/o Sharing", "Quad Loss"):
                ts.append(t)
            cells.append(f"{ov}/{wns if wns is not None else 'div'}({t:.1f}s)" if t else f"{ov}/div")
        print(f"  {label:<18} GM={(f'{gmean(ts):.1f}s' if ts else 'div'):>6} | " + " | ".join(cells))

    # ---- 6. 8-Thread OpenMP Cap ----
    print("\n" + "=" * 110)
    print("8-THREAD OPENMP CAP (omp8 vs 48t default)")
    print("=" * 110)
    for c in ["biriscv", "lu32pe", "rocket4_med", "gemm_layer"]:
        g48 = gpu_logs.get(f"zcu27:{c}", {})
        g8 = gpu_logs.get(f"omp8:{c}", {})
        if g48.get("gpu_total_s") and g8.get("gpu_total_s"):
            pct = (g8["gpu_total_s"] / g48["gpu_total_s"] - 1.0) * 100.0
            print(f"  {c:<14} 48t={g48['gpu_total_s']:.2f}s | 8t={g8['gpu_total_s']:.2f}s ({pct:+.1f}%)")

    # ---- 7. Placement Robustness + ISPD ----
    print("\n" + "=" * 110)
    print("PLACEMENT ROBUSTNESS (7) & ISPD (3)")
    print("=" * 110)
    for c in PLACE7 + ["ispd_ex1_dp", "ispd_ex1_viv", "ispd_ex3_viv"]:
        g = gpu_logs.get(f"robust:{c}", {})
        aud = parse_audit_dir(f"{W}/runs/v021_rob_{c}", c)
        print(f"  {c:<32} bad={aud.get('bad_signal_nets')} wns={aud.get('wns')} tns={aud.get('tns')} core={g.get('gpu_total_s')}s ov={g.get('fem_over')}")

    # ---- 8. Same-Host Xeon 8480C Scaling (update Ours to v0.21!) ----
    print("\n" + "=" * 110)
    print("SAME-HOST XEON 8480C SCALING (Ours = v0.21)")
    print("=" * 110)
    xeon_cu16 = {"biriscv": 72.2, "lu32pe": 258.8, "rocket4_med": 97.7}
    for c, c16 in xeon_cu16.items():
        gt = gpu_logs[f"zcu27:{c}"]["gpu_total_s"]
        print(f"  {c:<14} CU16t={c16:.1f}s | v0.21={gt:.1f}s ({c16/gt:.2f}x)")

    # Save updated master JSON & CSV
    with open(OUT_JSON, "w") as f:
        json.dump(base, f, indent=2)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["circuit", "nets", "conns", "bad", "wns", "tns", "whs", "core_s", "l3_s", "legal_s", "e2e_s", "viv_s", "rw_s", "cu_s", "fem_kept_pct", "self_vram_mb"])
        for b in ZCU27:
            rec = base["zcu27"][b]
            g = rec["gpu_v021"]
            vv = rec["vivado"]
            rw = rec["rwroute"] or {}
            c8 = rec["cufr8"] or {}
            w.writerow([b, g.get("M"), g.get("C"), g.get("bad_signal_nets"), g.get("wns"), g.get("tns"), g.get("whs"),
                        g.get("gpu_total_s"), g.get("l3_route_s"), g.get("legal_route_s"), g.get("e2e_s"),
                        vv.get("wall_s"), rw.get("route_design_s", rw.get("wall_s")), c8.get("route_design_s", c8.get("wall_s")),
                        g.get("fem_kept_pct"), g.get("self_vram_mb")])
    print(f"\nWrote updated {OUT_JSON} and {OUT_CSV}!")


if __name__ == "__main__":
    main()
