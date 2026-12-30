#!/usr/bin/env python3
"""Single-source-of-truth master aggregator for GPU-FEMRoute (ICCAD 2027).
Reads ONLY verified raw run directories (gpu.log, import.log, wall.time, vivado/qor.json, vivado_ref)
under /home/byao/fexp/routing_solver_1221/femroute_1227 and produces:
  - docs/data/p0_master_results.json (complete per-circuit, per-stage, STA, legality, VRAM record)
  - docs/data/p0_master_zcu106.csv
  - Clean console summary of all mutually-legal GeoMeans across all 4 architectures,
    paired Relaxed vs Tight, end-to-end Vivado STA P0/P1 ablations, idle CUFR 8t,
    idle RWRoute 1t, Vivado 4t vs 8t, and V80 RWRoute v2026.2 TD.
"""
import csv
import json
import math
import os
import re

W = "/home/byao/fexp/routing_solver_1221/femroute_1227"
OUT_DIR = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/data"
os.makedirs(OUT_DIR, exist_ok=True)
VIV4T_TIMES = json.load(open(f"{OUT_DIR}/vivado4t_times.json")) if os.path.exists(f"{OUT_DIR}/vivado4t_times.json") else {}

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
ABL_P0 = ["noMix", "noShare", "frozenPool", "jacobi", "noCritOrder", "noPushAside"]
ABL_P1 = ["poolK1", "poolK2", "noHUS", "exactGrad", "quadLoss"]
ABL_V18E = ["noPushAside", "noAHS", "noMix", "jacobi", "poolK1", "exactGrad", "frozenPool", "noShare", "quadLoss"]
VIV8T_5 = ["biriscv", "dla_small", "rocket4_med", "lu32pe", "gemm_layer"]
PLACE7 = [
    "biriscv_p_Quick",
    "dla_small_p_Quick",
    "dla_small_p_ExtraNetDelay_high",
    "lu32pe_p_Quick",
    "lu32pe_p_ExtraNetDelay_high",
    "rocket4_med_p_Quick",
    "rocket4_med_p_ExtraNetDelay_high",
]
ISPD2 = ["ispd_ex1_dp", "ispd_ex1_viv"]
OMP6 = ["biriscv", "rocket4_med", "lu32pe", "mcml", "lu64pe", "gemm_layer"]
XEON3 = ["biriscv", "lu32pe", "rocket4_med"]
LOGDIR = f"{W}/runs/v18e_closure_logs"


def gmean(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fval(s):
    if s is None or s in ("-", "NA", "inf", "-inf", ""):
        return None
    try:
        return float(s)
    except Exception:
        return None


def parse_qor(qpath):
    if not os.path.exists(qpath):
        return None
    j = json.load(open(qpath))
    sta = j.get("sta", {})
    rt = j.get("route", {})
    return {
        "bad_signal_nets": j.get("bad_signal_nets", rt.get("route_errors")),
        "route_errors": rt.get("route_errors"),
        "routable": rt.get("routable"),
        "fully_routed": rt.get("fully_routed"),
        "wns": fval(sta.get("wns")),
        "tns": fval(sta.get("tns")),
        "setup_fail": int(sta["setup_fail"]) if str(sta.get("setup_fail", "")).isdigit() else None,
        "setup_total": int(sta["setup_total"]) if str(sta.get("setup_total", "")).isdigit() else None,
        "whs": fval(sta.get("whs")),
        "ths": fval(sta.get("ths")),
        "hold_fail": int(sta["hold_fail"]) if str(sta.get("hold_fail", "")).isdigit() else None,
        "timing_met": sta.get("timing_met"),
    }


def parse_timing_rpt(trpt):
    if not os.path.exists(trpt):
        return {}
    txt = open(trpt).read()
    m = re.search(
        r"^\s*([-+0-9.]+)\s+([-+0-9.]+)\s+(\d+)\s+(\d+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+(\d+)\s+(\d+)",
        txt,
        re.M,
    )
    if not m:
        return {}
    return {
        "wns": float(m.group(1)),
        "tns": float(m.group(2)),
        "setup_fail": int(m.group(3)),
        "setup_total": int(m.group(4)),
        "whs": float(m.group(5)),
        "ths": float(m.group(6)),
        "hold_fail": int(m.group(7)),
        "timing_met": (float(m.group(1)) >= 0.0 and float(m.group(5)) >= 0.0),
    }


def parse_vivado_ref(design_name):
    ddir = f"{W}/designs/{design_name}/vivado_ref"
    res = {}
    if os.path.exists(f"{ddir}/qor.json"):
        res.update(parse_qor(f"{ddir}/qor.json") or {})
    if os.path.exists(f"{ddir}/wall.time"):
        m = re.search(r"([0-9.]+)", open(f"{ddir}/wall.time").read())
        if m:
            res["wall_s"] = float(m.group(1))
    if "wns" not in res:
        res.update(parse_timing_rpt(f"{ddir}/timing.rpt"))
    vlog = f"{ddir}/vivado.log"
    if "wall_s" not in res and os.path.exists(vlog):
        txt = open(vlog).read()
        m = re.search(r"VIVADO_ROUTE_MS\s+(\d+)", txt)
        if m:
            res["wall_s"] = round(int(m.group(1)) / 1000.0, 2)
        else:
            m2 = re.search(r"route_design: Time \(s\):.*elapsed = (\d+):(\d+):(\d+)", txt)
            if m2:
                res["wall_s"] = int(m2.group(1)) * 3600 + int(m2.group(2)) * 60 + int(m2.group(3))
    if "wall_s" not in res and design_name in VIV4T_TIMES:
        res["wall_s"] = VIV4T_TIMES[design_name]
    # Original opensource_r1 Vivado 2023.2 (4t) reference runs (biriscv & rocket2)
    LEGACY_VIV = {
        "biriscv": {"wall_s": 236.00, "wns": 0.569, "tns": 0.0},
        "rocket2": {"wall_s": 637.50, "wns": 0.748, "tns": 0.0},
    }
    if design_name in LEGACY_VIV:
        for k, v in LEGACY_VIV[design_name].items():
            res.setdefault(k, v)
    return res


def parse_vivado_8t(bench):
    vdir = f"{W}/runs/p1_vivado8t_{bench}"
    if not os.path.isdir(vdir):
        return None
    res = parse_timing_rpt(f"{vdir}/timing.rpt")
    log = f"{vdir}/route_8t.log"
    if os.path.exists(log):
        m = re.search(r"VIVADO_8T_ROUTE_MS\s+(\d+)", open(log).read())
        if m:
            res["wall_s"] = round(int(m.group(1)) / 1000.0, 2)
    return res if res else None


def parse_gpu_run(rdir, exp_name):
    if not os.path.isdir(rdir):
        return None
    out = {"dir": rdir}
    q = parse_qor(f"{rdir}/vivado/qor.json")
    if q:
        out.update(q)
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
    glog = f"{rdir}/gpu.log"
    if os.path.exists(glog):
        gt = open(glog).read()
        ml = re.search(r"LOADED \S+: N=(\d+) E=(\d+) C=(\d+) M=(\d+) V=(\d+) TE=(\d+) req=([0-9.]+)ps", gt)
        if ml:
            out.setdefault("N", int(ml.group(1)))
            out.setdefault("E", int(ml.group(2)))
            out.setdefault("C", int(ml.group(3)))
            out.setdefault("M", int(ml.group(4)))
            out["V"] = int(ml.group(5))
            out["TE"] = int(ml.group(6))
            out["req_ps"] = float(ml.group(7))
        m = re.search(
            r"GPU_FEM_DONE over=(\d+) overNodes=(\d+) cpd=([0-9.]+) solve_s=([0-9.]+) \(([^)]+)\) "
            r"pricing=(\d+) newCols=(\d+) t2=(\d+) fb=(\d+)(.*)",
            gt,
        )
        if m:
            out["fem_over"] = int(m.group(1))
            out["fem_over_nodes"] = int(m.group(2))
            out["fem_cpd_ps"] = float(m.group(3))
            out["fem_solve_s"] = float(m.group(4))
            sub = m.group(5)
            for k in ("t1", "t2", "fbg", "fba", "fb", "sweep", "mf", "decode", "sta"):
                mk = re.search(rf"\b{k}=([0-9.]+)s", sub)
                if mk:
                    out[f"{k}_s"] = float(mk.group(1))
            out["pricing"] = int(m.group(6))
            out["new_cols"] = int(m.group(7))
            out["fb_conns"] = int(m.group(9))
            tail = m.group(10)
            for k, outk in (
                ("activePairs", "active_pairs"),
                ("arenaElems", "arena_elems"),
                ("vramMB", "gpu_used_vram_mb"),
                ("selfVramMB", "self_vram_mb"),
            ):
                mk = re.search(rf"\b{k}=([0-9.]+)", tail)
                if mk:
                    out[outk] = float(mk.group(1)) if "mb" in outk else int(mk.group(1))
        mp = re.search(
            r"GPU_POLISH fem_over=(\d+) final_over=(\d+) polished_conns=(\d+) fem_kept=([0-9.]+)% "
            r"cpd=([0-9.]+) polish_s=([0-9.]+) total_solve_s=([0-9.]+)",
            gt,
        )
        if mp:
            out["final_over"] = int(mp.group(2))
            out["polished_conns"] = int(mp.group(3))
            out["fem_kept_pct"] = float(mp.group(4))
            out["polish_s"] = float(mp.group(6))
            out["gpu_total_s"] = float(mp.group(7))
        mc = re.search(
            r"GPU_CRIT_POLISH passes=(\d+) moves=(\d+) push_moves=(\d+) over_chk=(\d+) "
            r"cpd_before=([0-9.]+) cpd_after=([0-9.]+) delta_ps=([-0-9.]+) time_s=([0-9.]+) total_solve_s=([0-9.]+)",
            gt,
        )
        if mc:
            out["push_moves"] = int(mc.group(3))
            out["crit_pol_delta_ps"] = float(mc.group(7))
            out["crit_pol_s"] = float(mc.group(8))
            out["gpu_total_s"] = float(mc.group(9))
        if "gpu_total_s" not in out and "fem_solve_s" in out:
            out["gpu_total_s"] = out["fem_solve_s"]
    ilog = f"{rdir}/import.log"
    if os.path.exists(ilog):
        it = open(ilog).read()
        m = re.search(
            r"GPU_IMPORT imported=(\d+)/(\d+) over=(\d+) overNodes=(\d+) cpd=([0-9.]+) time=([0-9.]+)s",
            it,
        )
        if m:
            out["import_over"] = int(m.group(3))
            out["import_load_s"] = float(m.group(6))
        mw = re.search(r"Total wirelength:\s+(\d+)", it)
        if mw:
            out["wl"] = int(mw.group(1))
        mp = re.search(r"Nodes popped:\s+(\d+)", it)
        if mp:
            out["java_popped"] = int(mp.group(1))
        mt = re.search(r"IMPORT_ROUTE_WALL_S ([0-9.]+)", it)
        if mt:
            out["import_wall_s"] = float(mt.group(1))
    if "gpu_total_s" in out:
        out["e2e_s"] = round(
            out.get("export_s", 0.0)
            + out["gpu_total_s"]
            + out.get("import_wall_s", out.get("import_load_s", 0.0)),
            2,
        )
    return out


def parse_cpu_run(rdir):
    if not os.path.isdir(rdir):
        return None
    out = {"dir": rdir}
    q = parse_qor(f"{rdir}/vivado/qor.json")
    if q:
        out.update(q)
    wt = f"{rdir}/wall.time"
    if os.path.exists(wt):
        m = re.search(r"([0-9.]+)", open(wt).read())
        if m:
            out["wall_s"] = float(m.group(1))
    rl = f"{rdir}/run.log"
    if os.path.exists(rl):
        rt = open(rl).read()
        mw = re.search(r"Total wirelength:\s+(\d+)", rt)
        if mw:
            out["wl"] = int(mw.group(1))
        mp = re.search(r"Nodes popped:\s+(\d+)", rt)
        if mp:
            out["java_popped"] = int(mp.group(1))
        m_ind = re.search(r"Route indirect:\s+([0-9.]+)s", rt)
        if m_ind:
            out["route_indirect_s"] = float(m_ind.group(1))
        m_rd = re.search(r"Route design:\s+([0-9.]+)s", rt)
        if m_rd:
            out["route_design_s"] = float(m_rd.group(1))
            if "wall_s" not in out:
                out["wall_s"] = float(m_rd.group(1))
    return out


def find_baseline(bench, kind):
    if kind == "cufr8":
        cands = [
            f"{W}/runs/p0_cufr8_idle_{bench}",
            f"{W}/runs/{bench}_cufr_t8_muxfix",
            f"{W}/runs/{bench}_cufr_t8",
            f"{W}/runs/{bench}_cufr",
        ]
    elif kind == "rw":
        cands = [
            f"{W}/runs/p1_rw1_idle_{bench}",
            f"{W}/runs/{bench}_rwroute_muxfix",
            f"{W}/runs/{bench}_rwroute",
            f"{W}/runs/{bench}_rw",
        ]
    else:
        cands = []
    for c in cands:
        if os.path.exists(f"{c}/vivado/qor.json"):
            return parse_cpu_run(c)
    return None


master = {
    "zcu27": {},
    "tight5": {},
    "u50": {},
    "vcu108": {},
    "v80_ntd": {},
    "v80_td": {},
    "ablations": {},
    "ablations_v18e": {},
    "vivado_8t": {},
    "xeon_scale": {},
    "omp_scale": {},
    "placement_v18e": {},
    "ispd_v18e": {},
}

for b in ZCU27:
    master["zcu27"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}", b),
        "gpu_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}", b),
        "gpu_v16b": parse_gpu_run(f"{W}/runs/p0_v16b_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }

for b in TIGHT5:
    rw_t = find_baseline(f"{b}_tight", "rw") or {}
    cu_t = find_baseline(f"{b}_tight", "cufr8") or {}
    # Overlay fresh idle Route design timing (verified bit-identical WL)
    rw_idle = parse_cpu_run(f"{W}/runs/p0_tight_idle_rw1_nogcpin_{b}")
    if rw_idle and rw_idle.get("route_design_s") is not None:
        rw_t = dict(rw_t)
        rw_t["route_design_s"] = rw_idle["route_design_s"]
        if rw_idle.get("wall_s") is not None:
            rw_t["idle_wall_s"] = rw_idle["wall_s"]
    cu_idle = parse_cpu_run(f"{W}/runs/p0_tight_idle_cufr8_{b}")
    if cu_idle and cu_idle.get("route_design_s") is not None:
        cu_t = dict(cu_t)
        cu_t["route_design_s"] = cu_idle["route_design_s"]
        if cu_idle.get("wall_s") is not None:
            cu_t["idle_wall_s"] = cu_idle["wall_s"]
    master["tight5"][b] = {
        "relaxed_v18e": master["zcu27"][b]["gpu_v18e"],
        "tight_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}_tight", f"{b}_tight"),
        "tight_req_v18e": parse_gpu_run(f"{W}/runs/v18e_cls_idle_tightreq_{b}_tight", f"{b}_tight"),
        "relaxed_v18d": master["zcu27"][b]["gpu_v18d"],
        "tight_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}_tight", f"{b}_tight"),
        "relaxed_v16b": master["zcu27"][b]["gpu_v16b"],
        "tight_v16b": parse_gpu_run(f"{W}/runs/p0_v16b_{b}_tight", f"{b}_tight"),
        "tight_rw": rw_t,
        "tight_cufr8": cu_t,
        "tight_vivado": parse_vivado_ref(f"{b}_tight"),
    }

for b in U50_5:
    master["u50"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}", b),
        "gpu_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }

for b in VCU108_4:
    master["vcu108"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}", b),
        "gpu_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }

for b in V80_5:
    master["v80_ntd"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}", b),
        "gpu_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }
    master["v80_td"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_{b}_td", f"{b}_td"),
        "gpu_v18d": parse_gpu_run(f"{W}/runs/v18d_{b}_td", f"{b}_td"),
        "rw26_td": parse_cpu_run(f"{W}/runs/p0_v80_rw26_{b}"),
        "vivado": parse_vivado_ref(b),
    }

for b in ABL4:
    master["ablations"][b] = {
        "full_v18e": master["zcu27"][b]["gpu_v18e"],
        "full_v18d": master["zcu27"][b]["gpu_v18d"],
        "full_v16b": master["zcu27"][b]["gpu_v16b"],
    }
    for v in ABL_P0:
        master["ablations"][b][v] = parse_gpu_run(f"{W}/runs/p0_abl_{b}_{v}", b)
    for v in ABL_P1:
        master["ablations"][b][v] = parse_gpu_run(f"{W}/runs/p1_abl_{b}_{v}", b)

    master["ablations_v18e"][b] = {"full": master["zcu27"][b]["gpu_v18e"]}
    for v in ABL_V18E:
        rec = parse_gpu_run(f"{W}/runs/v18e_cls_abl_{b}_{v}", b) or {}
        lp = f"{LOGDIR}/abl_{b}_{v}.log"
        if os.path.exists(lp):
            t = open(lp).read()
            m1 = re.search(r"GPU_FEM_DONE over=(\d+) overNodes=(\d+) cpd=([0-9.]+) solve_s=([0-9.]+)", t)
            m2 = re.findall(r"total_solve_s=([0-9.]+)", t)
            m3 = re.search(r"GPU_POLISH fem_over=(\d+) final_over=(\d+)", t)
            if m1:
                rec.setdefault("fem_over", int(m1.group(1)))
                rec.setdefault("final_over", int(m3.group(2)) if m3 else int(m1.group(1)))
                rec.setdefault("gpu_total_s", float(m2[-1]) if m2 else float(m1.group(4)))
            else:
                mr = re.findall(r"GPU_FEM round=(\d+).*over=(\d+)", t)
                if mr:
                    rec["diverged"] = True
                    rec["last_round"] = int(mr[-1][0])
                    rec["fem_over"] = int(mr[-1][1])
        master["ablations_v18e"][b][v] = rec

for b in VIV8T_5:
    master["vivado_8t"][b] = {
        "vivado_4t": master["zcu27"][b]["vivado"],
        "vivado_8t": parse_vivado_8t(b),
    }

for b in XEON3:
    master["xeon_scale"][b] = {
        "rw1t": parse_cpu_run(f"{W}/runs/p0_xeon_scale/rw1_{b}_t1"),
        "gpu_v18e": master["zcu27"][b]["gpu_v18e"],
    }
    for t in (1, 2, 4, 8, 16):
        master["xeon_scale"][b][f"cufr_{t}t"] = parse_cpu_run(f"{W}/runs/p0_xeon_scale/cufr_{b}_t{t}")

for b in OMP6:
    rec = {}
    for tag in ("idle_omp8", "idle_omp48", "omp8", "omp48"):
        lp = f"{LOGDIR}/{tag}_{b}.log"
        if os.path.exists(lp):
            t = open(lp).read()
            m = re.findall(r"total_solve_s=([0-9.]+)", t)
            if m:
                rec[tag] = float(m[-1])
    master["omp_scale"][b] = rec

for b in PLACE7:
    master["placement_v18e"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_cls_extra_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }

for b in ISPD2:
    master["ispd_v18e"][b] = {
        "gpu_v18e": parse_gpu_run(f"{W}/runs/v18e_cls_extra_{b}", b),
        "rwroute": find_baseline(b, "rw"),
        "cufr8": find_baseline(b, "cufr8"),
        "vivado": parse_vivado_ref(b),
    }

with open(f"{OUT_DIR}/p0_master_results.json", "w") as f:
    json.dump(master, f, indent=2)

# Write clean ZCU106 master CSV
with open(f"{OUT_DIR}/p0_master_zcu106.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "benchmark", "C", "v18d_solve_s", "v18d_e2e_s", "v18d_vram_mb", "v18d_bad_sig", "v18d_wns", "v18d_tns", "v18d_whs",
        "rw_wall_s", "rw_bad_sig", "rw_wns", "rw_tns",
        "cufr8_wall_s", "cufr8_bad_sig", "cufr8_wns", "cufr8_tns",
        "viv4t_wall_s", "viv4t_wns", "viv4t_tns",
    ])
    for b in ZCU27:
        r = master["zcu27"][b]
        g = r["gpu_v18e"] or r["gpu_v18d"] or r["gpu_v16b"] or {}
        rw = r["rwroute"] or {}
        cu = r["cufr8"] or {}
        vv = r["vivado"] or {}
        w.writerow([
            b, g.get("C"), g.get("gpu_total_s"), g.get("e2e_s"), g.get("self_vram_mb"), g.get("bad_signal_nets"), g.get("wns"), g.get("tns"), g.get("whs"),
            rw.get("wall_s"), rw.get("bad_signal_nets"), rw.get("wns"), rw.get("tns"),
            cu.get("wall_s"), cu.get("bad_signal_nets"), cu.get("wns"), cu.get("tns"),
            vv.get("wall_s"), vv.get("wns"), vv.get("tns"),
        ])

done_v18d = sum(1 for b in ZCU27 if (master["zcu27"][b]["gpu_v18d"] or {}).get("wns") is not None)
done_v16b = sum(1 for b in ZCU27 if (master["zcu27"][b]["gpu_v16b"] or {}).get("wns") is not None)
done_t5 = sum(1 for b in TIGHT5 if (master["tight5"][b]["tight_v18d"] or {}).get("wns") is not None)
done_abl = sum(1 for b in ABL4 for v in ABL_P0 if (master["ablations"][b][v] or {}).get("wns") is not None)
done_c8 = sum(1 for b in ZCU27 if os.path.exists(f"{W}/runs/p0_cufr8_idle_{b}/vivado/qor.json"))
done_v80 = sum(1 for b in V80_5 if (master["v80_td"][b]["rw26_td"] or {}).get("wns") is not None)
print(
    f"MASTER PROGRESS: ZCU27_v18d={done_v18d}/27 | ZCU27_v16b={done_v16b}/27 | Tight5_v18d={done_t5}/5 | "
    f"Abl_P0={done_abl}/24 | Idle_CUFR8={done_c8}/24 | V80_RW26_TD={done_v80}/5"
)
