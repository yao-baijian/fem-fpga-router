#!/usr/bin/env python3
import glob, json, math, os, re, sys

W = "/home/byao/fexp/routing_solver_1221/femroute_1227"

vivado_ms = {}
ms_file = f"{W}/vivado_route_ms.txt"
if os.path.exists(ms_file):
    for line in open(ms_file):
        parts = line.strip().split()
        if len(parts) == 2:
            vivado_ms[parts[0]] = float(parts[1]) / 1000.0
vivado_ms.setdefault("biriscv", 236.0)
vivado_ms.setdefault("rocket2", 637.5)

def parse_vivado_ref(name):
    if name == "biriscv":
        return {"nets": 16560, "routed": 16560, "err": 0, "wns": 0.569, "tns": 0.0, "fail": 0, "whs": 0.015, "solve_s": vivado_ms.get(name)}
    if name == "rocket2":
        return {"nets": 106248, "routed": 106248, "err": 0, "wns": 0.748, "tns": 0.0, "fail": 0, "whs": 0.011, "solve_s": vivado_ms.get(name)}
    d = f"{W}/designs/{name}/vivado_ref"
    if not os.path.isdir(d):
        return None
    res = {"solve_s": vivado_ms.get(name)}
    tp = f"{d}/timing.rpt"
    if os.path.exists(tp):
        txt = open(tp, errors="ignore").read()
        m = re.search(r"WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+\s+.*?\n\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)", txt, re.S)
        if m:
            res["wns"] = float(m.group(1))
            res["tns"] = float(m.group(2))
            res["fail"] = int(m.group(3))
            res["whs"] = float(m.group(5))
    rp = f"{d}/route.rpt"
    if os.path.exists(rp):
        txt = open(rp, errors="ignore").read()
        m = re.search(r"# of routable nets\.*\s*:\s*(\d+)", txt)
        if m: res["nets"] = int(m.group(1))
        m = re.search(r"# of fully routed nets\.*\s*:\s*(\d+)", txt)
        if m: res["routed"] = int(m.group(1))
        m = re.search(r"# of nets with routing errors\.*\s*:\s*(\d+)", txt)
        if m: res["err"] = int(m.group(1))
    return res

def parse_run(run_dir, kind="rw"):
    q = f"{run_dir}/vivado/qor.json"
    if not os.path.exists(q):
        return None
    d = json.load(open(q))
    sta = d.get("sta", {})
    res = {
        "nets": d.get("route", {}).get("routable"),
        "routed": d.get("route", {}).get("fully_routed"),
        "err": d.get("route", {}).get("route_errors"),
        "sig_err": d.get("bad_signal_nets", 0),
        "wns": float(sta["wns"]) if sta.get("wns") not in (None, "NA") else None,
        "tns": float(sta["tns"]) if sta.get("tns") not in (None, "NA") else None,
        "fail": int(sta["setup_fail"]) if sta.get("setup_fail") not in (None, "NA") else None,
        "whs": float(sta["whs"]) if sta.get("whs") not in (None, "NA") else None,
    }
    if kind == "gpu":
        logs = glob.glob(f"{run_dir}/*_v*.log") + glob.glob(f"{run_dir}/gpu.log")
        for p in logs:
            txt = open(p, errors="ignore").read()
            m = re.search(r"solve_s=([\d.]+)", txt)
            if m: res["solve_s"] = float(m.group(1))
            m_tot = re.search(r"total_s=([\d.]+)", txt)
            if m_tot: res["total_s"] = float(m_tot.group(1))
            m2 = re.search(r"fem_kept=([\d.]+)%", txt)
            if m2:
                res["fem_kept"] = float(m2.group(1))
            else:
                m3 = re.search(r"GPU_FEM_DONE over=(\d+)", txt)
                if m3 and int(m3.group(1)) == 0:
                    res["fem_kept"] = 100.0
            m4 = re.search(r"LOADED .* C=(\d+) M=(\d+)", txt)
            if m4:
                res["conns"] = int(m4.group(1))
                res["m_nets"] = int(m4.group(2))
            m5 = re.search(r"POLISH_DONE .* fixed=(\d+).*over=(\d+)", txt)
            if m5:
                res["polish_fixed"] = int(m5.group(1))
        imp = f"{run_dir}/import.log"
        if os.path.exists(imp):
            txt = open(imp, errors="ignore").read()
            m = re.search(r"IMPORT_ROUTE_WALL_S\s+([\d.]+)", txt)
            if m: res["import_s"] = float(m.group(1))
    else:
        rl = f"{run_dir}/run.log"
        if os.path.exists(rl):
            txt = open(rl, errors="ignore").read()
            m = re.search(r"Route design:\s*([\d.]+)s", txt, re.I)
            if not m: m = re.search(r"Total runtime:\s*([\d.]+)s", txt, re.I)
            if m: res["solve_s"] = float(m.group(1))
        wt = f"{run_dir}/wall.time"
        if os.path.exists(wt):
            txt = open(wt, errors="ignore").read()
            m = re.search(r"WALL_S\s+([\d.]+)", txt)
            if m:
                res["wall_s"] = float(m.group(1))
                if "solve_s" not in res:
                    res["solve_s"] = res["wall_s"]
    return res

benches = sorted(set(
    os.path.basename(os.path.dirname(os.path.dirname(p))).rsplit("_gpu_fem_v8", 1)[0]
    for p in glob.glob(f"{W}/runs/*_gpu_fem_v8/vivado/qor.json")
))

rows = []
for b in benches:
    v = parse_vivado_ref(b) or {}
    rw = parse_run(f"{W}/runs/{b}_rwroute_muxfix", "rw") or {}
    cu = parse_run(f"{W}/runs/{b}_cufr_t8_muxfix", "rw") or {}
    g8 = parse_run(f"{W}/runs/{b}_gpu_fem_v8", "gpu") or {}
    nets = g8.get("nets") or v.get("nets") or 0
    rows.append((nets, b, v, rw, cu, g8))

rows.sort(reverse=True)
min_nets = int(sys.argv[1]) if len(sys.argv) > 1 else 0
frows = [r for r in rows if r[0] >= min_nets]

print(f"VERIFIED GPU-FEMRoute v8 BENCHMARKS (nets>={min_nets}): {len(frows)} / {len(rows)} total")
hdr = f"{'Design':<17} {'Nets':>7} {'Conns':>7} | {'Viv WNS':>8} {'Viv s':>7} | {'RW WNS':>8} {'RW s':>7} | {'CUFR WNS':>8} {'CUFR s':>7} | {'GPUv8 WNS':>9} {'GPU s':>7} {'FEM%':>7} | {'xViv':>5} {'xRW':>5} {'xCU':>5}"
print(hdr)
print("-" * len(hdr))

sp_viv, sp_rw, sp_cu = [], [], []
dw_rw, dw_cu, dw_viv = [], [], []
w_rw = t_rw = l_rw = 0
w_cu = t_cu = l_cu = 0
w_viv = t_viv = l_viv = 0

for nets, b, v, rw, cu, g8 in frows:
    def f(x, fmt="{:+.3f}"): return fmt.format(x) if x is not None else "--"
    def fs(x): return f"{x:.2f}" if x is not None else "--"
    gs = g8.get("solve_s")
    xv = (v["solve_s"] / gs) if (v.get("solve_s") and gs and gs > 0) else None
    xr = (rw["solve_s"] / gs) if (rw.get("solve_s") and gs and gs > 0) else None
    xc = (cu["solve_s"] / gs) if (cu.get("solve_s") and gs and gs > 0) else None
    if xv: sp_viv.append(xv)
    if xr: sp_rw.append(xr)
    if xc: sp_cu.append(xc)
    if g8.get("wns") is not None and rw.get("wns") is not None:
        d = g8["wns"] - rw["wns"]
        dw_rw.append(d)
        if d > 1e-4: w_rw += 1
        elif d < -1e-4: l_rw += 1
        else: t_rw += 1
    if g8.get("wns") is not None and cu.get("wns") is not None:
        d = g8["wns"] - cu["wns"]
        dw_cu.append(d)
        if d > 1e-4: w_cu += 1
        elif d < -1e-4: l_cu += 1
        else: t_cu += 1
    if g8.get("wns") is not None and v.get("wns") is not None:
        d = g8["wns"] - v["wns"]
        dw_viv.append(d)
        if d > 1e-4: w_viv += 1
        elif d < -1e-4: l_viv += 1
        else: t_viv += 1
    print(f"{b:<17} {nets:>7} {g8.get('conns',0):>7} | {f(v.get('wns')):>8} {fs(v.get('solve_s')):>7} | {f(rw.get('wns')):>8} {fs(rw.get('solve_s')):>7} | {f(cu.get('wns')):>8} {fs(cu.get('solve_s')):>7} | {f(g8.get('wns')):>9} {fs(gs):>7} {f(g8.get('fem_kept'), '{:.2f}%'):>7} | {f(xv,'{:.1f}x'):>5} {f(xr,'{:.1f}x'):>5} {f(xc,'{:.1f}x'):>5}")

def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0

print("-" * len(hdr))
print(f"GeoMean Speedup:  vs Vivado = {gmean(sp_viv):.2f}x (n={len(sp_viv)}) | vs RWRoute = {gmean(sp_rw):.2f}x (n={len(sp_rw)}) | vs CUFR(8t) = {gmean(sp_cu):.2f}x (n={len(sp_cu)})")
if dw_rw:
    print(f"WNS vs RWRoute:   W/T/L = {w_rw}/{t_rw}/{l_rw}, Mean ΔWNS = {sum(dw_rw)/len(dw_rw):+.3f} ns")
if dw_cu:
    print(f"WNS vs CUFR(8t):  W/T/L = {w_cu}/{t_cu}/{l_cu}, Mean ΔWNS = {sum(dw_cu)/len(dw_cu):+.3f} ns")
if dw_viv:
    print(f"WNS vs Vivado:    W/T/L = {w_viv}/{t_viv}/{l_viv}, Mean ΔWNS = {sum(dw_viv)/len(dw_viv):+.3f} ns")
