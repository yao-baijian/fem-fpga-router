"""Parse Vivado evaluation reports of a run directory into JSON (route status + timing summary)."""
import json, re, sys
from pathlib import Path

def route_counts(text):
    out = {}
    for key, label in (("routable", "routable nets"), ("fully_routed", "fully routed nets"),
                       ("unrouted", "nets with no routes"), ("route_errors", "nets with routing errors"),
                       ("partial", "nets with some unrouted pins")):
        m = re.search(r"# of " + label + r"[. ]+:\s*(\d+)", text)
        if m: out[key] = int(m[1])
    return out

KEYS = "wns tns setup_fail setup_total whs ths hold_fail hold_total wpws tpws pulse_fail pulse_total".split()

def timing(text):
    vals = text.split("WNS(ns)", 1)[1].splitlines()[2].split()
    r = dict(zip(KEYS, vals))
    for block in re.split(r"(?m)^Slack \(", text)[1:]:
        if not re.search(r"Path Type:\s+Setup", block):
            continue
        d = re.search(r"Data Path Delay:\s+([\d.]+)ns\s+\(logic ([\d.]+)ns.*?route ([\d.]+)ns", block, re.S)
        if d:
            r.update(setup_data_ns=float(d[1]), setup_logic_ns=float(d[2]), setup_route_ns=float(d[3]))
        break
    r["timing_met"] = "All user specified timing constraints are met." in text
    return r

def main(run):
    run = Path(run); v = run / "vivado"
    res = {"run": str(run)}
    for name, fn in (("route", "route.rpt"), ("assist_route", "assist_route.rpt")):
        if (v / fn).exists(): res[name] = route_counts((v / fn).read_text())
    for name, fn in (("sta", "timing.rpt"), ("assist_sta", "assist_timing.rpt")):
        if (v / fn).exists(): res[name] = timing((v / fn).read_text())
    if (v / "bad_nets.tsv").exists():
        res["bad_signal_nets"] = sum(1 for _ in (v / "bad_nets.tsv").open())
    log = (v / "vivado.log").read_text(errors="ignore") if (v / "vivado.log").exists() else ""
    for k in ("OPEN_MS", "EVAL_MS", "ASSIST_ROUTE_MS"):
        m = re.search(k + r" (\d+)", log)
        if m: res[k.lower()] = int(m[1])
    res["eval_done"] = "EVAL_DONE" in log
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
