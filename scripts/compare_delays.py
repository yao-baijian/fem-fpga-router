"""Compare RapidWright model interconnect delays with Vivado get_net_delays on the same routing.

usage: compare_delays.py <model.tsv> <vivado delays.tsv>
model.tsv : net  SITE/PIN  delay_ps  sinkINTnode
vivado    : net  cellpin  sitepin(s)  slow_max  fast_max
"""
import sys, statistics as st
from collections import defaultdict

model = {}
for line in open(sys.argv[1]):
    net, sp, d, node = line.rstrip("\n").split("\t")
    model[(net, sp)] = float(d)

viv = {}
for line in open(sys.argv[2]):
    f = line.rstrip("\n").split("\t")
    if len(f) < 5 or not f[2]:
        continue
    net, cp, sps, slow = f[0], f[1], f[2].split(), f[3]
    try:
        slow = float(slow)
    except ValueError:
        continue
    for sp in sps:
        viv[(net, sp)] = max(viv.get((net, sp), 0.0), slow)

pairs = [(model[k], viv[k]) for k in model if k in viv]
print("model", len(model), "vivado", len(viv), "matched", len(pairs))
if not pairs:
    sys.exit()
ratio = [v / m for m, v in pairs if m > 20]
err = [v - m for m, v in pairs]
print("vivado/model ratio median %.3f mean %.3f p10 %.3f p90 %.3f" % (
    st.median(ratio), st.mean(ratio), sorted(ratio)[len(ratio) // 10], sorted(ratio)[9 * len(ratio) // 10]))
print("vivado-model (ps) median %.1f mean %.1f p90 %.1f max %.1f" % (
    st.median(err), st.mean(err), sorted(err)[9 * len(err) // 10], max(err)))
# least squares v = a*m + b
n = len(pairs); sx = sum(m for m, _ in pairs); sy = sum(v for _, v in pairs)
sxx = sum(m * m for m, _ in pairs); sxy = sum(m * v for m, v in pairs)
a = (n * sxy - sx * sy) / (n * sxx - sx * sx); b = (sy - a * sx) / n
res = [v - (a * m + b) for m, v in pairs]
print("fit vivado = %.3f*model + %.1f ; residual rms %.1f ps; corr of raw %.3f" % (
    a, b, (sum(r * r for r in res) / n) ** 0.5,
    (n * sxy - sx * sy) / (((n * sxx - sx * sx) * (n * sum(v * v for _, v in pairs) - sy * sy)) ** 0.5)))
# binned by model delay
bins = defaultdict(list)
for m, v in pairs:
    bins[int(m // 200) * 200].append(v / max(m, 1))
for k in sorted(bins)[:12]:
    print("model %4d-%4d ps: n=%6d vivado/model median %.3f" % (k, k + 199, len(bins[k]), st.median(bins[k])))
