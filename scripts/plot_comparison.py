#!/usr/bin/env python3
"""Generate publication-grade comparison figure for GPU-FEMRoute README."""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Exact Vivado 2023.2 verified results across all 19 non-trivial (>=1,000 nets) UltraScale+ xczu7ev benchmarks
# Columns: (name, nets, conns, gpu_wns, rw_wns, cufr_wns, viv_wns, gpu_s, rw_s, cufr_s, viv_s, fem_kept)
DATA = [
    ("lu64pe",           134899, 532439, -26.159, -36.844, -17.135, -16.285, 183.09,  821.85, 714.44, 1143.97,  99.98),
    ("rocket2",          106248, 443159,  +0.109,  -0.311,  +0.185,  +0.748,  95.71,  416.85, 229.02,  637.50,  99.98),
    ("mcml",              68283, 221218,  -7.856,  -9.198,  -6.287,  -4.927, 104.19, 1145.15, 487.97,  799.92,  99.84),
    ("lstm",              66845, 162780,  +5.478,  +5.114,  +4.506,  +5.246,  17.64,  156.52, 169.86,  161.22,  99.99),
    ("lu32pe",            66106, 271042, -19.268, -21.255, -14.632, -16.404,  66.43,  347.06, 341.76,  364.28,  99.99),
    ("rocket4_med",       63077, 241983,  +1.518,  +0.584,  +0.533,  +2.792,  46.58,  365.55, 174.43,  205.36,  99.96),
    ("stereovision2",     29551,  45700,  -0.683,  -0.683,  -0.683,  -0.683,   6.81,   58.61,  44.77,  161.37, 100.00),
    ("lu8pe",             21687,  84832, -19.300, -19.167, -14.814, -15.118,  44.58,  188.20, 154.39,  362.02,  99.95),
    ("bgm",               18288,  71861,  +0.642,  +0.525,  +0.695,  +1.755,  12.84,   65.21,  47.30,   50.44, 100.00),
    ("attention_layer",   17550,  39609,  +4.941,  +3.835,  +4.602,  +5.263,  17.84,   59.81,  34.84,   48.81,  99.98),
    ("eltwise_layer",     16970,  50775,  +5.530,  +5.404,  +5.036,  +4.922,  15.97,   56.17,  23.05,   36.73,  99.99),
    ("biriscv",           16560,  74701,  -0.336,  -0.613,  -0.681,  +0.569,  29.22,  144.23, 212.46,  236.00,  99.98),
    ("conv_layer",        16415,  36625,  +7.450,  +6.532,  +6.579,  +6.227,  10.23,   63.50,  21.32,   44.97, 100.00),
    ("softmax",           12659,  48364,  +6.337,  +5.391,  +5.613,  +5.674,  14.72,   36.06,  26.80,   36.02,  99.98),
    ("mkDelayWorker32B",   3830,  13133,  +6.392,  +5.839,  +5.906,  +5.455,   2.88,   11.04,   7.99,   20.67, 100.00),
    ("or1200",             2910,  10377,  +3.593,  +3.342,  +3.502,  +3.858,   2.12,    8.63,   7.17,   17.52, 100.00),
    ("raygentop",          1845,   5648,  +7.656,  +7.752,  +7.473,  +7.852,   2.82,    3.87,   4.20,   16.29,  99.93),
    ("mkSMAdapter4B",      1485,   5241,  +6.753,  +6.694,  +6.702,  +6.548,   1.59,    4.75,   3.83,   14.47, 100.00),
    ("sha",                1393,   4531,  +5.303,  +5.469,  +5.652,  +6.288,   5.45,   15.90,   6.26,   17.61,  99.96),
]

def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
})

fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.8), gridspec_kw={"width_ratios": [1.22, 1.15, 1.0]})
fig.patch.set_facecolor("white")

names = [d[0] for d in DATA]
nets  = np.array([d[1] for d in DATA])
conns = np.array([d[2] for d in DATA])
g_wns = np.array([d[3] for d in DATA])
r_wns = np.array([d[4] for d in DATA])
c_wns = np.array([d[5] for d in DATA])
v_wns = np.array([d[6] for d in DATA])
g_s   = np.array([d[7] for d in DATA])
r_s   = np.array([d[8] for d in DATA])
c_s   = np.array([d[9] for d in DATA])
v_s   = np.array([d[10] for d in DATA])

y = np.arange(len(DATA))[::-1]  # largest design at top

# Palette (clean Nature/Okabe-Ito)
C_VIV  = "#4C72B0"  # steel blue
C_RW   = "#2CA089"  # teal
C_CUFR = "#DD8452"  # warm coral
C_GPU  = "#C44E52"  # crimson highlight

# ------------------------------------------------------------------ Panel (a): Speedup
ax = axes[0]
sp_viv  = v_s / g_s
sp_rw   = r_s / g_s
sp_cufr = c_s / g_s

h = 0.26
ax.barh(y + h, sp_viv,  height=h, color=C_VIV,  edgecolor="white", linewidth=0.5, label=f"vs Vivado 2023.2 (GeoMean {gmean(sp_viv):.2f}×)")
ax.barh(y,     sp_rw,   height=h, color=C_RW,   edgecolor="white", linewidth=0.5, label=f"vs RWRoute 1t (GeoMean {gmean(sp_rw):.2f}×)")
ax.barh(y - h, sp_cufr, height=h, color=C_CUFR, edgecolor="white", linewidth=0.5, label=f"vs CUFR 8t HUS (GeoMean {gmean(sp_cufr):.2f}×)")
ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9, alpha=0.7)
# Subtle horizontal divider separating >=60k massive designs
ax.axhline(len(DATA) - 6.5, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8)
ax.text(24.2, len(DATA) - 6.32, "Massive >=60k nets (GeoMean: 6.43× / 6.54× / 4.48×)",
        ha="right", va="bottom", fontsize=8.0, color="#444444", style="italic")

# Annotate stereovision2's 23.7x bar cleanly
ax.set_xlim(0, 25.5)
ax.set_yticks(y)
ylabels = [f"{n} ({k/1000:.0f}k)" if k >= 10000 else f"{n} ({k/1000:.1f}k)" for n, k in zip(names, nets)]
ax.set_yticklabels(ylabels, fontsize=8.8)
ax.set_xlabel("Speedup of GPU-FEMRoute (Higher is Better)")
ax.set_title("(a) End-to-End Solve Speedup (19 Real xczu7ev Circuits)", pad=10)
ax.grid(axis="x", linestyle="--", alpha=0.3)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=8.3)

# ------------------------------------------------------------------ Panel (b): Timing ΔWNS
ax = axes[1]
dw_rw   = g_wns - r_wns
dw_cufr = g_wns - c_wns

# Clip visual bar range to [-5.5, +4.2] ns so all 19 circuits are readable, with exact text callout for clipped outliers
LO, HI = -5.5, 3.6
dw_rw_plot   = np.clip(dw_rw, LO, HI)
dw_cufr_plot = np.clip(dw_cufr, LO, HI)

h2 = 0.34
ax.barh(y + h2/2, dw_rw_plot,   height=h2, color=C_RW,   edgecolor="white", linewidth=0.5,
        label=f"GPU-FEMRoute − RWRoute (15W/1T/3L, Mean +1.04 ns)")
ax.barh(y - h2/2, dw_cufr_plot, height=h2, color=C_CUFR, edgecolor="white", linewidth=0.5,
        label=f"GPU-FEMRoute − CUFR 8t (11W/1T/7L, Med +0.09 ns)")
ax.axvline(0.0, color="#222222", linestyle="-", linewidth=1.0)
ax.axhline(len(DATA) - 6.5, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8)

# Exact labels for clipped bars + notable large-design wins
for i in range(len(DATA)):
    yi = y[i]
    if dw_rw[i] > HI:
        ax.text(HI + 0.06, yi + h2/2, f"+{dw_rw[i]:.2f} ns ▶", va="center", ha="left",
                fontsize=7.4, fontweight="bold", color="#1a6e5d")
    elif dw_rw[i] >= 0.85:
        ax.text(dw_rw[i] + 0.08, yi + h2/2, f"+{dw_rw[i]:.2f}", va="center", ha="left",
                fontsize=7.5, color="#1a6e5d", fontweight="bold")
    if dw_cufr[i] < LO:
        ax.text(LO + 0.12, yi - h2/2 - 0.02, f"◀ {dw_cufr[i]:.2f} ns", va="center", ha="left",
                fontsize=7.2, fontweight="bold", color="white")
    elif dw_cufr[i] >= 0.70:
        ax.text(dw_cufr[i] + 0.08, yi - h2/2, f"+{dw_cufr[i]:.2f}", va="center", ha="left",
                fontsize=7.5, color="#a85322", fontweight="bold")

ax.set_xlim(LO - 0.2, HI + 1.85)
ax.set_yticks(y)
ax.set_yticklabels([])
ax.set_xlabel("Vivado 2023.2 ΔWNS in ns (>0 Means GPU-FEMRoute Faster)")
ax.set_title("(b) Real Vivado 2023.2 WNS Advantage (0 Signal Errors)", pad=10)
ax.grid(axis="x", linestyle="--", alpha=0.3)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=8.0)

# ------------------------------------------------------------------ Panel (c): Scaling Log-Log
ax = axes[2]
order = np.argsort(conns)
cx = conns[order] / 1000.0  # in k connections

def plot_series(times, color, marker, label, lw=1.8, ms=6.0, z=3):
    ty = times[order]
    ax.scatter(cx, ty, color=color, marker=marker, s=ms**2, alpha=0.88, edgecolor="white", linewidth=0.5, zorder=z, label=label)
    # Power-law trend line in log-log space
    coef = np.polyfit(np.log10(cx), np.log10(ty), 1)
    xs = np.logspace(np.log10(cx.min()), np.log10(cx.max()), 100)
    ys = 10 ** (coef[0] * np.log10(xs) + coef[1])
    ax.plot(xs, ys, color=color, linewidth=lw, alpha=0.75, linestyle="--", zorder=z - 1)

plot_series(v_s, C_VIV,  "s", "Vivado 2023.2 Native", ms=5.8, z=3)
plot_series(r_s, C_RW,   "^", "RWRoute (1t CPU)",     ms=6.2, z=4)
plot_series(c_s, C_CUFR, "D", "CUFR (8t HUS CPU)",    ms=5.6, z=5)
plot_series(g_s, C_GPU,  "o", "GPU-FEMRoute (RTX 4090 D)", lw=2.3, ms=7.0, z=6)

# Annotate key large designs on GPU-FEMRoute curve (placed cleanly in open white space below the curve)
for tag, dx, dy in [("lu64pe\n(183s vs 1144s)", -5, -30), ("rocket2\n(96s vs 638s)", 6, -24), ("rocket4_med\n(47s vs 366s)", 8, -24), ("lstm\n(18s vs 170s)", 6, -22)]:
    k = tag.split("\n")[0]
    idx = names.index(k)
    ax.annotate(tag, xy=(conns[idx]/1000.0, g_s[idx]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=7.4, color="#8b1e24", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8b1e24", lw=0.75, alpha=0.75))

ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}k" if v >= 1 else f"{v:g}k"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}s" if v >= 1 else f"{v:g}s"))
ax.set_xlim(3.5, 1600)
ax.set_ylim(1.0, 2000)
ax.set_xlabel("Routed Connections (k, log scale)")
ax.set_ylabel("Router Solve Time (s, log scale)")
ax.set_title("(c) Runtime Scaling vs Circuit Size", pad=10)
ax.grid(True, which="major", linestyle="--", alpha=0.35)
ax.grid(True, which="minor", linestyle=":", alpha=0.18)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=8.3)

fig.suptitle(
    "GPU-FEMRoute vs Vivado 2023.2, RWRoute, and CUFR (8t HUS) on 19 Real Xilinx UltraScale+ (xczu7ev) Benchmarks\n"
    "100% Routed · 0 Signal Route Errors · 0 Vivado Assist · 99.84%–100.00% FEM-Kept",
    fontsize=12.8, fontweight="bold", y=0.99
)
plt.tight_layout(rect=[0, 0, 1, 0.93])

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "router_comparison.png")
plt.savefig(out_path, dpi=220, bbox_inches="tight")
print(f"SAVED {out_path}")
