#!/usr/bin/env python3
"""Generate publication-grade 4-panel comparison figure for GPU-FEMRoute across 26 real ZCU106 circuits.
Swiss-aligned 2x2 grid, harmonized bar weights, restrained Nature/NMI editorial palette.
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch

# Exact Vivado 2023.2 verified results across all 26 non-trivial (>=1,000 nets) UltraScale+ xczu7ev circuits
# Columns: (name, nets, conns, gpu_wns, rw_wns, cufr_wns, viv_wns, gpu_s, rw_s, cufr_s, viv_s, fem_kept)
DATA = [
    ("gemm_layer",       286787, 1044038,  +2.600,  +0.540,  +2.357,  +1.413, 136.11, 4874.37, 1617.45,  596.34,  99.99),
    ("clstm_med",        183483,  296997,  +5.264,  +4.916,  +4.274,  +3.940,  29.80,  450.01,  285.46,  369.80, 100.00),
    ("tpu_large_ws",     162409,  520898,  +1.643,  +1.868,  +1.971,  +2.053,  46.40,  482.70,  305.69,  280.89,  99.99),
    ("lu64pe",           134899,  532439, -26.159, -36.844, -17.135, -16.285, 183.09,  821.85,  714.44, 1143.97,  99.98),
    ("rocket2",          106248,  443159,  +0.109,  -0.311,  +0.185,  +0.748,  95.71,  416.85,  229.02,  637.50,  99.98),
    ("clstm_small",       96549,  155891,  +5.494,  +4.441,  +5.200,  +4.793,  12.00,  178.88,   96.53,  191.02,  99.99),
    ("rocket8_small",     88788,  344357,  -0.040,  -2.647,  -0.756,  +1.344,  87.35, 2710.59, 1046.04,  290.68,  99.82),
    ("dla_small",         82180,  172728,  +6.811,  +6.747,  +6.391,  +6.065,  13.97,  248.34,  170.65,  178.45,  99.99),
    ("mcml",              68283,  221218,  -7.856,  -9.198,  -6.287,  -4.927, 104.19, 1145.15,  487.97,  799.92,  99.84),
    ("lstm",              66845,  162780,  +5.478,  +5.114,  +4.506,  +5.246,  17.64,  156.52,  169.86,  161.22,  99.99),
    ("lu32pe",            66106,  271042, -19.268, -21.255, -14.632, -16.404,  66.43,  347.06,  341.76,  364.28,  99.99),
    ("rocket4_med",       63077,  241983,  +1.518,  +0.584,  +0.533,  +2.792,  46.58,  365.55,  174.43,  205.36,  99.96),
    ("stereovision2",     29551,   45700,  -0.683,  -0.683,  -0.683,  -0.683,   6.81,   58.61,   44.77,  161.37, 100.00),
    ("lu8pe",             21687,   84832, -19.300, -19.167, -14.814, -15.118,  44.58,  188.20,  154.39,  362.02,  99.95),
    ("bgm",               18288,   71861,  +0.642,  +0.525,  +0.695,  +1.755,  12.84,   65.21,   47.30,   50.44, 100.00),
    ("attention_layer",   17550,   39609,  +4.941,  +3.835,  +4.602,  +5.263,  17.84,   59.81,   34.84,   48.81,  99.98),
    ("eltwise_layer",     16970,   50775,  +5.530,  +5.404,  +5.036,  +4.922,  15.97,   56.17,   23.05,   36.73,  99.99),
    ("biriscv",           16560,   74701,  -0.336,  -0.613,  -0.681,  +0.569,  29.22,  144.23,  212.46,  236.00,  99.98),
    ("conv_layer",        16415,   36625,  +7.450,  +6.532,  +6.579,  +6.227,  10.23,   63.50,   21.32,   44.97, 100.00),
    ("softmax",           12659,   48364,  +6.337,  +5.391,  +5.613,  +5.674,  14.72,   36.06,   26.80,   36.02,  99.98),
    ("spmv",              12464,   37771,  +6.225,  +5.931,  +6.124,  +6.118,   5.45,   40.24,   23.81,   33.01,  99.97),
    ("mkDelayWorker32B",   3830,   13133,  +6.392,  +5.839,  +5.906,  +5.455,   2.88,   11.04,    7.99,   20.67, 100.00),
    ("or1200",             2910,   10377,  +3.593,  +3.342,  +3.502,  +3.858,   2.12,    8.63,    7.17,   17.52, 100.00),
    ("raygentop",          1845,    5648,  +7.656,  +7.752,  +7.473,  +7.852,   2.82,    3.87,    4.20,   16.29,  99.93),
    ("mkSMAdapter4B",      1485,    5241,  +6.753,  +6.694,  +6.702,  +6.548,   1.59,    4.75,    3.83,   14.47, 100.00),
    ("sha",                1393,    4531,  +5.303,  +5.469,  +5.652,  +6.288,   5.45,   15.90,    6.26,   17.61,  99.96),
]

def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "text.color": "#1E293B",
})

# Restrained Nature/NMI editorial palette
C_VIV    = "#2B4C7E"   # deep Nordic navy (Vivado)
C_VIV_L  = "#8FA6C7"   # soft slate tint
C_RW     = "#4A8B8C"   # muted slate teal (RWRoute)
C_RW_L   = "#9AC2C2"   # soft teal tint
C_CUFR   = "#C68B49"   # restrained warm ochre (CUFR 8t)
C_CUFR_L = "#E1BE95"   # soft sand tint
C_GPU    = "#B23A48"   # deep editorial burgundy (GPU-FEMRoute hero)
C_ROW    = "#F7F8FA"   # barely-there cool mist zebra stripe
C_GRID   = "#E2E8F0"   # hairline grid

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

N = len(DATA)
N_MASS = 12
y = np.arange(N)[::-1]

fig = plt.figure(figsize=(13.6, 10.6), dpi=300)
fig.patch.set_facecolor("white")

gs = GridSpec(2, 2, figure=fig, height_ratios=[1.88, 0.85], width_ratios=[1.18, 0.82],
              hspace=0.28, wspace=0.17)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

def add_panel_header(ax, letter, title, y_title=1.062, x_letter=-0.205):
    ax.text(x_letter, y_title, letter, transform=ax.transAxes,
            fontsize=12.5, fontweight="bold", va="bottom", ha="left", color="#0F172A")
    ax.text(0.0, y_title, title, transform=ax.transAxes,
            fontsize=9.8, fontweight="medium", va="bottom", ha="left", color="#1E293B")

def draw_row_stripes(ax):
    for i in range(N):
        if i % 2 == 1:
            ax.axhspan(y[i] - 0.5, y[i] + 0.5, color=C_ROW, zorder=0, lw=0)
    ax.axhline(N - N_MASS - 0.5, color="#94A3B8", linestyle=(0, (3, 2.5)), linewidth=0.85, zorder=2)

# ------------------------------------------------------------------ Panel a: Per-Circuit Speedup (26 circuits)
sp_viv  = v_s / g_s
sp_rw   = r_s / g_s
sp_cufr = c_s / g_s

CAP_A = 18.0
draw_row_stripes(ax_a)
h = 0.275
ax_a.barh(y + h, np.minimum(sp_viv,  CAP_A), height=h, color=C_VIV,  edgecolor="white", linewidth=0.45,
          zorder=3, label=f"vs. Vivado 2023.2  (GM {gmean(sp_viv):.2f}×)")
ax_a.barh(y,     np.minimum(sp_rw,   CAP_A), height=h, color=C_RW,   edgecolor="white", linewidth=0.45,
          zorder=3, label=f"vs. RWRoute 1t  (GM {gmean(sp_rw):.2f}×)")
ax_a.barh(y - h, np.minimum(sp_cufr, CAP_A), height=h, color=C_CUFR, edgecolor="white", linewidth=0.45,
          zorder=3, label=f"vs. CUFR 8t  (GM {gmean(sp_cufr):.2f}×)")

# Diagonal axis-break callouts for >18x outliers (gemm_layer 35.8x, rocket8_small 31.0x, stereovision2 23.7x)
for i in range(N):
    for val, dy_b, col in [(sp_viv[i], +h, C_VIV), (sp_rw[i], 0.0, C_RW), (sp_cufr[i], -h, C_CUFR)]:
        if val > CAP_A:
            yb = y[i] + dy_b
            ax_a.plot([CAP_A - 0.55, CAP_A - 0.25], [yb - 0.14, yb + 0.14], color="white", lw=1.9, zorder=5)
            ax_a.plot([CAP_A - 0.85, CAP_A - 0.55], [yb - 0.14, yb + 0.14], color="white", lw=1.9, zorder=5)
            ax_a.text(CAP_A + 0.22, yb, f"{val:.1f}×", va="center", ha="left",
                      fontsize=7.3, fontweight="bold", color=col, zorder=5)

ax_a.axvline(1.0, color="#64748B", linestyle="--", linewidth=0.75, alpha=0.85, zorder=2)
ax_a.text(19.6, N - N_MASS - 0.22, f"Massive tier (≥60k nets, n = {N_MASS})", ha="right", va="bottom",
          fontsize=7.3, style="italic", color="#64748B")
ax_a.set_xlim(0, 19.9)
ax_a.set_ylim(-0.65, N - 0.35)
ax_a.set_xticks([0, 1, 4, 8, 12, 16, 18])
ax_a.set_xticklabels(["0", "1×", "4×", "8×", "12×", "16×", "18×"])
ax_a.set_yticks(y)
ylabels = []
for n, k in zip(names, nets):
    tag = "†" if n in ("gemm_layer", "rocket8_small") else ""
    sz = f"{k/1000:.0f}k" if k >= 10000 else f"{k/1000:.1f}k"
    ylabels.append(f"{n}{tag}  ({sz})")
ax_a.set_yticklabels(ylabels, fontsize=7.6)
ax_a.set_xlabel("End-to-End Solve Speedup of GPU-FEMRoute (×)   [† RWRoute & CUFR 8t failed legality]")
ax_a.grid(axis="x", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_a.legend(loc="lower left", bbox_to_anchor=(-0.015, 1.004), ncol=3, frameon=False,
            fontsize=7.5, handlelength=1.05, handletextpad=0.38, columnspacing=1.0)
add_panel_header(ax_a, "a", "Per-Circuit End-to-End Speedup (26 Real UltraScale+ xczu7ev Circuits)",
                 y_title=1.062, x_letter=-0.215)

# ------------------------------------------------------------------ Panel b: Diverging Bars Timing ΔWNS
dw_rw   = g_wns - r_wns
dw_cufr = g_wns - c_wns
LO, HI = -4.8, 3.0

draw_row_stripes(ax_b)
ax_b.axvline(0.0, color="#334155", linestyle="-", linewidth=0.85, zorder=4)

h2 = 0.37
rw_clip   = np.clip(dw_rw,   LO, HI)
cufr_clip = np.clip(dw_cufr, LO, HI)

ax_b.barh(y + h2/2, rw_clip,   height=h2, color=C_RW,   edgecolor="white", linewidth=0.45, zorder=3,
          label="vs. RWRoute (21W/1T/4L, +1.00 ns)")
ax_b.barh(y - h2/2, cufr_clip, height=h2, color=C_CUFR, edgecolor="white", linewidth=0.45, zorder=3,
          label="vs. CUFR 8t (17W/1T/8L, med +0.21 ns)")

for i in range(N):
    yi = y[i]
    if dw_rw[i] > HI:
        ax_b.plot([HI - 0.22, HI - 0.08], [yi + h2/2 - 0.16, yi + h2/2 + 0.16], color="white", lw=1.9, zorder=5)
        ax_b.plot([HI - 0.38, HI - 0.24], [yi + h2/2 - 0.16, yi + h2/2 + 0.16], color="white", lw=1.9, zorder=5)
        ax_b.text(HI + 0.12, yi + h2/2, f"+{dw_rw[i]:.2f} ns", va="center", ha="left",
                  fontsize=7.0, fontweight="bold", color="#2B5E5F", zorder=5)
    elif dw_rw[i] >= 1.05:
        ax_b.text(dw_rw[i] + 0.12, yi + h2/2, f"+{dw_rw[i]:.2f}", va="center", ha="left",
                  fontsize=6.7, color="#2B5E5F", fontweight="medium", zorder=5)

    if dw_cufr[i] < LO:
        ax_b.plot([LO + 0.18, LO + 0.06], [yi - h2/2 - 0.16, yi - h2/2 + 0.16], color="white", lw=1.9, zorder=5)
        ax_b.plot([LO + 0.34, LO + 0.22], [yi - h2/2 - 0.16, yi - h2/2 + 0.16], color="white", lw=1.9, zorder=5)
        ax_b.text(LO + 0.52, yi - h2 * 0.56, f"{dw_cufr[i]:.2f} ns", va="center", ha="left",
                  fontsize=6.9, fontweight="bold", color="white", zorder=5)
    elif dw_cufr[i] >= 0.90:
        ax_b.text(dw_cufr[i] + 0.12, yi - h2/2, f"+{dw_cufr[i]:.2f}", va="center", ha="left",
                  fontsize=6.7, color="#8F5B23", fontweight="medium", zorder=5)

ax_b.text(HI + 1.68, -0.35, "Faster timing →", ha="right", va="bottom",
          fontsize=7.1, style="italic", color="#475569")
ax_b.set_xlim(LO - 0.35, HI + 1.78)
ax_b.set_ylim(-0.65, N - 0.35)
ax_b.set_xticks([-4, -2, 0, 2, 4])
ax_b.set_yticks(y)
ax_b.set_yticklabels([])
ax_b.set_xlabel(r"Vivado 2023.2 $\Delta\mathrm{WNS}$ (ns)")
ax_b.grid(axis="x", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_b.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.004), ncol=2, frameon=False,
            fontsize=6.8, handlelength=1.0, handletextpad=0.32, columnspacing=0.55)
add_panel_header(ax_b, "b", "Vivado 2023.2 Timing Advantage (0 Signal Errors)",
                 y_title=1.062, x_letter=-0.095)

# ------------------------------------------------------------------ Panel c: Log-Log Scaling (up to 1.04M connections!)
order = np.argsort(conns)
cx = conns[order] / 1000.0
xs_fit = np.logspace(np.log10(cx.min()), np.log10(cx.max()), 120)

fits = {}
def plot_scaling(times, color, marker, name_lbl, lw=1.6, ms=4.8, z=3, ls="--"):
    ty = times[order]
    coef = np.polyfit(np.log10(cx), np.log10(ty), 1)
    ys_fit = 10 ** (coef[0] * np.log10(xs_fit) + coef[1])
    fits[name_lbl] = ys_fit
    ax_c.scatter(cx, ty, color=color, marker=marker, s=ms**2, alpha=0.88,
                 edgecolor="white", linewidth=0.5, zorder=z + 1,
                 label=f"{name_lbl}  ($\\propto C^{{{coef[0]:.2f}}}$)")
    ax_c.plot(xs_fit, ys_fit, color=color, linewidth=lw, linestyle=ls, alpha=0.85, zorder=z)

plot_scaling(v_s, C_VIV,  "s", "Vivado 2023.2 Native",    ms=4.6, z=3)
plot_scaling(r_s, C_RW,   "^", "RWRoute (1t CPU)",        ms=5.1, z=4)
plot_scaling(c_s, C_CUFR, "D", "CUFR (8t HUS CPU)",       ms=4.5, z=5)
plot_scaling(g_s, C_GPU,  "o", "GPU-FEMRoute (RTX 4090)", lw=2.1, ms=6.0, z=6, ls="-")

ax_c.fill_between(xs_fit, fits["GPU-FEMRoute (RTX 4090)"], fits["RWRoute (1t CPU)"],
                  color="#94A3B8", alpha=0.10, zorder=1)

callouts = [
    ("gemm_layer",    "gemm_layer (1.04M)\n136 s vs. 4,874 s", (10, -4),  "left",   "center"),
    ("lu64pe",        "lu64pe (532k)\n183 s vs. 1,144 s",      (-34, 46), "right",  "bottom"),
    ("rocket8_small", "rocket8 (8-Core)\n87 s vs. 2,711 s",    (10, -24), "left",   "top"),
    ("clstm_med",     "clstm_med\n30 s vs. 450 s",             (-8, -22), "center", "top"),
]
for k, txt, (dx, dy), ha, va in callouts:
    idx = names.index(k)
    ax_c.annotate(txt, xy=(conns[idx] / 1000.0, g_s[idx]),
                  xytext=(dx, dy), textcoords="offset points",
                  fontsize=6.9, color="#7F1D1D", fontweight="medium",
                  ha=ha, va=va,
                  arrowprops=dict(arrowstyle="-|>", color=C_GPU, lw=0.7, alpha=0.75, shrinkA=0, shrinkB=3.5))

ax_c.set_xscale("log")
ax_c.set_yscale("log")
ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}k" if v < 1000 else f"{v/1000:g}M"))
ax_c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} s" if v >= 1 else f"{v:g} s"))
ax_c.set_xlim(3.5, 4200)
ax_c.set_ylim(0.85, 8500)
ax_c.set_xlabel("Routed Connections (log scale, up to 1.04M)")
ax_c.set_ylabel("Solve Time (s, log scale)")
ax_c.grid(True, which="major", linestyle="-", color=C_GRID, linewidth=0.55, zorder=0)
ax_c.grid(True, which="minor", linestyle=":", color="#F1F5F9", linewidth=0.5, zorder=0)
ax_c.legend(loc="upper left", frameon=False, fontsize=7.4, handletextpad=0.45, borderpad=0.25)
add_panel_header(ax_c, "c", "Runtime Scaling vs. Circuit Size (4.5k to 1.04M Connections)",
                 y_title=1.095, x_letter=-0.215)

# ------------------------------------------------------------------ Panel d: Harmonized Slim Paired GeoMean Bars
gm_all = [gmean(sp_viv), gmean(sp_rw), gmean(sp_cufr)]
gm_big = [gmean(sp_viv[:N_MASS]), gmean(sp_rw[:N_MASS]), gmean(sp_cufr[:N_MASS])]

x_pos = np.arange(3)
w = 0.135
gap = 0.035
b1 = ax_d.bar(x_pos - (w + gap)/2, gm_all, width=w, color=[C_VIV_L, C_RW_L, C_CUFR_L],
              edgecolor="white", linewidth=0.8, zorder=3)
b2 = ax_d.bar(x_pos + (w + gap)/2, gm_big, width=w, color=[C_VIV,   C_RW,   C_CUFR],
              edgecolor="white", linewidth=0.8, zorder=3)

for bar, val in zip(b1, gm_all):
    ax_d.text(bar.get_x() + bar.get_width()/2 - 0.02, val + 0.22, f"{val:.2f}×",
              ha="center", va="bottom", fontsize=7.5, color="#475569", fontweight="medium")
for bar, val in zip(b2, gm_big):
    ax_d.text(bar.get_x() + bar.get_width()/2 + 0.02, val + 0.22, f"{val:.2f}×",
              ha="center", va="bottom", fontsize=8.0, color="#0F172A", fontweight="bold")

ax_d.axhline(1.0, color="#64748B", linestyle="--", linewidth=0.75, alpha=0.8, zorder=2)
ax_d.set_xlim(-0.56, 2.56)
ax_d.set_xticks(x_pos)
ax_d.set_xticklabels(["vs. Vivado 2023.2\n(Commercial)", "vs. RWRoute\n(1t Open-Source)", "vs. CUFR HUS\n(8t Parallel)"], fontsize=7.9)
ax_d.set_ylabel("Geometric-Mean Speedup (×)")
ax_d.set_ylim(0, 12.8)
ax_d.set_yticks([0, 1, 3, 6, 9, 12])
ax_d.set_yticklabels(["0", "1×", "3×", "6×", "9×", "12×"])
ax_d.grid(axis="y", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)

leg_handles = [
    Patch(facecolor="#94A3B8", edgecolor="white", label="All 26 circuits (≥1k nets)"),
    Patch(facecolor="#334155", edgecolor="white", label="Massive (n = 12, ≥60k nets)"),
]
ax_d.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(-0.02, 1.005),
            ncol=2, frameon=False, fontsize=7.3, handlelength=1.05, handletextpad=0.38, columnspacing=0.85)
add_panel_header(ax_d, "d", "Aggregate Speedup Scaling by Design Size",
                 y_title=1.095, x_letter=-0.095)

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
os.makedirs(out_dir, exist_ok=True)
png_path = os.path.join(out_dir, "router_comparison.png")
pdf_path = os.path.join(out_dir, "router_comparison.pdf")
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
print(f"SAVED {png_path} and {pdf_path}")
