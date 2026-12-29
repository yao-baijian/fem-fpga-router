#!/usr/bin/env python3
"""Generate standardized publication-grade Figures 2 & 3 for GPU-FEMRoute (ICCAD 2027).
Reads directly from single-source-of-truth docs/data/p0_master_results.json (unified v18e binary).
Strict visual unity rules across ALL figures (Figs. 1-4):
  - Fixed width 10.5 in (identical 1:1 printed font scale in 7.0 in ACM \textwidth)
  - Linux Libertine O serif + STIX math (matching ACM acmart body font 1:1)
  - Bare (a), (b) centered directly beneath each subplot (no titles inside images; titles in LaTeX caption)
  - Legends cleanly inside plot regions with zero overlap and zero hollow whitespace
  - Consistent bar thickness with crisp white edges (edgecolor='white', lw=0.85-0.9)
  - Never draw speedup or dWNS bars for illegal/failed open-source runs (gemm†, rocket4_f†, rocket8†)
"""
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = "/home/byao/Desktop/fem_rev/fem-fpga-router"
MASTER = json.load(open(f"{ROOT}/docs/data/p0_master_results.json"))

ORDER = [
    "gemm_layer", "rocket4_full", "clstm_med", "tpu_large_ws", "lu64pe", "rocket2",
    "clstm_small", "rocket8_small", "dla_small", "mcml", "lstm", "lu32pe", "rocket4_med",
    "stereovision2", "lu8pe", "bgm", "attention_layer", "eltwise_layer", "biriscv",
    "conv_layer", "softmax", "spmv", "mkDelayWorker32B", "or1200", "raygentop",
    "mkSMAdapter4B", "sha",
]

SHORT = {
    "gemm_layer": "gemm†", "rocket4_full": "rkt4_f†", "clstm_med": "clstm_m",
    "tpu_large_ws": "tpu_lg", "lu64pe": "lu64pe", "rocket2": "rocket2",
    "clstm_small": "clstm_s", "rocket8_small": "rocket8†", "dla_small": "dla_s",
    "mcml": "mcml", "lstm": "lstm", "lu32pe": "lu32pe", "rocket4_med": "rocket4",
    "stereovision2": "stereo2", "lu8pe": "lu8pe", "bgm": "bgm",
    "attention_layer": "attn", "eltwise_layer": "eltwise", "biriscv": "biriscv",
    "conv_layer": "conv", "softmax": "softmax", "spmv": "spmv",
    "mkDelayWorker32B": "mkDelay", "or1200": "or1200", "raygentop": "raygen",
    "mkSMAdapter4B": "mkSMA", "sha": "sha",
}


def gmean(xs):
    xs = [float(x) for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# Extract arrays directly from master JSON (v18e unified)
names, xlabels = [], []
conns, g_wns, r_wns, c_wns = [], [], [], []
g_s, r_s, c_s, v_s, legal = [], [], [], [], []

for b in ORDER:
    rec = MASTER["zcu27"][b]
    g = rec["gpu_v18e"]
    rw = rec["rwroute"] or {}
    c8 = rec["cufr8"] or {}
    vv = rec["vivado"] or {}
    ok_open = (rw.get("bad_signal_nets") == 0) and (c8.get("bad_signal_nets") == 0)
    names.append(b)
    xlabels.append(SHORT[b])
    conns.append(g["C"])
    g_wns.append(g["wns"])
    r_wns.append(rw.get("wns", 0.0) if ok_open else 0.0)
    c_wns.append(c8.get("wns", 0.0) if ok_open else 0.0)
    g_s.append(g["gpu_total_s"])
    r_s.append(rw.get("wall_s", 1.0) if ok_open else 1.0)
    c_s.append(c8.get("wall_s", 1.0) if ok_open else 1.0)
    v_s.append(vv["wall_s"])
    legal.append(ok_open)

conns = np.array(conns, dtype=float)
g_wns = np.array(g_wns, dtype=float)
r_wns = np.array(r_wns, dtype=float)
c_wns = np.array(c_wns, dtype=float)
g_s = np.array(g_s, dtype=float)
r_s = np.array(r_s, dtype=float)
c_s = np.array(c_s, dtype=float)
v_s = np.array(v_s, dtype=float)
legal = np.array(legal, dtype=bool)

sp_viv = v_s / g_s
sp_rw = r_s / g_s
sp_cufr = c_s / g_s
dw_rw = g_wns - r_wns
dw_cufr = g_wns - c_wns

# Tight-clock GeoMeans directly from master JSON
t5_viv, t5_rw, t5_c8 = [], [], []
for b, tr in MASTER["tight5"].items():
    tg = tr["tight_v18e"]["gpu_total_s"]
    t5_viv.append(tr["tight_vivado"]["wall_s"] / tg)
    t5_rw.append(tr["tight_rw"]["wall_s"] / tg)
    t5_c8.append(tr["tight_cufr8"]["wall_s"] / tg)

# STRICT UNIFIED TYPOGRAPHY (Linux Libertine O matching ACM acmart body font 1:1!)
F_SUB = 12.0
F_LBL = 11.0
F_TICK = 9.8
F_LEG = 9.5
F_ANN = 8.4

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": F_TICK,
    "axes.labelsize": F_LBL,
    "xtick.labelsize": F_TICK,
    "ytick.labelsize": F_TICK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
})

C_PETROL = "#1B4D5C"
C_TEAL = "#4C8E9A"
C_AMBER = "#D4822A"
C_SLATE = "#64748B"
C_GRID = "#E2E8F0"
C_TINT = "#F7F9FA"

N = len(ORDER)
N_MASS = 13
x = np.arange(N)
mass_mask = np.arange(N) < N_MASS
leg_all = legal
leg_mass = legal & mass_mask

out_dir = f"{ROOT}/docs/figures"
os.makedirs(out_dir, exist_ok=True)

# =========================================================================
# FIGURE 2: 2x1 Per-Circuit Speedup (a) & Timing ΔWNS (b), width = 10.5 in
# =========================================================================
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10.5, 4.40), dpi=300,
    gridspec_kw={"height_ratios": [1.05, 1.05], "hspace": 0.36},
)
fig.patch.set_facecolor("white")

for ax in (ax1, ax2):
    ax.axvspan(-0.55, N_MASS - 0.5, color=C_TINT, zorder=0, lw=0)
    ax.axvline(N_MASS - 0.5, color="#94A3B8", linestyle=(0, (3, 2.5)), linewidth=0.85, zorder=2)
    ax.grid(axis="y", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
    ax.set_xlim(-0.60, N - 0.40)

CAP = 18.0
w1 = 0.285
sp_rw_plot = np.where(legal, np.minimum(sp_rw, CAP), 0.0)
sp_cufr_plot = np.where(legal, np.minimum(sp_cufr, CAP), 0.0)
ax1.bar(x - w1, np.minimum(sp_viv, CAP), width=w1, color=C_PETROL, edgecolor="white", linewidth=0.85,
        zorder=3, label=f"vs. Vivado 2023.2 (GM {gmean(sp_viv):.2f}×, n=27)")
ax1.bar(x, sp_rw_plot, width=w1, color=C_TEAL, edgecolor="white", linewidth=0.85,
        zorder=3, label=f"vs. RWRoute 1t (GM {gmean(sp_rw[leg_all]):.2f}×, n=24)")
ax1.bar(x + w1, sp_cufr_plot, width=w1, color=C_AMBER, edgecolor="white", linewidth=0.85,
        zorder=3, label=f"vs. CUFR 8t (GM {gmean(sp_cufr[leg_all]):.2f}×, n=24)")

for i in range(N):
    if not legal[i]:
        ax1.text(x[i] + 0.5 * w1, 0.55, "fail", ha="center", va="bottom",
                 fontsize=F_ANN - 1.1, style="italic", color="#64748B", zorder=6)
    clipped = []
    for val, dx_b, col, ok in [
        (sp_viv[i], -w1, C_PETROL, True),
        (sp_rw[i], 0.0, C_TEAL, legal[i]),
        (sp_cufr[i], +w1, C_AMBER, legal[i]),
    ]:
        if ok and val > CAP:
            xb = x[i] + dx_b
            ax1.plot([xb - 0.13, xb + 0.13], [CAP - 1.25, CAP - 0.70], color="white", lw=1.7, zorder=5)
            ax1.plot([xb - 0.13, xb + 0.13], [CAP - 0.70, CAP - 0.15], color="white", lw=1.7, zorder=5)
            clipped.append((xb, val, col))
    for k_c, (xb, val, col) in enumerate(clipped):
        y_txt = CAP + 0.32 + (1.45 if k_c == 1 else 0.0)
        ax1.text(xb, y_txt, f"{val:.1f}×", ha="center", va="bottom",
                 fontsize=F_ANN - 0.6, fontweight="bold", color=col, zorder=6)

ax1.axhline(1.0, color=C_SLATE, linestyle="--", linewidth=0.8, zorder=2)
ax1.set_ylim(0, 21.8)
ax1.set_yticks([0, 5, 10, 15, 18])
ax1.set_yticklabels(["0", "5×", "10×", "15×", "18×"])
ax1.set_ylabel("Speedup (×)")
ax1.set_xticks(x)
ax1.set_xticklabels([])
ax1.tick_params(axis="x", length=2.5)
ax1.text(3.8, 20.3, "Massive (≥60k nets)", fontsize=F_ANN, style="italic", color=C_SLATE, va="top", ha="center",
         bbox=dict(boxstyle="round,pad=0.18", fc=C_TINT, ec="none", alpha=0.85))
ax1.legend(loc="upper center", bbox_to_anchor=(0.64, 1.00), ncol=1, frameon=True, facecolor="white", edgecolor=C_GRID,
           framealpha=0.94, fontsize=F_LEG - 0.5, handlelength=1.15, handletextpad=0.45,
           borderpad=0.32, labelspacing=0.20)
ax1.text(0.5, -0.145, "(a)", transform=ax1.transAxes, fontsize=F_SUB, fontweight="bold",
         color="#0F172A", ha="center", va="top")

# --- Panel (b): ΔWNS (identical bar width w2=0.285!) ---
LO, HI = -3.0, 2.5
w2 = 0.285
rw_win = int(np.sum(dw_rw[leg_all] > 1e-6))
rw_tie = int(np.sum(np.abs(dw_rw[leg_all]) <= 1e-6))
rw_los = int(np.sum(leg_all)) - rw_win - rw_tie
cu_win = int(np.sum(dw_cufr[leg_all] > 1e-6))
cu_tie = int(np.sum(np.abs(dw_cufr[leg_all]) <= 1e-6))
cu_los = int(np.sum(leg_all)) - cu_win - cu_tie

ax2.axhline(0.0, color="#1E293B", linewidth=0.85, zorder=4)
dw_rw_plot = np.where(legal, np.clip(dw_rw, LO, HI), 0.0)
dw_cufr_plot = np.where(legal, np.clip(dw_cufr, LO, HI), 0.0)
ax2.bar(x - w2 / 2, dw_rw_plot, width=w2, color=C_TEAL, edgecolor="white", linewidth=0.85,
        zorder=3, label=f"vs. RWRoute ({rw_win}W / {rw_tie}T / {rw_los}L, n=24)")
ax2.bar(x + w2 / 2, dw_cufr_plot, width=w2, color=C_AMBER, edgecolor="white", linewidth=0.85,
        zorder=3, label=f"vs. CUFR 8t ({cu_win}W / {cu_tie}T / {cu_los}L, n=24)")

for i in range(N):
    if not legal[i]:
        ax2.text(x[i], 0.14, "fail", ha="center", va="bottom",
                 fontsize=F_ANN - 1.1, style="italic", color="#64748B", zorder=6)
        continue
    if dw_rw[i] > HI:
        xb = x[i] - w2 / 2
        ax2.plot([xb - 0.14, xb + 0.14], [HI - 0.36, HI - 0.18], color="white", lw=1.7, zorder=5)
        ax2.plot([xb - 0.14, xb + 0.14], [HI - 0.18, HI - 0.02], color="white", lw=1.7, zorder=5)
        ax2.text(xb, HI + 0.12, f"+{dw_rw[i]:.1f}", ha="center", va="bottom",
                 fontsize=F_ANN - 0.6, fontweight="bold", color=C_TEAL, zorder=6)
    if dw_cufr[i] < LO:
        xb = x[i] + w2 / 2
        ax2.plot([xb - 0.14, xb + 0.14], [LO + 0.02, LO + 0.18], color="white", lw=1.7, zorder=5)
        ax2.plot([xb - 0.14, xb + 0.14], [LO + 0.18, LO + 0.36], color="white", lw=1.7, zorder=5)
        ax2.text(xb, LO - 0.12, f"{dw_cufr[i]:.1f}", ha="center", va="top",
                 fontsize=F_ANN - 0.6, fontweight="bold", color=C_AMBER, zorder=6)

ax2.set_ylim(-3.85, 3.35)
ax2.set_yticks([-3, -2, -1, 0, 1, 2])
ax2.set_yticklabels(["−3", "−2", "−1", "0", "+1", "+2"])
ax2.set_ylabel(r"$\Delta\mathrm{WNS}$ (ns)")
ax2.set_xticks(x)
ax2.set_xticklabels(xlabels, rotation=34, ha="right", fontsize=F_TICK - 0.4)
ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=C_GRID,
           framealpha=0.94, fontsize=F_LEG - 0.4, handlelength=1.15, handletextpad=0.45,
           columnspacing=0.9, borderpad=0.32)
ax2.text(0.5, -0.44, "(b)", transform=ax2.transAxes, fontsize=F_SUB, fontweight="bold",
         color="#0F172A", ha="center", va="top")

fig.subplots_adjust(left=0.068, right=0.992, top=0.985, bottom=0.175)
fig.savefig(f"{out_dir}/zcu106_per_circuit.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
fig.savefig(f"{out_dir}/zcu106_per_circuit.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# =========================================================================
# FIGURE 3: Compact 1x2 Scaling (a) & GeoMean Summary (b), width = 10.5 in
# Exact same width_ratios=[1.48, 0.82] & physical bar width (0.147 in) as Fig. 4!
# =========================================================================
fig2, (ax_s, ax_g) = plt.subplots(
    1, 2, figsize=(10.5, 3.15), dpi=300,
    gridspec_kw={"width_ratios": [1.48, 0.82], "wspace": 0.21},
)
fig2.patch.set_facecolor("white")

cx_leg = conns[leg_all] / 1000.0
xs_fit = np.logspace(np.log10(cx_leg.min()), np.log10(conns.max() / 1000.0), 120)
fits = {}


def plot_sc(times, color, marker, label, use_all=False, lw=1.7, ms=5.0, z=3, ls="--"):
    mask = np.ones(N, dtype=bool) if use_all else leg_all
    cx_m = conns[mask] / 1000.0
    ty_m = times[mask]
    coef = np.polyfit(np.log10(cx_m), np.log10(ty_m), 1)
    ys_fit = 10 ** (coef[0] * np.log10(xs_fit) + coef[1])
    fits[label] = ys_fit
    ax_s.scatter(cx_m, ty_m, color=color, marker=marker, s=ms**2, alpha=0.90,
                 edgecolor="white", linewidth=0.6, zorder=z + 1,
                 label=f"{label} ($\\propto C^{{{coef[0]:.2f}}}$)")
    ax_s.plot(xs_fit, ys_fit, color=color, linewidth=lw, linestyle=ls, alpha=0.88, zorder=z)


plot_sc(v_s, C_PETROL, "s", "Vivado 2023.2 (4t)", use_all=True, ms=4.7, z=3)
plot_sc(r_s, C_TEAL, "^", "RWRoute 1t", use_all=False, ms=5.2, z=4)
plot_sc(c_s, C_SLATE, "D", "CUFR 8t (idle)", use_all=False, ms=4.6, z=5)
plot_sc(g_s, C_AMBER, "o", "GPU-FEMRoute", use_all=True, lw=2.2, ms=6.0, z=6, ls="-")

ax_s.fill_between(xs_fit, fits["GPU-FEMRoute"], fits["RWRoute 1t"], color=C_TEAL, alpha=0.09, zorder=1)

idx_gemm = names.index("gemm_layer")
ax_s.annotate(f"gemm_layer (1.04M)\n{g_s[idx_gemm]:.0f} s vs. {v_s[idx_gemm]:.0f} s Vivado",
              xy=(conns[idx_gemm] / 1000.0, g_s[idx_gemm]),
              xytext=(860, 12.0), textcoords="data",
              fontsize=F_ANN - 0.1, color="#A85E18", fontweight="bold", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_GRID, lw=0.6, alpha=0.92),
              arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=0.95, shrinkA=2, shrinkB=4.5))

ax_s.set_xscale("log")
ax_s.set_yscale("log")
ax_s.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}k" if v < 1000 else f"{v/1000:g}M"))
ax_s.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} s" if v >= 1 else f"{v:g} s"))
ax_s.set_xlim(3.5, 1450)
ax_s.set_ylim(0.35, 2600)
ax_s.set_xlabel("Routed Connections (log scale)")
ax_s.set_ylabel("Solver / Baseline Runtime (s)")
ax_s.grid(True, which="major", linestyle="-", color=C_GRID, linewidth=0.55, zorder=0)
ax_s.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94,
            fontsize=F_LEG - 0.5, handlelength=1.45, labelspacing=0.26, borderpad=0.36)
ax_s.text(0.5, -0.27, "(a)", transform=ax_s.transAxes, fontsize=F_SUB, fontweight="bold",
          color="#0F172A", ha="center", va="top")

# --- Panel (b): Aggregate GeoMean Speedup (physical bar width = 0.147 in, IDENTICAL to Fig. 4a & 4b!) ---
groups = ["All Legal\n(27 / 24)", "Massive\n(13 / 10)", "Tight Fmax\n(n = 5)"]
gm_viv = [gmean(sp_viv), gmean(sp_viv[mass_mask]), gmean(t5_viv)]
gm_rw = [gmean(sp_rw[leg_all]), gmean(sp_rw[leg_mass]), gmean(t5_rw)]
gm_cufr = [gmean(sp_cufr[leg_all]), gmean(sp_cufr[leg_mass]), gmean(t5_c8)]

xg = np.arange(len(groups))
wg = 0.138
step = 0.225
b1 = ax_g.bar(xg - step, gm_viv, width=wg, color=C_PETROL, edgecolor="white", linewidth=0.9, zorder=3, label="vs. Vivado 2023.2")
b2 = ax_g.bar(xg, gm_rw, width=wg, color=C_TEAL, edgecolor="white", linewidth=0.9, zorder=3, label="vs. RWRoute 1t")
b3 = ax_g.bar(xg + step, gm_cufr, width=wg, color=C_AMBER, edgecolor="white", linewidth=0.9, zorder=3, label="vs. CUFR 8t")

for bars, col in [(b1, C_PETROL), (b2, C_TEAL), (b3, C_AMBER)]:
    for bar in bars:
        h = bar.get_height()
        ax_g.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{h:.1f}×",
                  ha="center", va="bottom", fontsize=F_ANN - 0.5, fontweight="bold", color=col)

ax_g.axhline(1.0, color=C_SLATE, linestyle="--", linewidth=0.8, zorder=2)
ax_g.set_xlim(-0.55, 2.55)
ax_g.set_xticks(xg)
ax_g.set_xticklabels(groups, fontsize=F_TICK - 0.4)
ax_g.set_ylim(0, 15.2)
ax_g.set_yticks([0, 3, 6, 9, 12, 15])
ax_g.set_yticklabels(["0", "3×", "6×", "9×", "12×", "15×"])
ax_g.set_ylabel("GeoMean Speedup (×)")
ax_g.grid(axis="y", linestyle="-", color=C_GRID, linewidth=0.55, zorder=0)
ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94,
            fontsize=F_LEG - 0.7, handlelength=1.1, labelspacing=0.18, borderpad=0.28)
ax_g.text(0.5, -0.27, "(b)", transform=ax_g.transAxes, fontsize=F_SUB, fontweight="bold",
          color="#0F172A", ha="center", va="top")

fig2.subplots_adjust(left=0.068, right=0.992, top=0.975, bottom=0.235)
fig2.savefig(f"{out_dir}/zcu106_scaling_summary.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
fig2.savefig(f"{out_dir}/zcu106_scaling_summary.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig2)

print(
    f"Saved Figures 2 & 3 (v18e)! Viv27={gmean(sp_viv):.2f}x RW24={gmean(sp_rw[leg_all]):.2f}x CU24={gmean(sp_cufr[leg_all]):.2f}x | "
    f"Mass: Viv13={gmean(sp_viv[mass_mask]):.2f}x RW10={gmean(sp_rw[leg_mass]):.2f}x CU10={gmean(sp_cufr[leg_mass]):.2f}x | "
    f"Tight5: Viv={gmean(t5_viv):.2f}x RW={gmean(t5_rw):.2f}x CU={gmean(t5_c8):.2f}x"
)
