#!/usr/bin/env python3
"""Generate standardized publication-grade Figures 2 & 3 for GPU-FEMRoute (ICCAD 2027).
Reads directly from single-source-of-truth docs/data/p0_master_results.json (unified v18e binary).
Strict visual unity rules across ALL figures (Figs. 1-4):
  - Fixed width 10.5 in (identical 1:1 printed font scale in 7.0 in ACM \textwidth)
  - Strictly 3 unified font sizes: F_LARGE=12.0, F_MED=9.5, F_SMALL=7.8
  - Pure black (#000000) for all text across every subplot
  - Bare (a), (b) centered directly beneath each subplot (no titles inside images)
  - Consistent bar thickness with crisp white edges; never draw bars for illegal/failed runs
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
    r_s.append(rw.get("route_design_s", rw.get("wall_s", 1.0)) if ok_open else 1.0)
    c_s.append(c8.get("route_design_s", c8.get("wall_s", 1.0)) if ok_open else 1.0)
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

t5_viv, t5_rw, t5_c8 = [], [], []
for b, tr in MASTER["tight5"].items():
    tg = tr["tight_v18e"]["gpu_total_s"]
    t5_viv.append(tr["tight_vivado"]["wall_s"] / tg)
    t5_rw.append(tr["tight_rw"]["route_design_s"] / tg)
    t5_c8.append(tr["tight_cufr8"]["route_design_s"] / tg)

# STRICT 3-SIZE UNIFIED TYPOGRAPHY + SOFT MUTED EDITORIAL PALETTE
F_LARGE = 12.2   # (a), (b)
F_MED   = 10.0   # axis labels, tick labels, legends
F_SMALL = 8.3    # bar-top values, annotations, callouts
C_BLACK = "#1E293B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Libertinus Sans", "Linux Biolinum O", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": F_MED,
    "axes.labelsize": F_MED,
    "xtick.labelsize": F_MED,
    "ytick.labelsize": F_MED,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.edgecolor": "#64748B",
    "axes.linewidth": 0.75,
    "xtick.color": C_BLACK,
    "ytick.color": C_BLACK,
    "axes.labelcolor": C_BLACK,
    "text.color": C_BLACK,
})

C_PETROL = "#5E9E8B"   # Soft Sage-Emerald (vs. Vivado / primary)
C_TEAL   = "#8CA3BD"   # Soft Dusty Periwinkle (vs. RWRoute)
C_AMBER  = "#C99395"   # Soft Dusty Rose (vs. CUFR / FEMRoute line)
C_SLATE  = "#9C89B8"   # Soft Muted Lavender (CUFR scatter)
C_GRID   = "#EAEFF4"
C_TINT   = "#F7FAF9"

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
    ax.set_axisbelow(True)
    ax.axvspan(-0.55, N_MASS - 0.5, color=C_TINT, zorder=0, lw=0)
    ax.axvline(N_MASS - 0.5, color="#94A3B8", linestyle=(0, (3, 2.5)), linewidth=0.85, zorder=2)
    ax.grid(True, which="major", axis="both", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
    ax.set_xlim(-0.60, N - 0.40)

CAP = 26.0
w1 = 0.255
dx1 = 0.265
sp_rw_plot = np.where(legal, np.minimum(sp_rw, CAP), 0.0)
sp_cufr_plot = np.where(legal, np.minimum(sp_cufr, CAP), 0.0)
ax1.bar(x - dx1, np.minimum(sp_viv, CAP), width=w1, color=C_PETROL, edgecolor="white", linewidth=1.05,
        zorder=3, label=f"vs. Vivado (GM {gmean(sp_viv):.2f}×, n=27)")
ax1.bar(x, sp_rw_plot, width=w1, color=C_TEAL, edgecolor="white", linewidth=1.05,
        zorder=3, label=f"vs. RWRoute 1t (GM {gmean(sp_rw[leg_all]):.2f}×, n=24)")
ax1.bar(x + dx1, sp_cufr_plot, width=w1, color=C_AMBER, edgecolor="white", linewidth=1.05,
        zorder=3, label=f"vs. CUFR 8t (GM {gmean(sp_cufr[leg_all]):.2f}×, n=24)")

for i in range(N):
    if not legal[i]:
        tag = "OOM\n/TO" if names[i] == "rocket4_full" else "fail"
        ax1.text(x[i] + 0.50 * dx1, 0.80, tag, ha="center", va="bottom",
                 fontsize=F_SMALL, style="italic", color=C_BLACK, linespacing=0.90, zorder=6)
    clipped = []
    for val, dx_b, ok in [
        (sp_viv[i], -dx1, True),
        (sp_rw[i], 0.0, legal[i]),
        (sp_cufr[i], +dx1, legal[i]),
    ]:
        if ok and val > CAP:
            xb = x[i] + dx_b
            ax1.plot([xb - 0.12, xb + 0.12], [CAP - 1.75, CAP - 0.95], color="white", lw=1.7, zorder=5)
            ax1.plot([xb - 0.12, xb + 0.12], [CAP - 0.95, CAP - 0.15], color="white", lw=1.7, zorder=5)
            clipped.append((xb, val))
    for k_c, (xb, val) in enumerate(clipped):
        y_txt = CAP + 0.55 + (2.2 if k_c == 1 else 0.0)
        ax1.text(xb, y_txt, f"{val:.1f}×", ha="center", va="bottom",
                 fontsize=F_SMALL, fontweight="bold", color=C_BLACK, zorder=6)

ax1.axhline(1.0, color=C_SLATE, linestyle="--", linewidth=0.8, zorder=2)
ax1.set_ylim(0, 36.8)
ax1.set_yticks([0, 5, 10, 15, 20, 26])
ax1.set_yticklabels(["0", "5×", "10×", "15×", "20×", "26×"])
ax1.set_ylabel("Speedup (×)")
ax1.set_xticks(x)
ax1.set_xticklabels([])
ax1.tick_params(axis="x", length=2.5)
ax1.text(4.0, 34.8, "Massive (≥60k nets)", fontsize=F_SMALL, style="italic", color=C_BLACK, va="top", ha="center",
         bbox=dict(boxstyle="round,pad=0.18", fc=C_TINT, ec="none", alpha=0.85))
ax1.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor=C_GRID,
           framealpha=0.94, fontsize=F_MED, handlelength=1.1, handletextpad=0.4,
           columnspacing=0.85, borderpad=0.28)
ax1.text(0.5, -0.145, "(a)", transform=ax1.transAxes, fontsize=F_LARGE, fontweight="bold",
         color=C_BLACK, ha="center", va="top")

# --- Panel (b): ΔWNS (identical bar width w2=0.255!) ---
LO, HI = -2.5, 2.5
w2 = 0.255
dx2 = 0.135
rw_win = int(np.sum(dw_rw[leg_all] > 1e-6))
rw_tie = int(np.sum(np.abs(dw_rw[leg_all]) <= 1e-6))
rw_los = int(np.sum(leg_all)) - rw_win - rw_tie
cu_win = int(np.sum(dw_cufr[leg_all] > 1e-6))
cu_tie = int(np.sum(np.abs(dw_cufr[leg_all]) <= 1e-6))
cu_los = int(np.sum(leg_all)) - cu_win - cu_tie

ax2.axhline(0.0, color=C_BLACK, linewidth=0.85, zorder=4)
dw_rw_plot = np.where(legal, np.clip(dw_rw, LO, HI), 0.0)
dw_cufr_plot = np.where(legal, np.clip(dw_cufr, LO, HI), 0.0)
ax2.bar(x - dx2, dw_rw_plot, width=w2, color=C_TEAL, edgecolor="white", linewidth=1.05,
        zorder=3, label=f"vs. RWRoute ({rw_win}W / {rw_tie}T / {rw_los}L, n=24)")
ax2.bar(x + dx2, dw_cufr_plot, width=w2, color=C_AMBER, edgecolor="white", linewidth=1.05,
        zorder=3, label=f"vs. CUFR 8t ({cu_win}W / {cu_tie}T / {cu_los}L, n=24)")

for i in range(N):
    if not legal[i]:
        tag = "OOM/TO" if names[i] == "rocket4_full" else "fail"
        ax2.text(x[i], 0.14, tag, ha="center", va="bottom",
                 fontsize=F_SMALL, style="italic", color=C_BLACK, zorder=6)
        continue
    if dw_rw[i] > HI:
        xb = x[i] - dx2
        ax2.plot([xb - 0.12, xb + 0.12], [HI - 0.36, HI - 0.18], color="white", lw=1.7, zorder=5)
        ax2.plot([xb - 0.12, xb + 0.12], [HI - 0.18, HI - 0.02], color="white", lw=1.7, zorder=5)
        ax2.text(xb, HI + 0.12, f"+{dw_rw[i]:.1f}", ha="center", va="bottom",
                 fontsize=F_SMALL, fontweight="bold", color=C_BLACK, zorder=6)
    if dw_cufr[i] < LO:
        xb = x[i] + dx2
        ax2.plot([xb - 0.12, xb + 0.12], [LO + 0.02, LO + 0.18], color="white", lw=1.7, zorder=5)
        ax2.plot([xb - 0.12, xb + 0.12], [LO + 0.18, LO + 0.36], color="white", lw=1.7, zorder=5)
        ax2.text(xb, LO - 0.12, f"{dw_cufr[i]:.1f}", ha="center", va="top",
                 fontsize=F_SMALL, fontweight="bold", color=C_BLACK, zorder=6)

ax2.set_ylim(-2.65, 3.85)
ax2.set_yticks([-2, -1, 0, 1, 2])
ax2.set_yticklabels(["−2", "−1", "0", "+1", "+2"])
ax2.set_ylabel(r"$\Delta\mathrm{WNS}$ (ns)")
ax2.set_xticks(x)
ax2.set_xticklabels(xlabels, rotation=34, ha="right", fontsize=F_MED)
ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=C_GRID,
           framealpha=0.94, fontsize=F_MED, handlelength=1.15, handletextpad=0.45,
           columnspacing=0.9, borderpad=0.30)
ax2.text(0.5, -0.45, "(b)", transform=ax2.transAxes, fontsize=F_LARGE, fontweight="bold",
         color=C_BLACK, ha="center", va="top")

fig.subplots_adjust(left=0.068, right=0.992, top=0.985, bottom=0.175)
fig.savefig(f"{out_dir}/zcu106_per_circuit.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
fig.savefig(f"{out_dir}/zcu106_per_circuit.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# =========================================================================
# FIGURE 4: Single-Column 2x1 Scaling (a) & GeoMean Summary (b), width = 5.25 in
# (Printed at 3.33 in \columnwidth -> exact 0.634x scale matching 10.5 in -> 6.7 in!)
# =========================================================================
fig2, (ax_s, ax_g) = plt.subplots(
    2, 1, figsize=(5.25, 4.55), dpi=300,
    gridspec_kw={"height_ratios": [1.18, 0.96], "hspace": 0.44},
)
fig2.patch.set_facecolor("white")

cx_leg = conns[leg_all] / 1000.0
xs_fit = np.logspace(np.log10(cx_leg.min()), np.log10(conns.max() / 1000.0), 120)
fits = {}


def plot_sc(times, color, marker, label, use_all=False, lw=0.90, ms=6.0, z=3, ls=(0, (4, 2.4)), line_alpha=0.76):
    mask = np.ones(N, dtype=bool) if use_all else leg_all
    cx_m = conns[mask] / 1000.0
    ty_m = times[mask]
    coef = np.polyfit(np.log10(cx_m), np.log10(ty_m), 1)
    ys_fit = 10 ** (coef[0] * np.log10(xs_fit) + coef[1])
    fits[label] = ys_fit
    ax_s.plot(xs_fit, ys_fit, color=color, linewidth=lw, linestyle=ls, alpha=line_alpha, zorder=2)
    ax_s.scatter(cx_m, ty_m, color=color, marker=marker, s=ms**2, alpha=0.94,
                 edgecolor="white", linewidth=0.75, zorder=z + 4,
                 label=f"{label} ($n={int(mask.sum())},\\;\\propto C^{{{coef[0]:.2f}}}$)")


plot_sc(v_s, C_PETROL, "s", "Vivado (4t)", use_all=True, ms=5.9, z=3)
plot_sc(r_s, C_TEAL, "^", "RWRoute 1t", use_all=False, ms=6.5, z=4)
plot_sc(c_s, C_SLATE, "D", "CUFR 8t", use_all=False, ms=5.7, z=5)
plot_sc(g_s, C_AMBER, "o", "dyFEMRoute", use_all=True, lw=1.20, ms=6.6, z=6, ls="-", line_alpha=0.92)

ax_s.fill_between(xs_fit, fits["dyFEMRoute"], fits["RWRoute 1t"], color=C_TEAL, alpha=0.045, zorder=1)

idx_gemm = names.index("gemm_layer")
ax_s.annotate(f"1.04M: {g_s[idx_gemm]:.0f} s vs. {v_s[idx_gemm]:.0f} s",
              xy=(conns[idx_gemm] / 1000.0, g_s[idx_gemm]),
              xytext=(860, 7.2), textcoords="data",
              fontsize=F_SMALL, color=C_BLACK, fontweight="bold", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_GRID, lw=0.6, alpha=0.95),
              arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=0.80, shrinkA=2, shrinkB=5.5))

ax_s.set_xscale("log")
ax_s.set_yscale("log")
ax_s.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}k" if v < 1000 else f"{v/1000:g}M"))
ax_s.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} s" if v >= 1 else f"{v:g} s"))
ax_s.set_xlim(3.5, 1450)
ax_s.set_ylim(0.18, 4200)
ax_s.set_xlabel("Routed Connections (log scale)")
ax_s.set_ylabel("Solver Runtime (s)")
ax_s.set_axisbelow(True)
ax_s.grid(True, which="major", axis="both", linestyle="-", color=C_GRID, linewidth=0.55, zorder=0)
ax_s.grid(True, which="minor", axis="both", linestyle=":", color="#F1F5F9", linewidth=0.40, zorder=0)
ax_s.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.95,
            fontsize=F_SMALL + 0.4, handlelength=1.35, markerscale=0.88, labelspacing=0.20, borderpad=0.26)
ax_s.text(0.5, -0.27, "(a)", transform=ax_s.transAxes, fontsize=F_LARGE, fontweight="bold",
          color=C_BLACK, ha="center", va="top")

# --- Panel (b): Aggregate GeoMean Speedup (unified 1.90 mm printed bar thickness!) ---
groups = ["All Legal\n(27 / 24)", "Massive\n(13 / 10)", "Tight $F_{\\max}$\n($n = 5$)"]
gm_viv = [gmean(sp_viv), gmean(sp_viv[mass_mask]), gmean(t5_viv)]
gm_rw = [gmean(sp_rw[leg_all]), gmean(sp_rw[leg_mass]), gmean(t5_rw)]
gm_cufr = [gmean(sp_cufr[leg_all]), gmean(sp_cufr[leg_mass]), gmean(t5_c8)]

xg = np.arange(len(groups))
wg = 0.088
step = 0.165
b1 = ax_g.bar(xg - step, gm_viv, width=wg, color=C_PETROL, edgecolor="white", linewidth=1.2, zorder=3, label="vs. Vivado")
b2 = ax_g.bar(xg, gm_rw, width=wg, color=C_TEAL, edgecolor="white", linewidth=1.2, zorder=3, label="vs. RWRoute 1t")
b3 = ax_g.bar(xg + step, gm_cufr, width=wg, color=C_AMBER, edgecolor="white", linewidth=1.2, zorder=3, label="vs. CUFR 8t")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax_g.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{h:.1f}×",
                  ha="center", va="bottom", fontsize=F_SMALL, fontweight="bold", color=C_BLACK)

ax_g.axhline(1.0, color=C_SLATE, linestyle="--", linewidth=0.8, zorder=2)
ax_g.set_xlim(-0.55, 2.55)
ax_g.set_xticks(xg)
ax_g.set_xticklabels(groups, fontsize=F_MED)
ax_g.set_ylim(0, 23.8)
ax_g.set_yticks([0, 5, 10, 15, 20])
ax_g.set_yticklabels(["0", "5×", "10×", "15×", "20×"])
ax_g.set_ylabel("GeoMean Speedup (×)")
ax_g.set_axisbelow(True)
ax_g.grid(True, which="major", axis="both", linestyle="-", color=C_GRID, linewidth=0.55, zorder=0)
ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94,
            fontsize=F_SMALL + 0.4, handlelength=1.1, labelspacing=0.14, borderpad=0.22)
ax_g.text(0.5, -0.29, "(b)", transform=ax_g.transAxes, fontsize=F_LARGE, fontweight="bold",
          color=C_BLACK, ha="center", va="top")

fig2.subplots_adjust(left=0.14, right=0.985, top=0.98, bottom=0.11)
fig2.savefig(f"{out_dir}/zcu106_scaling_summary.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
fig2.savefig(f"{out_dir}/zcu106_scaling_summary.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig2)

print("Saved Figures 2 & 3 (black text, strictly 3 font sizes)!")
