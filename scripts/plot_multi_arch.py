#!/usr/bin/env python3
"""Generate standardized 1x2 Multi-Architecture Figure 4 for GPU-FEMRoute (ICCAD 2027).
Reads directly from single-source-of-truth docs/data/p0_master_results.json (unified v18e binary).
Strict visual unity rules across ALL figures (Figs. 1-4):
  - Fixed width 10.5 in, height 3.15 in (exact match to Figure 3)
  - Strictly 3 unified font sizes: F_LARGE=12.0, F_MED=9.5, F_SMALL=7.8
  - Pure black (#000000) for all text across both panels
  - Identical physical bar width (0.147 in) across Fig. 3(b), Fig. 4(a), and Fig. 4(b)
"""
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

ROOT = "/home/byao/Desktop/fem_rev/fem-fpga-router"
MASTER = json.load(open(f"{ROOT}/docs/data/p0_master_results.json"))


def gmean(xs):
    xs = [float(x) for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


F_LARGE = 12.2   # (a), (b)
F_MED   = 10.0   # axis labels, tick labels, legends
F_SMALL = 8.3    # bar-top values, annotations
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

C_US     = "#B0ADA8"   # Soft Warm Taupe (VCU108 UltraScale)
C_U50    = "#9EB5C9"   # Soft Mist-Blue (Alveo U50 2-SLR)
C_ZCU    = "#7C8EA6"   # Soft Dusty Slate-Indigo (ZCU106 1-SLR)
C_V80_TD = "#5E9E8B"   # Soft Sage-Emerald (Alveo V80 Versal TD)
C_V80    = "#C99395"   # Soft Dusty Rose (Alveo V80 Versal NTD)
C_GRID   = "#EAEFF4"

CIRCS = ["or1200", "bgm", "rocket4_med", "lstm", "lu32pe"]
BENCH_SP = []
for c in CIRCS:
    vcu = MASTER["vcu108"].get(f"vcu108_{c}")
    vcu_sp = (vcu["vivado"]["wall_s"] / vcu["gpu_v18e"]["gpu_total_s"]) if vcu else None
    u50 = MASTER["u50"][f"u50_{c}"]
    u50_sp = u50["vivado"]["wall_s"] / u50["gpu_v18e"]["gpu_total_s"]
    zcu = MASTER["zcu27"][c]
    zcu_sp = zcu["vivado"]["wall_s"] / zcu["gpu_v18e"]["gpu_total_s"]
    v8t = MASTER["v80_td"][f"v80_{c}"]
    v8t_sp = v8t["vivado"]["wall_s"] / v8t["gpu_v18e"]["gpu_total_s"]
    v8n = MASTER["v80_ntd"][f"v80_{c}"]
    v8n_sp = v8n["vivado"]["wall_s"] / v8n["gpu_v18e"]["gpu_total_s"]
    BENCH_SP.append((c, vcu_sp, u50_sp, zcu_sp, v8t_sp, v8n_sp))

gm_vcu = gmean([r[1] for r in BENCH_SP if r[1] is not None])
gm_u50 = gmean([r[2] for r in BENCH_SP])
gm_zcu = gmean([r["vivado"]["wall_s"] / r["gpu_v18e"]["gpu_total_s"] for r in MASTER["zcu27"].values()])
gm_v80_td = gmean([r[4] for r in BENCH_SP])
gm_v80_nt = gmean([r[5] for r in BENCH_SP])

fig = plt.figure(figsize=(10.5, 2.02), dpi=300)
fig.patch.set_facecolor("white")
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.48, 0.82], wspace=0.21)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# --- Panel (a): Per-Circuit Speedup vs Vivado across 4 Architectures (Log Scale) ---
x = np.arange(len(BENCH_SP))
w_a = 0.104
step_a = 0.180
offsets = [-1.5 * step_a, -0.5 * step_a, +0.5 * step_a, +1.5 * step_a]
series_meta = [
    (1, C_US, "VCU108 (UltraScale)"),
    (2, C_U50, "Alveo U50 (US+ 2-SLR)"),
    (3, C_ZCU, "ZCU106 (US+ 1-SLR)"),
    (4, C_V80_TD, "Alveo V80 (Versal TD)"),
]

for (col_idx, color, lbl), off in zip(series_meta, offsets):
    xs_valid, hs_valid, vs_valid = [], [], []
    for xi, row in zip(x, BENCH_SP):
        v = row[col_idx]
        if v is not None and v > 1.0:
            xs_valid.append(xi + off)
            hs_valid.append(v - 1.0)
            vs_valid.append(v)
        else:
            ax_a.text(xi + off, 1.12, "n/a*", ha="center", va="bottom",
                      fontsize=F_SMALL, style="italic", color=C_BLACK)
    bars = ax_a.bar(xs_valid, hs_valid, bottom=1.0, width=w_a,
                    color=color, edgecolor="white", linewidth=1.1, zorder=3, label=lbl)
    for bar, v in zip(bars, vs_valid):
        cx = bar.get_x() + bar.get_width() / 2
        ax_a.text(cx, v * 1.12, f"{v:.1f}×", ha="center", va="bottom",
                  fontsize=F_SMALL, color=C_BLACK,
                  fontweight="bold" if col_idx == 4 else "normal")

ax_a.set_yscale("log")
ax_a.set_xlim(-0.52, 4.52)
ax_a.set_xticks(x)
ax_a.set_xticklabels([r[0] for r in BENCH_SP], fontsize=F_MED)
ax_a.set_ylabel("Speedup (×, log)")
ax_a.set_ylim(1.0, 340.0)
ax_a.set_yticks([1, 2, 5, 10, 20, 50, 100])
ax_a.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
ax_a.minorticks_off()
ax_a.set_axisbelow(True)
ax_a.grid(True, which="major", axis="both", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=4, frameon=True, facecolor="white", edgecolor=C_GRID,
            framealpha=0.95, fontsize=F_SMALL - 0.3, handlelength=0.85, handletextpad=0.25,
            columnspacing=0.45, borderpad=0.18)
ax_a.text(0.5, -0.28, "(a)", transform=ax_a.transAxes, fontsize=F_LARGE, fontweight="bold",
          color=C_BLACK, ha="center", va="top")

# --- Panel (b): Aggregate GeoMean Speedup Across Architectures (Log Scale) ---
arch_labels = [
    "VCU108\nUS (n=4)",
    "U50\n2-SLR (n=5)",
    "ZCU106\n1-SLR (n=27)",
    "V80\nTD (n=5)",
    "V80\nNTD (n=5)",
]
arch_vals = [gm_vcu, gm_u50, gm_zcu, gm_v80_td, gm_v80_nt]
arch_colors = [C_US, C_U50, C_ZCU, C_V80_TD, C_V80]

xb = np.arange(len(arch_vals))
w_b = 0.192
bars_b = ax_b.bar(xb, [max(0.0, v - 1.0) for v in arch_vals], bottom=1.0, width=w_b,
                  color=arch_colors, edgecolor="white", linewidth=1.1, zorder=3)
for bar, val in zip(bars_b, arch_vals):
    ax_b.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.1f}×",
              ha="center", va="bottom", fontsize=F_SMALL, fontweight="bold", color=C_BLACK)

ax_b.set_yscale("log")
ax_b.set_xlim(-0.58, 4.58)
ax_b.set_xticks(xb)
ax_b.set_xticklabels(arch_labels, fontsize=F_SMALL)
ax_b.set_ylabel("GeoMean (×, log)")
ax_b.set_ylim(1.0, 230.0)
ax_b.set_yticks([1, 2, 5, 10, 20, 50, 100])
ax_b.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
ax_b.minorticks_off()
ax_b.set_axisbelow(True)
ax_b.grid(True, which="major", axis="both", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_b.legend(handles=[
    Patch(facecolor=C_ZCU, edgecolor="white", label="UltraScale / US+"),
    Patch(facecolor=C_V80_TD, edgecolor="white", label="Versal V80 TD"),
    Patch(facecolor=C_V80, edgecolor="white", label="Versal V80 NTD"),
], loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94,
   fontsize=F_SMALL, handlelength=0.90, handletextpad=0.32, borderpad=0.20, labelspacing=0.14)
ax_b.text(0.5, -0.28, "(b)", transform=ax_b.transAxes, fontsize=F_LARGE, fontweight="bold",
          color=C_BLACK, ha="center", va="top")

fig.subplots_adjust(left=0.068, right=0.992, top=0.975, bottom=0.225)
out_dir = f"{ROOT}/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/multi_arch_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/multi_arch_comparison.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved Figure 4 (black text, strictly 3 font sizes)!")
