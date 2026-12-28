#!/usr/bin/env python3
"""Generate publication-grade 2-panel Multi-Architecture comparison figure (ZCU106 / VCU108 / Alveo U50 / Alveo V80)."""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.6,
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

# Exact same restrained editorial palette
C_US20 = "#C68B49"   # VCU108 (20 nm UltraScale)
C_U50  = "#4A8B8C"   # Alveo U50 (16 nm US+ 2-SLR Multi-Die HBM)
C_ZCU  = "#2B4C7E"   # ZCU106 (16 nm US+ 1-SLR)
C_V80  = "#B23A48"   # Alveo V80 (7 nm Versal HBM ACAP)
C_GRID = "#E2E8F0"

# Exact Vivado 2023.2 verified GPU-FEMRoute vs Vivado Native speedups
# (circuit, vcu108_sp, u50_sp, zcu106_sp, v80_sp)
BENCH_SP = [
    ("or1200",      18.081 / 2.28,  31.738 / 5.16,  17.52 / 2.12,   66.282 / 1.97),
    ("bgm",         48.158 / 23.80, 69.845 / 9.60,  50.44 / 12.84, 181.465 / 9.60),
    ("rocket4_med", 247.497 / 65.23,212.846 / 39.10,205.36 / 46.58,350.095 / 36.64),
    ("lstm",        None,           225.604 / 77.90,161.22 / 17.64,397.124 / 10.65),
    ("lu32pe",      528.178 / 57.22,366.077 / 53.60,364.28 / 66.43,1009.769 / 23.06),
]

fig = plt.figure(figsize=(13.4, 4.35), dpi=300)
fig.patch.set_facecolor("white")
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 0.85], wspace=0.22)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

def add_panel_header(ax, letter, title, y_title=1.105, x_letter=-0.10):
    ax.text(x_letter, y_title, letter, transform=ax.transAxes,
            fontsize=12.5, fontweight="bold", va="bottom", ha="left", color="#0F172A")
    ax.text(0.0, y_title, title, transform=ax.transAxes,
            fontsize=9.8, fontweight="medium", va="bottom", ha="left", color="#1E293B")

# ------------------------------------------------------------------ Panel a: Per-Circuit Speedup vs Vivado across 4 Architectures
x = np.arange(len(BENCH_SP))
w = 0.165
offsets = [-1.5 * w, -0.5 * w, +0.5 * w, +1.5 * w]
series_meta = [
    (1, C_US20, "VCU108 (20 nm UltraScale)"),
    (2, C_U50,  "Alveo U50 (16 nm 2-SLR Laguna)"),
    (3, C_ZCU,  "ZCU106 (16 nm US+ 1-SLR)"),
    (4, C_V80,  "Alveo V80 (7 nm Versal HBM)"),
]

for (col_idx, color, lbl), off in zip(series_meta, offsets):
    vals = [row[col_idx] if row[col_idx] is not None else 0.0 for row in BENCH_SP]
    bars = ax_a.bar(x + off, vals, width=w, color=color, edgecolor="white", linewidth=0.7, zorder=3, label=lbl)
    for idx_b, (bar, v) in enumerate(zip(bars, vals)):
        if v > 0:
            ax_a.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}×",
                      ha="center", va="bottom", fontsize=6.7, color="#1E293B",
                      fontweight="bold" if col_idx == 4 else "normal")
        else:
            ax_a.text(bar.get_x() + bar.get_width() / 2, 1.35, "n/a*",
                      ha="center", va="bottom", fontsize=6.2, style="italic", color="#94A3B8")

ax_a.axhline(1.0, color="#64748B", linestyle="--", linewidth=0.75, alpha=0.8, zorder=2)
ax_a.set_xticks(x)
ax_a.set_xticklabels([r[0] for r in BENCH_SP], fontsize=8.4)
ax_a.set_ylabel("Speedup vs. Vivado 2023.2 Native (×)")
ax_a.set_ylim(0, 50)
ax_a.set_yticks([0, 10, 20, 30, 40, 50])
ax_a.set_yticklabels(["0", "10×", "20×", "30×", "40×", "50×"])
ax_a.grid(axis="y", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False,
            fontsize=7.5, handlelength=1.05, handletextpad=0.38, columnspacing=1.0)
add_panel_header(ax_a, "a", "Per-Circuit GPU-FEMRoute Speedup Across 4 FPGA Architectures (0 Signal Errors)",
                 y_title=1.13, x_letter=-0.095)

# ------------------------------------------------------------------ Panel b: Aggregate GeoMean Speedup Across Silicon Nodes
gm_vcu = gmean([r[1] for r in BENCH_SP if r[1] is not None])
gm_u50 = gmean([r[2] for r in BENCH_SP])
gm_zcu = 6.20  # Full 26 non-trivial ZCU106 suite
gm_v80 = gmean([r[4] for r in BENCH_SP])

arch_labels = [
    "VCU108\n20 nm US\n(n = 4)",
    "Alveo U50\n16 nm 2-SLR\n(n = 5)",
    "ZCU106\n16 nm US+\n(n = 26)",
    "Alveo V80\n7 nm Versal\n(n = 5)",
]
arch_vals   = [gm_vcu, gm_u50, gm_zcu, gm_v80]
arch_colors = [C_US20, C_U50,  C_ZCU,  C_V80]

xb = np.arange(4)
bars_b = ax_b.bar(xb, arch_vals, width=0.34, color=arch_colors, edgecolor="white", linewidth=0.9, zorder=3)
for bar, val in zip(bars_b, arch_vals):
    ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.65, f"{val:.2f}×",
              ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")

ax_b.axhline(1.0, color="#64748B", linestyle="--", linewidth=0.75, alpha=0.8, zorder=2)
ax_b.set_xlim(-0.55, 3.55)
ax_b.set_xticks(xb)
ax_b.set_xticklabels(arch_labels, fontsize=7.9)
ax_b.set_ylabel("Geometric-Mean Speedup vs. Vivado (×)")
ax_b.set_ylim(0, 30)
ax_b.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax_b.set_yticklabels(["0", "5×", "10×", "15×", "20×", "25×", "30×"])
ax_b.grid(axis="y", linestyle="-", color=C_GRID, linewidth=0.55, zorder=1)
ax_b.text(0.50, 0.92, "All 40 verified runs: 0 signal route errors · 0 Vivado assist",
          transform=ax_b.transAxes, ha="center", va="center", fontsize=7.5, style="italic", color="#475569")
add_panel_header(ax_b, "b", "GeoMean Speedup Across 3 Silicon Nodes",
                 y_title=1.13, x_letter=-0.13)

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
os.makedirs(out_dir, exist_ok=True)
png_path = os.path.join(out_dir, "multi_arch_comparison.png")
pdf_path = os.path.join(out_dir, "multi_arch_comparison.pdf")
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
print(f"SAVED {png_path} and {pdf_path}")
