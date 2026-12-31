#!/usr/bin/env python3
"""Generate streamlined, high-legibility Figure 2 (End-to-End Architecture Overview) for FEMRoute.
Layout: 5 progressive horizontal stages (Steps 1..5), each pairing:
  - Upper visual schematic + compute-device placement badge (GPU / CPU / Hybrid)
  - Compact 2-line mechanism summary directly beneath (no redundant pseudocode row, no 'Tier' rail collision)
Width = 10.5 in, Height = 3.30 in -> crisp 8.2-11.0 pt figure fonts (5.4-7.2 pt printed, matching Figs. 1, 3-5).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon

F_TITLE = 8.9    # Step 1..5 headers (fits comfortably inside COL_W=19.52)
F_MED   = 7.4    # compact 2-line summaries & outer loop label
F_SMALL = 7.2    # schematic annotations & device pills

C_BLACK    = "#1E293B"
C_MUTED    = "#64748B"
C_SURF     = "#FAFBFD"
C_LINE     = "#CBD5E1"
C_GRID     = "#E2E8F0"

# Soft editorial palette (identical across Figs. 1-5)
C_GPU      = "#5E9E8B"   # Soft Sage-Emerald (GPU compute)
C_GPU_L    = "#EAF4F0"   # Pale Sage Wash
C_CPU      = "#7C8EA6"   # Soft Dusty Slate-Indigo (CPU compute)
C_CPU_L    = "#EFF3F7"   # Pale Slate Wash
C_HYB      = "#8E84AE"   # Soft Muted Lavender (Hybrid GPU+CPU)
C_HYB_L    = "#F3F1F8"   # Pale Lavender Wash
C_TEAL     = "#9BB2C7"   # Soft Mist-Slate accent
C_ROSE     = "#C5888A"   # Soft Dusty Rose (conflict / alert)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Libertinus Sans", "Linux Biolinum O", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": F_MED,
    "text.color": C_BLACK,
})

# Exact 1:1 physical data aspect (10.5 in x 3.32 in -> X: [0, 105], Y: [0, 33.2])
FIG_W = 10.5
X_SPAN = 105.0
Y_SPAN = 33.2
FIG_H = FIG_W * (Y_SPAN / X_SPAN)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, X_SPAN)
ax.set_ylim(0, Y_SPAN)
ax.set_aspect("equal", adjustable="box")
ax.axis("off")


def rbox(x, y, w, h, fc="white", ec=C_GRID, lw=0.85, r=0.65, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, col=C_MUTED, lw=1.2, rad=0.0, ls="-", z=6, head=4.2):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=f"-|>,head_length={head},head_width={head*0.58}",
                        color=col, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)


# =========================================================================
# GRID GEOMETRY: 5 Wide Equal-Width Stage Columns (No Left Rail!)
# =========================================================================
N_COLS = 5
COL_X0 = 0.6
COL_GAP = 1.55
COL_W = (104.4 - COL_X0 - (N_COLS - 1) * COL_GAP) / N_COLS  # 19.52 per column
col_xs = [COL_X0 + i * (COL_W + COL_GAP) for i in range(N_COLS)]

# Vertical layout:
# Top bar (loop arc + device legend): y = 29.0 .. 32.8
# Main Schematic Card:                y =  7.4 .. 28.6 (h = 21.2)
# Compact 2-Line Summary Strip:       y =  0.5 ..  6.6 (h =  6.1)
Y_SCH, H_SCH = 7.4, 21.2
Y_SUM, H_SUM = 0.5,  6.1

# Horizontal stage progression arrows between adjacent schematic cards
for i in range(N_COLS - 1):
    ax_x1 = col_xs[i] + COL_W + 0.14
    ax_x2 = col_xs[i + 1] - 0.14
    arrow(ax_x1, Y_SCH + H_SCH * 0.44, ax_x2, Y_SCH + H_SCH * 0.44, col=C_CPU, lw=1.55, head=4.6)

# Outer Iterative FEM Loop Return Arc spanning Steps 2 -> 3 -> 4
loop_x_start = col_xs[3] + COL_W * 0.50
loop_x_end   = col_xs[1] + COL_W * 0.50
loop_y_top   = 31.3
ax.plot([loop_x_start, loop_x_start], [Y_SCH + H_SCH + 0.15, loop_y_top], color=C_GPU, lw=1.4, zorder=5)
ax.plot([loop_x_start, loop_x_end],   [loop_y_top, loop_y_top], color=C_GPU, lw=1.4, zorder=5)
arrow(loop_x_end, loop_y_top, loop_x_end, Y_SCH + H_SCH + 0.15, col=C_GPU, lw=1.4, head=4.4)
ax.text((loop_x_start + loop_x_end) / 2.0, loop_y_top,
        "  Outer FEM Rounds $r = 1 \\ldots R_{\\max}$ (until zero overlaps or converged)  ",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_GPU, lw=0.85))

# Compact device legend pills in top-left above Step 1
leg_y = 31.2
for lx, lw_b, fc, lbl in [
    (col_xs[0] + 0.1,  5.6, C_GPU, "GPU"),
    (col_xs[0] + 6.4,  5.6, C_CPU, "CPU"),
    (col_xs[0] + 12.7, 6.7, C_HYB, "Hybrid"),
]:
    rbox(lx, leg_y - 1.25, lw_b, 2.5, fc=fc, ec="none", lw=0, r=0.55, z=3)
    ax.text(lx + lw_b / 2.0, leg_y, lbl, fontsize=F_SMALL, fontweight="bold", color="white",
            ha="center", va="center", zorder=4)


def stage_frame(cx, step_num, title, dev_label, dev_fc, dev_bg, sum_l1, sum_l2):
    """Draw unified column container: top schematic card + bottom 2-line summary strip."""
    # Upper schematic card
    rbox(cx, Y_SCH, COL_W, H_SCH, fc="white", ec=C_LINE, lw=0.9, r=0.65, z=1)
    # Stage title strip
    rbox(cx, Y_SCH + H_SCH - 3.6, COL_W, 3.6, fc=dev_bg, ec=C_LINE, lw=0.7, r=0.65, z=2)
    ax.text(cx + COL_W / 2.0, Y_SCH + H_SCH - 1.80, f"Step {step_num}: {title}",
            fontsize=F_TITLE, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
    # Compute device pill
    pw = COL_W - 2.0
    rbox(cx + 1.0, Y_SCH + H_SCH - 6.5, pw, 2.4, fc=dev_fc, ec="none", lw=0, r=0.55, z=3)
    ax.text(cx + COL_W / 2.0, Y_SCH + H_SCH - 5.3, dev_label,
            fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=4)

    # Compact bottom 2-line summary strip
    rbox(cx, Y_SUM, COL_W, H_SUM, fc=C_SURF, ec=C_LINE, lw=0.85, r=0.6, z=1)
    ax.add_patch(Rectangle((cx + 0.08, Y_SUM + 0.55), 0.45, H_SUM - 1.10,
                           facecolor=dev_fc, edgecolor="none", zorder=2.5))
    ax.text(cx + 1.15, Y_SUM + H_SUM * 0.68, sum_l1,
            fontsize=F_MED, color=C_BLACK, ha="left", va="center", zorder=3)
    ax.text(cx + 1.15, Y_SUM + H_SUM * 0.28, sum_l2,
            fontsize=F_MED, color=C_BLACK, ha="left", va="center", zorder=3)


# =========================================================================
# STEP 1: Multi-Arch Export & GPU Pool Initialization
# =========================================================================
cx = col_xs[0]
stage_frame(
    cx, 1, "Export & Init", "CPU Export → GPU", C_CPU, C_CPU_L,
    "CSR RRG & timing DAG $G_T$",
    "Seed $r{=}0$ paths ($|\\mathcal{P}_c|{=}1$)"
)

# Three compact FPGA generation chips
chip_w, chip_h, chip_y = 5.6, 4.3, 17.0
for idx, (lbl, xoff) in enumerate([("US", 0.85), ("US+ SLR", 6.95), ("Versal", 13.05)]):
    rbox(cx + xoff, chip_y, chip_w, chip_h, fc=C_SURF, ec=C_LINE, lw=0.7, r=0.35, z=2)
    ax.text(cx + xoff + chip_w / 2.0, chip_y + 3.25, lbl,
            fontsize=F_SMALL - 0.3, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
# Mini grid in US
for r in range(2):
    for c in range(2):
        ax.add_patch(Rectangle((cx + 1.55 + c * 2.25, chip_y + 0.45 + r * 1.05), 1.85, 0.78,
                               facecolor=C_CPU_L, edgecolor=C_TEAL, lw=0.5, zorder=3))
# 2-SLR bars in US+ SLR
rbox(cx + 7.55, chip_y + 1.55, 4.4, 0.82, fc=C_CPU_L, ec=C_TEAL, lw=0.5, r=0.15, z=3)
rbox(cx + 7.55, chip_y + 0.40, 4.4, 0.82, fc=C_CPU_L, ec=C_TEAL, lw=0.5, r=0.15, z=3)
for sx in [cx + 8.45, cx + 9.75, cx + 11.05]:
    ax.plot([sx, sx], [chip_y + 1.22, chip_y + 1.55], color=C_GPU, lw=1.1, zorder=4)
# Mini DAG in Versal
dag = [(cx + 13.85, chip_y + 1.3), (cx + 15.85, chip_y + 2.05), (cx + 15.85, chip_y + 0.55), (cx + 17.85, chip_y + 1.3)]
for a, b in [(0, 1), (0, 2), (1, 3), (2, 3)]:
    ax.plot([dag[a][0], dag[b][0]], [dag[a][1], dag[b][1]],
            color=C_GPU if (a, b) in [(0, 1), (1, 3)] else C_TEAL, lw=1.0, zorder=3)
for i, (dxp, dyp) in enumerate(dag):
    ax.add_patch(Circle((dxp, dyp), 0.32, facecolor=C_GPU if i in (0, 1, 3) else C_CPU, edgecolor="none", zorder=4))

arrow(cx + COL_W / 2.0, 16.9, cx + COL_W / 2.0, 15.0, col=C_CPU, lw=1.15, head=3.5)

# Fixed GPU VRAM block
rbox(cx + 0.9, 8.3, COL_W - 1.8, 6.5, fc=C_GPU_L, ec=C_GPU, lw=0.85, r=0.5, z=2)
ax.text(cx + COL_W / 2.0, 13.5, "GPU VRAM (FEM2)", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
for bx, bw, blbl in [(cx + 1.4, 5.2, "RRG"), (cx + 7.1, 5.3, "DAG $G_T$"), (cx + 12.9, 5.2, "Pool $\\mathcal{P}_c$")]:
    rbox(bx, 9.2, bw, 2.9, fc="white", ec=C_GPU, lw=0.7, r=0.35, z=3)
    ax.text(bx + bw / 2.0, 10.65, blbl, fontsize=F_SMALL - 0.2, color=C_BLACK, ha="center", va="center", zorder=4)


# =========================================================================
# STEP 2: Lock-Free Pricing & GPU Pool Commit
# =========================================================================
cx = col_xs[1]
stage_frame(
    cx, 2, "Parallel Pricing", "GPU Warps + CPU Tail", C_HYB, C_HYB_L,
    "Read-only A* on frozen $S_v$",
    "GPU warps + OpenMP tails"
)

# GPU Parallel A* box
rbox(cx + 0.85, 14.9, 11.4, 6.4, fc=C_GPU_L, ec=C_GPU, lw=0.85, r=0.45, z=2)
ax.text(cx + 6.55, 20.1, "GPU Parallel A*", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
lane_cols = [
    [C_GPU, C_GPU, C_GPU, C_GPU, C_TEAL, C_TEAL],
    [C_GPU, C_GPU, C_CPU, C_TEAL, C_TEAL, C_CPU_L],
]
for r in range(2):
    for c in range(6):
        ax.add_patch(Rectangle((cx + 2.35 + c * 1.42, 16.9 + r * 1.15), 1.15, 0.88,
                               facecolor=lane_cols[r][c], edgecolor="white", lw=0.5, zorder=3))
ax.text(cx + 6.55, 15.75, "Read-only $S_v, q_{i,v}, \\mu_v$", fontsize=F_SMALL - 0.3, color=C_BLACK, ha="center", va="center", zorder=3)

# CPU Tail box
rbox(cx + 13.3, 14.9, 5.35, 6.4, fc=C_CPU_L, ec=C_CPU, lw=0.85, r=0.45, z=2)
ax.text(cx + 15.98, 20.1, "CPU Tail", fontsize=F_SMALL - 0.2, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
for i, bh in enumerate([2.5, 1.7, 1.05]):
    ax.add_patch(Rectangle((cx + 13.95 + i * 1.40, 16.75), 1.05, bh, facecolor=C_CPU, edgecolor="white", lw=0.5, zorder=3))
ax.text(cx + 15.98, 15.75, "OpenMP", fontsize=F_SMALL - 0.4, color=C_BLACK, ha="center", va="center", zorder=3)
arrow(cx + 12.3, 18.1, cx + 13.22, 18.1, col=C_MUTED, lw=1.0, head=2.8)

# Bottom pool commit box
arrow(cx + 6.55, 14.85, cx + 6.55, 13.2, col=C_GPU, lw=1.1, head=3.2)
arrow(cx + 15.98, 14.85, cx + 15.98, 13.2, col=C_CPU, lw=1.05, head=3.2)
rbox(cx + 0.9, 8.3, COL_W - 1.8, 4.7, fc="white", ec=C_GPU, lw=0.85, r=0.45, z=2)
ax.text(cx + COL_W / 2.0, 11.5, "GPU Pool Commit", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
ax.text(cx + COL_W / 2.0, 9.55, "Dedup + evict min-$p$", fontsize=F_SMALL - 0.2, color=C_BLACK, ha="center", va="center", zorder=3)


# =========================================================================
# STEP 3: Wave Sweep & Mean-Field Rebuild
# =========================================================================
cx = col_xs[2]
stage_frame(
    cx, 3, "Wave Sweep", "GPU + CUDA Graph", C_GPU, C_GPU_L,
    "Waves & $T_c$ break symmetry",
    "Pairwise $S_{i,v}$ + Graph MF"
)

# Criticality-Ordered GS Waves
rbox(cx + 0.9, 14.9, COL_W - 1.8, 6.4, fc="white", ec=C_GRID, lw=0.8, r=0.45, z=2)
ax.text(cx + COL_W / 2.0, 20.2, "Criticality-Ordered Waves", fontsize=F_SMALL - 0.1, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
waves = [
    (cx + 1.4,  17.95, 5.4, C_GPU,  "W1 crit"),
    (cx + 7.0,  16.65, 5.4, C_CPU,  "W2 mid"),
    (cx + 12.6, 15.35, 5.5, C_TEAL, "W3 slack"),
]
for wx, wy, ww, wc, wlbl in waves:
    rbox(wx, wy, ww, 1.50, fc=wc, ec="none", lw=0, r=0.3, z=3)
    ax.text(wx + ww / 2.0, wy + 0.75, wlbl, fontsize=F_SMALL - 0.6, fontweight="bold", color="white",
            ha="center", va="center", zorder=4)
arrow(cx + 6.9, 18.6, cx + 7.75, 18.0, col=C_MUTED, lw=0.9, head=2.6)
arrow(cx + 12.5, 17.3, cx + 13.35, 16.7, col=C_MUTED, lw=0.9, head=2.6)

# Bottom left: Simplex sharpening | Bottom right: CUDA Graph MF rebuild
rbox(cx + 0.9, 8.3, 8.9, 5.9, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.45, z=2)
ax.text(cx + 5.35, 13.15, "Simplex $T_c \\downarrow$", fontsize=F_SMALL - 0.2, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
for i, h in enumerate([2.1, 1.55, 1.0]):
    ax.add_patch(Rectangle((cx + 1.45 + i * 0.90, 9.0), 0.72, h, facecolor=[C_GPU, C_CPU, C_TEAL][i], edgecolor="white", lw=0.45, zorder=3))
arrow(cx + 4.45, 10.6, cx + 5.85, 10.6, col=C_GPU, lw=1.05, head=3.0)
for i, h in enumerate([3.0, 0.35, 0.20]):
    ax.add_patch(Rectangle((cx + 6.20 + i * 0.90, 9.0), 0.72, h, facecolor=[C_GPU, C_CPU, C_TEAL][i], edgecolor="white", lw=0.45, zorder=3))

rbox(cx + 10.3, 8.3, 8.3, 5.9, fc=C_GPU_L, ec=C_GPU, lw=0.85, r=0.45, z=2)
ax.text(cx + 14.45, 12.8, "CUDA Graph", fontsize=F_SMALL - 0.1, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
ax.text(cx + 14.45, 10.9, "Rebuild MF", fontsize=F_SMALL - 0.2, color=C_BLACK, ha="center", va="center", zorder=3)
ax.text(cx + 14.45, 9.2, "$S_v, q_{i,v}, S_{i,v}$", fontsize=F_SMALL - 0.2, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)


# =========================================================================
# STEP 4: Decode, Dual Ascent & Closed-Loop STA
# =========================================================================
cx = col_xs[3]
stage_frame(
    cx, 4, "Decode & STA", "GPU Decode + CPU STA", C_HYB, C_HYB_L,
    "Decode $\\hat{k}_c$; escalate $\\mu_v, \\lambda$",
    "Refresh STA criticality $\\gamma_c$"
)

# Top sub-box: GPU Decode & Dual Ascent
rbox(cx + 0.9, 14.9, COL_W - 1.8, 6.4, fc=C_GPU_L, ec=C_GPU, lw=0.85, r=0.45, z=2)
ax.text(cx + COL_W / 2.0, 20.1, "Decode & Dual Ascent", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
rbox(cx + 1.4, 15.65, 7.5, 3.4, fc="white", ec=C_GPU, lw=0.7, r=0.35, z=3)
ax.text(cx + 5.15, 17.95, "$\\hat{k}_c = \\arg\\max p$", fontsize=F_SMALL - 0.5, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.text(cx + 5.15, 16.45, "Exact $\\mathrm{occ}_v$", fontsize=F_SMALL - 0.4, color=C_BLACK, ha="center", va="center", zorder=4)
arrow(cx + 9.0, 17.35, cx + 10.55, 17.35, col=C_GPU, lw=1.05, head=2.8)
rbox(cx + 10.65, 15.65, 7.45, 3.4, fc="white", ec=C_ROSE, lw=0.75, r=0.35, z=3)
ax.text(cx + 14.38, 17.95, "$\\mu_v \\uparrow,\\; \\lambda \\uparrow$", fontsize=F_SMALL - 0.3, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.text(cx + 14.38, 16.45, "AHS ceiling", fontsize=F_SMALL - 0.4, color=C_BLACK, ha="center", va="center", zorder=4)

# Bottom sub-box: CPU Topological STA
arrow(cx + COL_W / 2.0, 14.8, cx + COL_W / 2.0, 13.35, col=C_CPU, lw=1.1, head=3.2)
rbox(cx + 0.9, 8.3, COL_W - 1.8, 4.9, fc=C_CPU_L, ec=C_CPU, lw=0.85, r=0.45, z=2)
ax.text(cx + COL_W / 2.0, 12.25, "CPU Topological STA", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
pts4 = [(cx + 2.4, 9.95), (cx + 5.9, 10.75), (cx + 5.9, 9.15), (cx + 9.4, 9.95)]
for a, b in [(0, 1), (0, 2), (1, 3), (2, 3)]:
    ax.plot([pts4[a][0], pts4[b][0]], [pts4[a][1], pts4[b][1]],
            color=C_GPU if (a, b) in [(0, 1), (1, 3)] else C_TEAL, lw=1.35 if (a, b) in [(0, 1), (1, 3)] else 0.9, zorder=3)
for i, (px4, py4) in enumerate(pts4):
    ax.add_patch(Circle((px4, py4), 0.36, facecolor=C_GPU if i in (0, 1, 3) else C_CPU, edgecolor="white", lw=0.45, zorder=4))
ax.text(cx + 14.3, 9.85, "Update $\\gamma_c$\n& CPD", fontsize=F_SMALL - 0.3, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)


# =========================================================================
# STEP 5: Legalization, Push-Aside & Vivado Signoff
# =========================================================================
cx = col_xs[4]
stage_frame(
    cx, 5, "Legalize & Audit", "CPU L2/L3 → Vivado", C_CPU, C_CPU_L,
    "L2 polish; Push-Aside ($\\mathrm{ov}{\\leq}16$)",
    "L3 trees → Vivado audit"
)

# Top-left: L2 Legalizer
rbox(cx + 0.9, 14.9, 8.6, 6.4, fc="white", ec=C_GRID, lw=0.8, r=0.45, z=2)
ax.text(cx + 5.20, 20.2, "L2 Polish", fontsize=F_SMALL - 0.1, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
ex_x = np.linspace(cx + 1.55, cx + 8.75, 30)
ex_y = 16.0 + 2.9 * np.exp(-0.55 * (ex_x - (cx + 1.55)))
ax.plot([cx + 1.55, cx + 8.85], [16.0, 16.0], color=C_BLACK, lw=0.75, zorder=3)
ax.fill_between(ex_x, 16.0, ex_y, color=C_GPU_L, alpha=0.85, zorder=2.5)
ax.plot(ex_x, ex_y, color=C_GPU, lw=1.7, zorder=4)
ax.scatter([cx + 8.75], [16.0], color=C_GPU, s=20, zorder=5)
ax.text(cx + 6.9, 17.7, "$\\mathrm{ov}{=}0$", fontsize=F_SMALL - 0.2, fontweight="bold", color=C_BLACK, ha="center", zorder=5)

# Top-right: Push-Aside
rbox(cx + 10.4, 14.9, 8.2, 6.4, fc="white", ec=C_GRID, lw=0.8, r=0.45, z=2)
ax.text(cx + 14.5, 20.2, "Push-Aside", fontsize=F_SMALL - 0.1, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)
ax.plot([cx + 11.2, cx + 17.8], [18.6, 18.6], color=C_GPU, lw=1.9, zorder=4)
ax.plot([cx + 11.2, cx + 12.5, cx + 12.5, cx + 16.5, cx + 16.5, cx + 17.8],
        [17.4, 17.4, 16.4, 16.4, 17.4, 17.4], color=C_CPU, lw=1.6, zorder=3)
ax.text(cx + 14.5, 15.65, "Atomic swap", fontsize=F_SMALL - 0.5, color=C_BLACK, ha="center", va="center", zorder=3)
arrow(cx + 9.55, 18.1, cx + 10.35, 18.1, col=C_MUTED, lw=0.9, head=2.6)

# Bottom: L3 Cycle-Free Tree + AMD Vivado Audit
arrow(cx + COL_W / 2.0, 14.8, cx + COL_W / 2.0, 13.35, col=C_CPU, lw=1.1, head=3.2)
rbox(cx + 0.9, 8.3, COL_W - 1.8, 4.9, fc=C_CPU_L, ec=C_CPU, lw=0.85, r=0.45, z=2)

ax0, ay0, sz = cx + 1.8, 9.25, 3.0
amd_tr = Polygon([
    [ax0 + 0.00 * sz, ay0 + 1.00 * sz],
    [ax0 + 1.00 * sz, ay0 + 1.00 * sz],
    [ax0 + 1.00 * sz, ay0 + 0.00 * sz],
    [ax0 + 0.72 * sz, ay0 + 0.28 * sz],
    [ax0 + 0.72 * sz, ay0 + 0.72 * sz],
    [ax0 + 0.28 * sz, ay0 + 0.72 * sz],
], closed=True, facecolor=C_BLACK, edgecolor="none", zorder=4)
amd_bl = Polygon([
    [ax0 + 0.00 * sz, ay0 + 0.00 * sz],
    [ax0 + 0.00 * sz, ay0 + 0.39 * sz],
    [ax0 + 0.28 * sz, ay0 + 0.67 * sz],
    [ax0 + 0.28 * sz, ay0 + 0.28 * sz],
    [ax0 + 0.67 * sz, ay0 + 0.28 * sz],
    [ax0 + 0.39 * sz, ay0 + 0.00 * sz],
], closed=True, facecolor=C_BLACK, edgecolor="none", zorder=4)
ax.add_patch(amd_tr)
ax.add_patch(amd_bl)

ax.text(cx + 5.7, 11.75, "L3 Tree & .dcp", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="left", va="center", zorder=4)
ax.text(cx + 5.7, 9.75, "Vivado Audit", fontsize=F_SMALL, color=C_BLACK, ha="left", va="center", zorder=4)

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/architecture_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/architecture_overview.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved streamlined Figure 2 (architecture_overview.png/.pdf).")
