#!/usr/bin/env python3
"""Generate publication-grade 3-panel Figure 2 (Solver Architecture Overview) for FEMRoute.
Dedicated strictly to Section 3 (Methodology):
  (a) Outer FEM Loop: Dynamic Path Pools & Criticality-Ordered Gauss-Seidel Sweeps (Sec. 3.1-3.2)
  (b) Lock-Free GPU/CPU Pricing Engine, 3-Layer Legalization & Push-Aside Polish (Sec. 3.3)
  (c) Unified Multi-Architecture FEM2 Bridge & Vivado Signoff (Sec. 3.4)
Strict visual unity across ALL figures (Figs. 1-5):
  - Fixed width 10.5 in, Libertinus Sans + STIX math, pure black (#000000) text
  - Strictly 3 unified font sizes: F_LARGE=12.0, F_MED=9.5, F_SMALL=7.8
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon

F_LARGE = 10.5   # bare (a), (b), (c)
F_MED   = 8.4    # card headers
F_SMALL = 6.9    # inner annotations

C_BLACK    = "#1E293B"
C_MUTED    = "#64748B"
C_SURF     = "#FAFBFD"
C_LINE     = "#D8E0EA"
C_GRID     = "#E8EDF3"

C_PETROL   = "#7C8EA6"   # Soft Dusty Slate-Indigo
C_TEAL     = "#9BB2C7"   # Soft Mist-Slate
C_MIST     = "#F1F5F8"   # Pale Cool Wash
C_MIST_MID = "#C4D3E0"   # Soft Light Slate

C_AMBER    = "#5E9E8B"   # Soft Sage-Emerald (primary highlight)
C_AMBER_L  = "#ECF5F2"   # Pale Sage Wash
C_SAGE     = "#C5888A"   # Soft Dusty Rose (accent)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Libertinus Sans", "Linux Biolinum O", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": F_SMALL,
    "text.color": C_BLACK,
})

fig, ax = plt.subplots(figsize=(10.5, 3.35), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(-2.2, 30.8)
ax.axis("off")


def rbox(x, y, w, h, fc="white", ec=C_GRID, lw=0.8, r=0.55, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, col=C_MUTED, lw=1.1, rad=0.0, ls="-", z=5, head=4.2):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=f"-|>,head_length={head},head_width={head*0.58}",
                        color=col, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)


def panel_frame(x, y, w, h, letter):
    rbox(x, y, w, h, fc=C_SURF, ec=C_LINE, lw=0.85, r=0.7, z=0)
    ax.text(x + w / 2.0, y - 1.50, f"({letter})", fontsize=F_LARGE, fontweight="bold",
            color=C_BLACK, va="center", ha="center", zorder=4)


# =========================================================================
# PANEL (a): Outer FEM Loop — Dynamic Path Pools & Annealing (Sec. 3.1-3.2)
# =========================================================================
panel_frame(0.4, 0.5, 32.0, 29.9, "a")

# Top card: Dynamic Path-Simplex Pools & Annealing
rbox(1.4, 15.2, 30.0, 14.3, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(16.4, 28.3, "Dynamic Path Pools (e.g., $P_1$--$P_4$, $|\\mathcal{P}_c| \\leq K$)",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Left mini-chart: High T (diffuse)
ax.text(6.6, 25.9, "High $T$", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.plot([2.5, 10.7], [20.3, 20.3], color=C_LINE, lw=0.8, zorder=2)
bar_cols = [C_AMBER, C_PETROL, C_TEAL, C_MIST_MID]
for i, (h, col) in enumerate(zip([3.7, 2.8, 1.9, 1.0], bar_cols)):
    ax.add_patch(Rectangle((2.85 + i * 1.95, 20.3), 1.62, h,
                           facecolor=col, edgecolor="white", linewidth=0.8, zorder=3))
    ax.text(3.66 + i * 1.95, 19.2, f"$P_{i+1}$", fontsize=F_SMALL, ha="center", color=C_BLACK)

# Center annealing arrow
arrow(11.3, 22.7, 15.0, 22.7, col=C_AMBER, lw=1.45, head=4.0)
ax.text(13.15, 24.3, "$T_c \\downarrow$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
ax.text(13.15, 21.1, "ColGen", fontsize=F_SMALL, color=C_BLACK, ha="center")

# Right mini-chart: Low T (sharp)
ax.text(19.9, 25.9, "Low $T$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center")
ax.plot([15.8, 24.0], [20.3, 20.3], color=C_LINE, lw=0.8, zorder=2)
for i, (h, col) in enumerate(zip([4.6, 0.35, 0.20, 0.12], bar_cols)):
    ax.add_patch(Rectangle((16.15 + i * 1.95, 20.3), 1.62, h,
                           facecolor=col, edgecolor="white", linewidth=0.8, zorder=3))
    ax.text(16.96 + i * 1.95, 19.2, f"$P_{i+1}$", fontsize=F_SMALL, ha="center", color=C_BLACK)

# Mean-field box on right of top card
rbox(24.4, 19.6, 6.2, 6.8, fc=C_MIST, ec=C_PETROL, lw=0.85, r=0.4, z=3)
ax.text(27.5, 24.9, "Mean Field", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center")
ax.text(27.5, 23.0, "$S_v, q_{i,v}$", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text(27.5, 21.1, "$S_{i,v}, \\mu_v$", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")

# Criticality-Temperature Bar at bottom of top card
n_seg = 36
bar_x, bar_w = 2.4, 28.0
c_start = np.array([0.369, 0.620, 0.545])  # Soft Sage-Emerald (#5E9E8B)
c_mid   = np.array([0.608, 0.698, 0.780])  # Soft Mist-Slate (#9BB2C7)
c_end   = np.array([0.486, 0.557, 0.651])  # Soft Dusty Slate-Indigo (#7C8EA6)
for s in range(n_seg):
    t = s / (n_seg - 1)
    rgb = (1 - 2 * t) * c_start + (2 * t) * c_mid if t < 0.5 else (2 - 2 * t) * c_mid + (2 * t - 1) * c_end
    ax.add_patch(Rectangle((bar_x + s * (bar_w / n_seg), 16.05), bar_w / n_seg + 0.06, 1.95,
                           facecolor=rgb, edgecolor="none", zorder=3))
ax.text(bar_x + 0.8, 17.02, "High crit: freeze early", fontsize=F_SMALL, fontweight="bold", color="white", va="center", ha="left", zorder=4)
ax.text(bar_x + bar_w - 0.8, 17.02, "Low crit: yield", fontsize=F_SMALL, fontweight="bold", color="white", va="center", ha="right", zorder=4)

# Bottom card: Criticality-Ordered Gauss-Seidel Waves & AHS
rbox(1.4, 1.4, 30.0, 12.6, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(16.4, 12.8, "Gauss-Seidel Waves & Updates",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

waves = [
    (2.3, 9.1, 8.6, C_AMBER,  "white", "Wave 1 (crit)"),
    (11.6, 6.7, 8.6, C_PETROL, "white", "Wave 2 (mid)"),
    (20.9, 4.3, 9.2, C_TEAL,   "white", "Wave 3 (slack)"),
]
for wx, wy, ww, wc, tc, wlbl in waves:
    rbox(wx, wy, ww, 2.05, fc=wc, ec="none", lw=0, r=0.35, z=3)
    ax.text(wx + ww / 2, wy + 1.02, wlbl, fontsize=F_SMALL, fontweight="bold", color=tc, ha="center", va="center", zorder=4)

arrow(11.0, 9.8, 12.5, 8.8, col=C_MUTED, lw=1.05, head=3.5)
ax.text(12.3, 10.1, "$S_v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
arrow(20.3, 7.4, 21.8, 6.4, col=C_MUTED, lw=1.05, head=3.5)
ax.text(21.6, 7.7, "$S_v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")

# Bottom update badges inside Panel (a)
rbox(2.3, 2.1, 12.4, 2.3, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=3)
ax.text(8.5, 3.25, "Decode $\\hat{k}_c$ & STA", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)

rbox(15.7, 2.1, 14.4, 1.8, fc=C_MIST, ec=C_PETROL, lw=0.8, r=0.35, z=3)
ax.text(22.9, 3.0, "$\\mu_v \\uparrow$ & AHS ($\\lambda$ cap)", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)

arrow(13.5, 15.15, 13.5, 14.05, col=C_PETROL, lw=1.15, head=3.8)
arrow(19.3, 14.05, 19.3, 15.15, col=C_TEAL, lw=1.15, head=3.8)


# =========================================================================
# PANEL (b): Lock-Free GPU/CPU Engine & Legalization (Sec. 3.3)
# =========================================================================
panel_frame(34.2, 0.5, 39.8, 29.9, "b")

# Row 1: Tier-1 GPU & Tier-2 CPU Tail
rbox(35.2, 18.6, 20.6, 10.9, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(45.5, 28.3, "Tier-1: 1,024 CUDA Warps", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")

lane_pattern = [
    [C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_TEAL, C_TEAL],
    [C_PETROL, C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST_MID],
    [C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST_MID, C_MIST, C_MIST],
    [C_AMBER,  C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST, C_MIST],
]
for r in range(4):
    for c in range(8):
        lx = 36.2 + c * 1.15
        ly = 22.1 + r * 1.05
        ax.add_patch(Rectangle((lx, ly), 0.96, 0.84, facecolor=lane_pattern[r][c],
                               edgecolor="white", linewidth=0.5, zorder=3))
ax.text(40.8, 20.1, "32-lane A*", fontsize=F_SMALL, color=C_BLACK, ha="center")

rx, ry = 47.4, 24.15
ax.add_patch(Circle((rx, ry), 0.45, facecolor=C_PETROL, edgecolor="none", zorder=4))
for fy in [26.0, 24.75, 23.50, 22.25]:
    ax.plot([rx + 0.35, 52.3], [ry, fy], color=C_LINE, lw=1.15, zorder=3)
    ax.add_patch(Circle((52.5, fy), 0.36, facecolor=C_TEAL, edgecolor="none", zorder=4))
ax.text(50.2, 20.1, "Read-only RRG", fontsize=F_SMALL, color=C_BLACK, ha="center")

# Tier-2 CPU Tail
rbox(57.4, 18.6, 15.6, 10.9, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(65.2, 28.3, "Tier-2: CPU Tail", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")

for i in range(4):
    cx = 58.3 + i * 1.68
    rbox(cx, 22.5, 1.38, 3.3, fc=C_MIST, ec=C_TEAL, lw=0.75, r=0.22, z=3)
    ax.text(cx + 0.69, 24.15, f"{i+1}", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.text(61.55, 20.1, "OpenMP", fontsize=F_SMALL, color=C_BLACK, ha="center")

for i, bh in enumerate([3.4, 2.55, 1.75, 1.05]):
    ax.add_patch(Rectangle((66.05 + i * 1.45, 22.4), 1.20, bh, facecolor=C_TEAL,
                           edgecolor="white", linewidth=0.8, zorder=3))
ax.text(68.9, 20.1, "Pinned $S_v$", fontsize=F_SMALL, color=C_BLACK, ha="center")

arrow(55.9, 24.15, 57.3, 24.15, col=C_MUTED, lw=1.15, head=3.8)

# Middle connector strip: Lock-Free Pricing -> Pool Update
rbox(35.2, 13.4, 37.8, 3.9, fc=C_MIST, ec=C_PETROL, lw=0.8, r=0.45, z=2)
ax.text(54.1, 15.35, "Pool Update & Atomic Mean-Field Rebuild",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
arrow(45.5, 18.55, 45.5, 17.35, col=C_PETROL, lw=1.15, head=3.8)
arrow(65.2, 18.55, 65.2, 17.35, col=C_MUTED, lw=1.1, head=3.8)

# Row 3: L1 -> L2 Overlap Reduction + Conditional Push-Aside Polish (strict Alg. 1 order!)
rbox(35.2, 1.4, 18.2, 10.6, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(44.3, 10.8, "L1 (FEM) $\\to$ L2 Polish", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")

cx_pts = np.linspace(36.6, 51.8, 50)
cy_pts = 3.75 + 4.95 * np.exp(-0.27 * (cx_pts - 36.6))
ax.plot([36.6, 52.1], [3.75, 3.75], color=C_BLACK, lw=0.85, zorder=3)
ax.plot([36.6, 36.6], [3.75, 9.15], color=C_BLACK, lw=0.85, zorder=3)
ax.plot([47.4, 47.4], [3.75, 9.00], color=C_GRID, lw=0.8, ls=":", zorder=2)

ax.fill_between(cx_pts, 3.75, cy_pts, color=C_AMBER_L, alpha=0.82, zorder=2)
ax.plot(cx_pts, cy_pts, color=C_AMBER, lw=2.1, zorder=4)
ax.scatter([36.8, 47.4, 51.7], [8.55, 4.05, 3.80], color=[C_AMBER, C_PETROL, C_SAGE], s=24, zorder=5)
ax.text(38.0, 8.55, "High", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, va="center")
ax.text(47.4, 5.45, "Low", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
ax.text(51.4, 5.25, "$\\approx 0$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
ax.text(42.0, 2.35, "L1 (FEM)", fontsize=F_SMALL, color=C_BLACK, ha="center")
ax.text(49.7, 2.35, "L2 (opt.)", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")

# Push-Aside Polish (runs after L2, BEFORE L3 import!)
rbox(54.8, 1.4, 18.2, 10.6, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(63.9, 10.8, "Push-Aside (Cond.)", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")

ax.text(58.8, 8.65, "Before", fontsize=F_SMALL, color=C_BLACK, ha="center")
ax.plot([55.9, 61.8], [5.95, 5.95], color=C_TEAL, lw=2.0, zorder=3)
ax.plot([55.9, 57.0, 57.0, 60.7, 60.7, 61.8], [4.65, 4.65, 7.15, 7.15, 4.65, 4.65], color=C_AMBER, lw=2.1, zorder=4)
ax.scatter([55.9, 61.8], [4.65, 4.65], color=C_AMBER, s=14, zorder=5)
ax.scatter([55.9, 61.8], [5.95, 5.95], color=C_TEAL, s=14, zorder=5)

arrow(62.4, 5.95, 65.0, 5.95, col=C_PETROL, lw=1.25, head=3.8)

ax.text(68.9, 8.65, "After", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
ax.plot([65.6, 72.0], [6.40, 6.40], color=C_AMBER, lw=2.2, zorder=4)
ax.plot([65.6, 66.8, 66.8, 70.8, 70.8, 72.0], [5.00, 5.00, 3.85, 3.85, 5.00, 5.00], color=C_TEAL, lw=1.8, zorder=3)
ax.scatter([65.6, 72.0], [6.40, 6.40], color=C_AMBER, s=14, zorder=5)
ax.scatter([65.6, 72.0], [5.00, 5.00], color=C_TEAL, s=14, zorder=5)

ax.text(63.9, 2.35, "Atomic swap $\\to$ L3", fontsize=F_SMALL, color=C_BLACK, ha="center")

arrow(44.3, 13.35, 44.3, 12.05, col=C_PETROL, lw=1.15, head=3.8)
arrow(53.5, 6.7, 54.7, 6.7, col=C_MUTED, lw=1.1, head=3.6)


# =========================================================================
# PANEL (c): Unified Multi-Architecture Bridge & Vivado Signoff (Sec. 3.4)
# =========================================================================
panel_frame(75.8, 0.5, 23.8, 29.9, "c")

rbox(76.8, 13.9, 21.8, 15.6, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(87.7, 28.3, "3 FPGA Generations", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")

# UltraScale
rbox(77.7, 21.4, 9.4, 5.7, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(82.4, 26.1, "UltraScale", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
for r in range(2):
    for c in range(3):
        ax.add_patch(Rectangle((78.75 + c * 2.55, 22.15 + r * 1.50), 2.05, 1.10,
                               facecolor=C_MIST, edgecolor=C_TEAL, lw=0.6, zorder=3))

# UltraScale+ 2-SLR
rbox(88.2, 21.4, 9.5, 5.7, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(92.95, 26.1, "UltraScale+", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
rbox(89.1, 23.90, 7.7, 1.38, fc=C_MIST, ec=C_TEAL, lw=0.65, r=0.2, z=3)
rbox(89.1, 21.90, 7.7, 1.38, fc=C_MIST, ec=C_TEAL, lw=0.65, r=0.2, z=3)
ax.text(92.95, 24.59, "SLR 1", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.text(92.95, 22.59, "SLR 0", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
for sx in [90.35, 91.65, 92.95, 94.25, 95.55]:
    ax.plot([sx, sx], [23.28, 23.90], color=C_AMBER, lw=1.15, zorder=4)

# Versal ACAP
rbox(77.7, 14.7, 20.0, 5.9, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(87.7, 19.65, "Versal ACAP", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")
for c in range(3):
    ax.add_patch(Rectangle((78.9 + c * 2.35, 16.5), 1.75, 2.2,
                           facecolor=C_MIST, edgecolor=C_TEAL, lw=0.65, zorder=3))
ax.text(82.1, 15.5, "RRG", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)

dag_pts = [(89.0, 17.55), (92.0, 18.55), (92.0, 16.55), (95.9, 17.55)]
for (a, b) in [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]:
    col_e = C_AMBER if (a, b) in [(0, 1), (1, 3)] else C_TEAL
    lw_e = 1.3 if (a, b) in [(0, 1), (1, 3)] else 0.9
    ax.plot([dag_pts[a][0], dag_pts[b][0]], [dag_pts[a][1], dag_pts[b][1]], color=col_e, lw=lw_e, zorder=3)
for idx, (dxp, dyp) in enumerate(dag_pts):
    ax.add_patch(Circle((dxp, dyp), 0.37, facecolor=C_AMBER if idx in (0, 1, 3) else C_PETROL,
                        edgecolor="white", lw=0.55, zorder=4))
ax.text(92.4, 15.5, "Timing DAG", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)

# FEM2 Bridge (L3: Import, PIP Trees & Residual Repair)
arrow(87.7, 13.85, 87.7, 12.25, col=C_PETROL, lw=1.2, head=3.8)
rbox(76.8, 8.2, 21.8, 3.95, fc=C_MIST, ec=C_PETROL, lw=0.85, r=0.45, z=2)
ax.text(87.7, 10.85, "L3: FEM2 Bridge", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center")
ax.text(87.7, 9.15, "PIP trees & repair $\\to$ .dcp", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")

# Bottom AMD Vivado Card (authentic black vector arrow mark)
arrow(87.7, 8.15, 87.7, 6.65, col=C_PETROL, lw=1.2, head=3.8)
rbox(76.8, 1.4, 21.8, 5.15, fc="white", ec=C_PETROL, lw=0.95, r=0.5, z=2)

ax0, ay0, sz = 78.6, 2.38, 3.15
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

ax.text(83.2, 4.75, "AMD Vivado", fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="left", va="center")
ax.text(83.2, 3.00, "Route Check & STA", fontsize=F_SMALL, color=C_BLACK, ha="left", va="center")

# Inter-panel pipeline arrows (Panel (b) Push-Aside feeds L3 in Panel (c))
arrow(32.55, 15.5, 34.05, 15.5, col=C_PETROL, lw=1.7, head=5.0)
arrow(73.1, 6.7, 76.6, 10.1, col=C_PETROL, lw=1.6, head=4.8)

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/architecture_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/architecture_overview.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved refocused Figure 2 (architecture_overview.png/.pdf) dedicated to Section 3.")
