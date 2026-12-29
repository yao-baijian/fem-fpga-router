#!/usr/bin/env python3
"""Generate publication-grade 3-panel Figure 1 schematic for GPU-FEMRoute (ICCAD 2027).
Strict visual unity rules:
  - Fixed width 10.5 in (identical to Figs. 2-4 so printed font sizes match 1:1)
  - Bare (a), (b), (c) centered directly beneath each panel (titles in LaTeX caption)
  - Zero equations inside figure, uniform typography, calm Petrol Teal + Warm Amber palette
  - White bar edges, compact aspect ratio with zero hollow space
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "text.color": "#1E293B",
})

# Unified editorial palette across all paper figures
C_INK      = "#1E293B"
C_MUTED    = "#475569"
C_SURF     = "#F7F9FA"
C_LINE     = "#CBD5E1"
C_GRID     = "#E2E8F0"

C_PETROL   = "#1B4D5C"
C_TEAL     = "#4C8E9A"
C_MIST     = "#E6F1F3"
C_MIST_MID = "#A3C6CE"

C_AMBER    = "#D4822A"
C_AMBER_D  = "#A85E18"
C_AMBER_L  = "#FDF2E4"

C_SAGE     = "#2B7A5E"
C_SAGE_L   = "#EAF5F0"

# Standardized figure width = 10.5 in (matches Figs. 2, 3, 4 identically)
fig, ax = plt.subplots(figsize=(10.5, 3.65), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(-2.2, 32.8)
ax.axis("off")

F_SUB  = 12.0  # bare (a), (b), (c) centered below panels (matches ACM Linux Libertine)
F_HDR  = 9.4   # inner card headers
F_BODY = 8.4   # standard labels
F_MINI = 7.5   # compact badges / ticks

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
    # Bare (a)/(b)/(c) centered directly below the panel (no title text!)
    ax.text(x + w / 2.0, y - 1.55, f"({letter})", fontsize=F_SUB, fontweight="bold",
            color="#0F172A", va="center", ha="center", zorder=4)

# =========================================================================
# PANEL (a): Fine-Pitch FPGA Switchbox Fabric & Simplex Annealing
# =========================================================================
panel_frame(0.4, 0.5, 31.4, 31.9, "a")

# Left card: Fine-Pitch 9x8 FPGA CLB/Switchbox Lattice
rbox(1.3, 5.4, 20.8, 26.1, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(11.7, 30.35, "FPGA Switchbox RRG ($K \\leq 6$)", fontsize=F_HDR,
        fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=3)

cols, rows = 9, 8
gx0, gy0 = 2.85, 7.60
dx, dy = 2.22, 3.00

for r in range(rows - 1):
    for c in range(cols - 1):
        bx = gx0 + c * dx + 0.48
        by = gy0 + r * dy + 0.58
        ax.add_patch(Rectangle((bx, by), dx - 0.96, dy - 1.16,
                               facecolor="#F8FAFC", edgecolor="#EDF1F5", lw=0.45, zorder=1.5))

for r in range(rows):
    ty = gy0 + r * dy
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty - 0.08, ty - 0.08], color="#E5E9F0", lw=0.45, zorder=2)
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty + 0.08, ty + 0.08], color="#E5E9F0", lw=0.45, zorder=2)
for c in range(cols):
    tx = gx0 + c * dx
    ax.plot([tx - 0.08, tx - 0.08], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.45, zorder=2)
    ax.plot([tx + 0.08, tx + 0.08], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.45, zorder=2)

for r in range(rows):
    for c in range(cols):
        tx, ty = gx0 + c * dx, gy0 + r * dy
        ax.add_patch(Rectangle((tx - 0.21, ty - 0.21), 0.42, 0.42,
                               facecolor="white", edgecolor="#AEB9C6", lw=0.42, zorder=3))

def pt(c, r, ox=0.0, oy=0.0):
    return gx0 + c * dx + ox, gy0 + r * dy + oy

# Congestion hotspot at (4, 4)
hx, hy = pt(4, 4)
for rad_g, alp in [(1.60, 0.12), (1.08, 0.22), (0.64, 0.36)]:
    ax.add_patch(Circle((hx, hy), rad_g, facecolor=C_AMBER, edgecolor="none", alpha=alp, zorder=3.2))
ax.add_patch(Rectangle((hx - 0.29, hy - 0.29), 0.58, 0.58,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=1.05, zorder=5))
ax.text(hx + 0.55, hy + 0.85, "$S_v > 1$", fontsize=F_BODY, fontweight="bold", color=C_AMBER_D, zorder=7)

# Net 1: Critical 2-sink Steiner tree (Warm Amber)
p1_a = [pt(0,5,0,0.08), pt(4,5,0,0.08), pt(4,2,0,0.08), pt(8,2,0,0.08)]
p1_b = [pt(4,5,0,0.08), pt(4,6,0,0.08), pt(7,6,0,0.08)]
ax.plot([p[0] for p in p1_a], [p[1] for p in p1_a], color=C_AMBER, lw=1.9, solid_capstyle="round", zorder=4.5)
ax.plot([p[0] for p in p1_b], [p[1] for p in p1_b], color=C_AMBER, lw=1.7, solid_capstyle="round", zorder=4.5)
p1_alt1 = [pt(0,5,0,0.08), pt(0,7), pt(7,7), pt(7,6)]
p1_alt2 = [pt(0,5,0,0.08), pt(2,5), pt(2,2), pt(8,2)]
ax.plot([p[0] for p in p1_alt1], [p[1] for p in p1_alt1], color=C_AMBER, lw=0.85, ls="--", alpha=0.52, zorder=4)
ax.plot([p[0] for p in p1_alt2], [p[1] for p in p1_alt2], color=C_AMBER, lw=0.85, ls=":",  alpha=0.52, zorder=4)
ax.add_patch(Circle(pt(4,5,0,0.08), 0.26, facecolor=C_AMBER, edgecolor="white", lw=0.6, zorder=6))

# Net 2: Slack-rich net yielding smoothly (Petrol Teal)
p2_yield = [pt(0,2,0,-0.08), pt(4,2,-0.10,-0.08), pt(4,5,-0.10,-0.08), pt(8,5,0,-0.08)]
ax.plot([p[0] for p in p2_yield], [p[1] for p in p2_yield], color=C_TEAL, lw=0.90, ls="--", alpha=0.55, zorder=4)
p2_detour = [pt(0,2,0,-0.08), pt(1,2,0,-0.08), pt(1,0,0,-0.08), pt(6,0,0,-0.08), pt(6,5,0,-0.08), pt(8,5,0,-0.08)]
ax.plot([p[0] for p in p2_detour], [p[1] for p in p2_detour], color=C_PETROL, lw=1.8, solid_capstyle="round", zorder=4.4)

# Background net
p3 = [pt(1,6), pt(3,6), pt(3,1), pt(5,1)]
ax.plot([p[0] for p in p3], [p[1] for p in p3], color=C_MIST_MID, lw=1.15, alpha=0.85, zorder=3.6)

# Pin badges
for (px, py), lbl, col in [
    (pt(0,5), "$S_1$", C_AMBER),
    (pt(8,2), "$T_{1a}$", C_AMBER),
    (pt(7,6), "$T_{1b}$", C_AMBER),
    (pt(0,2), "$S_2$", C_PETROL),
    (pt(8,5), "$T_2$", C_PETROL),
]:
    ax.add_patch(Circle((px, py), 0.62, facecolor=col, edgecolor="white", lw=0.8, zorder=6))
    ax.text(px, py, lbl, fontsize=5.8, fontweight="bold", color="white", ha="center", va="center", zorder=7)

# Compact in-card legend strip
ax.plot([2.2, 3.8], [6.25, 6.25], color=C_AMBER, lw=1.9, zorder=5)
ax.text(4.15, 6.25, "Critical tree", fontsize=F_MINI, color=C_INK, va="center")
ax.plot([12.2, 13.8], [6.25, 6.25], color=C_PETROL, lw=1.8, zorder=5)
ax.text(14.15, 6.25, "Slack-rich yield", fontsize=F_MINI, color=C_INK, va="center")

# Right card: Simplex Annealing Column (bars with white edges!)
sx0 = 22.9
rbox(sx0, 5.4, 8.0, 26.1, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(sx0 + 4.0, 30.35, "Simplex", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=3)

ax.text(sx0 + 4.0, 27.6, "High $T$\n(explore)", fontsize=F_MINI, color=C_MUTED, ha="center", va="center")
ax.plot([sx0 + 0.65, sx0 + 7.35], [20.4, 20.4], color=C_LINE, lw=0.8, zorder=2)
bar_cols = [C_AMBER, C_PETROL, C_TEAL, C_MIST_MID]
for i, (h, col) in enumerate(zip([3.7, 2.85, 1.95, 1.05], bar_cols)):
    ax.add_patch(Rectangle((sx0 + 0.85 + i*1.58, 20.4), 1.38, h,
                           facecolor=col, edgecolor="white", linewidth=0.8, zorder=3))
    ax.text(sx0 + 1.54 + i*1.58, 19.35, f"$P_{i+1}$", fontsize=F_MINI, ha="center", color=C_MUTED)

arrow(sx0 + 4.0, 18.2, sx0 + 4.0, 15.6, col=C_AMBER, lw=1.3)
ax.text(sx0 + 4.6, 16.9, "$T_c \\downarrow$", fontsize=F_BODY, fontweight="bold", color=C_AMBER_D, va="center")

ax.text(sx0 + 4.0, 14.1, "Low $T$\n(commit)", fontsize=F_MINI, fontweight="bold", color=C_INK, ha="center", va="center")
ax.plot([sx0 + 0.65, sx0 + 7.35], [7.2, 7.2], color=C_LINE, lw=0.8, zorder=2)
for i, (h, col) in enumerate(zip([4.9, 0.35, 0.20, 0.12], bar_cols)):
    ax.add_patch(Rectangle((sx0 + 0.85 + i*1.58, 7.2), 1.38, h,
                           facecolor=col, edgecolor="white", linewidth=0.8, zorder=3))
    ax.text(sx0 + 1.54 + i*1.58, 6.15, f"$P_{i+1}$", fontsize=F_MINI, ha="center", color=C_MUTED)

# Bottom Criticality-Temperature Bar
rbox(1.3, 1.4, 29.6, 3.1, fc="white", ec=C_GRID, lw=0.75, r=0.45, z=1)
n_seg = 36
bar_x, bar_w = 2.0, 28.2
c_start = np.array([0.831, 0.510, 0.165])
c_mid   = np.array([0.298, 0.557, 0.604])
c_end   = np.array([0.106, 0.302, 0.361])
for s in range(n_seg):
    t = s / (n_seg - 1)
    rgb = (1-2*t)*c_start + (2*t)*c_mid if t < 0.5 else (2-2*t)*c_mid + (2*t-1)*c_end
    ax.add_patch(Rectangle((bar_x + s*(bar_w/n_seg), 2.05), bar_w/n_seg + 0.06, 1.80,
                           facecolor=rgb, edgecolor="none", zorder=3))
ax.text(bar_x + 0.55, 2.95, "High crit: freeze early", fontsize=6.9, fontweight="bold", color="white", va="center", ha="left", zorder=4)
ax.text(bar_x + bar_w - 0.55, 2.95, "Low crit: yield smoothly", fontsize=6.9, fontweight="bold", color="white", va="center", ha="right", zorder=4)

# =========================================================================
# PANEL (b): Lock-Free GPU Engine & Legalization
# =========================================================================
panel_frame(33.7, 0.5, 40.2, 31.9, "b")

# Row 1: Tier-1 GPU & Tier-2 CPU Tail
rbox(34.7, 21.1, 20.1, 9.5, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(44.75, 29.45, "Tier-1: 1,024 CUDA Warps", fontsize=8.6, fontweight="bold", color=C_PETROL, ha="center", va="center")

lane_pattern = [
    [C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_PETROL, C_TEAL, C_TEAL],
    [C_PETROL, C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST_MID],
    [C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST_MID, C_MIST, C_MIST],
    [C_AMBER,  C_PETROL, C_PETROL, C_TEAL, C_TEAL, C_MIST_MID, C_MIST, C_MIST],
]
for r in range(4):
    for c in range(8):
        lx = 35.7 + c * 1.13
        ly = 23.95 + r * 0.98
        ax.add_patch(Rectangle((lx, ly), 0.95, 0.78, facecolor=lane_pattern[r][c],
                               edgecolor="white", linewidth=0.5, zorder=3))
ax.text(40.2, 22.45, "32 lanes / warp", fontsize=F_MINI, color=C_MUTED, ha="center")

rx, ry = 46.8, 25.85
ax.add_patch(Circle((rx, ry), 0.44, facecolor=C_PETROL, edgecolor="none", zorder=4))
for fy in [27.55, 26.40, 25.25, 24.10]:
    ax.plot([rx + 0.35, 51.6], [ry, fy], color=C_LINE, lw=1.1, zorder=3)
    ax.add_patch(Circle((51.8, fy), 0.35, facecolor=C_TEAL, edgecolor="none", zorder=4))
ax.text(49.5, 22.45, "Read-only RRG", fontsize=F_MINI, color=C_MUTED, ha="center")

# Tier-2 CPU Tail
rbox(56.4, 21.1, 15.8, 9.5, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(64.3, 29.45, "Tier-2: CPU Tail (<1%)", fontsize=8.6, fontweight="bold", color=C_PETROL, ha="center", va="center")

for i in range(4):
    cx = 57.2 + i * 1.72
    rbox(cx, 24.45, 1.40, 2.85, fc=C_MIST, ec=C_TEAL, lw=0.75, r=0.22, z=3)
    ax.text(cx + 0.70, 25.88, f"C{i+1}", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=4)
ax.text(60.55, 22.45, "OpenMP", fontsize=F_MINI, color=C_MUTED, ha="center")

for i, bh in enumerate([3.0, 2.25, 1.55, 0.95]):
    ax.add_patch(Rectangle((65.15 + i*1.45, 24.35), 1.22, bh, facecolor=C_TEAL,
                           edgecolor="white", linewidth=0.8, zorder=3))
ax.text(68.0, 22.45, "LPT sort", fontsize=F_MINI, color=C_MUTED, ha="center")

arrow(54.85, 25.85, 56.35, 25.85, col=C_MUTED, lw=1.1, head=3.8)

# Row 2: Criticality-Ordered Gauss-Seidel Waves
rbox(34.7, 11.7, 37.5, 8.0, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(35.8, 18.6, "Criticality-Ordered Gauss-Seidel Waves", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="left", va="center")

waves = [
    (35.8, 15.25, 8.3, C_AMBER,  "white", "Wave 1 (crit)"),
    (45.9, 13.85, 8.3, C_PETROL, "white", "Wave 2 (mid)"),
    (56.0, 12.45, 8.3, C_TEAL,   "white", "Wave 3 (slack)"),
]
for wx, wy, ww, wc, tc, wlbl in waves:
    rbox(wx, wy, ww, 1.90, fc=wc, ec="none", lw=0, r=0.35, z=3)
    ax.text(wx + ww/2, wy + 0.95, wlbl, fontsize=F_MINI, fontweight="bold", color=tc, ha="center", va="center", zorder=4)

arrow(44.2, 16.15, 45.8, 14.85, col=C_MUTED, lw=1.05, head=3.5)
ax.text(45.15, 16.45, "$S_v$", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")
arrow(54.3, 14.75, 55.9, 13.45, col=C_MUTED, lw=1.05, head=3.5)
ax.text(55.25, 15.05, "$S_v$", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")

rbox(65.9, 12.5, 5.3, 4.8, fc=C_MIST, ec=C_PETROL, lw=0.85, r=0.4, z=3)
ax.text(68.55, 15.7, "$\\mu_v \\uparrow$", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=4)
ax.text(68.55, 13.65, "HUS", fontsize=F_MINI, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=4)
arrow(64.4, 13.4, 65.8, 14.2, col=C_PETROL, lw=1.05, head=3.6)

arrow(44.75, 21.05, 44.75, 19.75, col=C_PETROL, lw=1.1, head=3.8)
arrow(64.3, 21.05, 64.3, 19.75, col=C_MUTED, lw=1.05, head=3.8)

# Clean feedback loop tucked inside top border of Panel (b)
ax.plot([71.2, 73.1, 73.1, 44.75], [14.9, 14.9, 31.45, 31.45], color=C_MUTED, lw=0.95, ls="--", zorder=3)
arrow(44.75, 31.45, 44.75, 30.65, col=C_MUTED, lw=0.95, ls="--", head=3.6)

# Row 3: 3-Layer Overlap Collapse + Atomic Push-Aside
rbox(34.7, 1.4, 18.2, 8.9, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(43.8, 9.25, "3-Layer Overlap Collapse", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center")

cx_pts = np.linspace(36.1, 51.3, 50)
cy_pts = 3.35 + 4.45 * np.exp(-0.27 * (cx_pts - 36.1))
ax.plot([36.1, 51.6], [3.35, 3.35], color=C_MUTED, lw=0.85, zorder=3)
ax.plot([36.1, 36.1], [3.35, 8.20], color=C_MUTED, lw=0.85, zorder=3)
ax.plot([46.4, 46.4], [3.35, 8.05], color=C_GRID, lw=0.8, ls=":", zorder=2)
ax.plot([49.3, 49.3], [3.35, 8.05], color=C_GRID, lw=0.8, ls=":", zorder=2)

ax.fill_between(cx_pts, 3.35, cy_pts, color=C_AMBER_L, alpha=0.82, zorder=2)
ax.plot(cx_pts, cy_pts, color=C_AMBER, lw=2.1, zorder=4)
ax.scatter([36.3, 46.4, 51.2], [7.65, 3.63, 3.35], color=[C_AMBER, C_PETROL, C_SAGE], s=22, zorder=5)
ax.text(36.9, 7.65, "324k", fontsize=F_MINI, fontweight="bold", color=C_AMBER_D, va="center")
ax.text(46.4, 4.55, "~15", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")
ax.text(51.2, 4.45, "0", fontsize=F_BODY, fontweight="bold", color=C_SAGE, ha="center")
ax.text(41.2, 2.25, "L1: FEM (99.99%)", fontsize=F_MINI, color=C_MUTED, ha="center")
ax.text(47.8, 2.25, "L2", fontsize=F_MINI, color=C_MUTED, ha="center")
ax.text(50.6, 2.25, "L3", fontsize=F_MINI, fontweight="bold", color=C_SAGE, ha="center")

# Atomic Push-Aside Polish
rbox(54.1, 1.4, 18.1, 8.9, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(63.15, 9.25, "Atomic Push-Aside Polish", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center")

ax.text(58.0, 7.6, "Before", fontsize=F_MINI, color=C_MUTED, ha="center")
ax.plot([55.1, 61.0], [5.45, 5.45], color=C_TEAL, lw=2.0, zorder=3)
ax.plot([55.1, 56.2, 56.2, 59.9, 59.9, 61.0], [4.15, 4.15, 6.70, 6.70, 4.15, 4.15], color=C_AMBER, lw=2.1, zorder=4)
ax.scatter([55.1, 61.0], [4.15, 4.15], color=C_AMBER, s=14, zorder=5)
ax.scatter([55.1, 61.0], [5.45, 5.45], color=C_TEAL, s=14, zorder=5)

arrow(61.6, 5.45, 64.2, 5.45, col=C_PETROL, lw=1.25, head=3.8)

ax.text(68.1, 7.6, "After (0 err)", fontsize=F_MINI, fontweight="bold", color=C_INK, ha="center")
ax.plot([64.8, 71.2], [5.65, 5.65], color=C_AMBER, lw=2.2, zorder=4)
ax.plot([64.8, 66.0, 66.0, 70.0, 70.0, 71.2], [4.25, 4.25, 3.25, 3.25, 4.25, 4.25], color=C_TEAL, lw=1.8, zorder=3)
ax.scatter([64.8, 71.2], [5.65, 5.65], color=C_AMBER, s=14, zorder=5)
ax.scatter([64.8, 71.2], [4.25, 4.25], color=C_TEAL, s=14, zorder=5)

ax.text(63.15, 2.25, "Critical straightens · Victim safe", fontsize=F_MINI, color=C_MUTED, ha="center")

arrow(43.8, 11.65, 43.8, 10.35, col=C_MUTED, lw=1.1, head=3.8)
arrow(52.95, 5.85, 54.05, 5.85, col=C_MUTED, lw=1.1, head=3.6)

# =========================================================================
# PANEL (c): Multi-Architecture Bridge & Signoff
# =========================================================================
panel_frame(75.8, 0.5, 23.8, 31.9, "c")

rbox(76.8, 14.8, 21.8, 16.7, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(87.7, 30.35, "3 FPGA Generations", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center")

# UltraScale
rbox(77.7, 22.9, 9.4, 6.0, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(82.4, 27.9, "UltraScale", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")
for r in range(2):
    for c in range(3):
        ax.add_patch(Rectangle((78.75 + c*2.55, 23.65 + r*1.60), 2.05, 1.15,
                               facecolor=C_MIST, edgecolor=C_TEAL, lw=0.6, zorder=3))

# UltraScale+ 2-SLR
rbox(88.2, 22.9, 9.5, 6.0, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(92.95, 27.9, "UltraScale+", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")
rbox(89.1, 25.55, 7.7, 1.40, fc=C_MIST, ec=C_TEAL, lw=0.65, r=0.2, z=3)
rbox(89.1, 23.45, 7.7, 1.40, fc=C_MIST, ec=C_TEAL, lw=0.65, r=0.2, z=3)
ax.text(92.95, 26.25, "SLR 1", fontsize=6.2, fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=4)
ax.text(92.95, 24.15, "SLR 0", fontsize=6.2, fontweight="bold", color=C_PETROL, ha="center", va="center", zorder=4)
for sx in [90.35, 91.65, 92.95, 94.25, 95.55]:
    ax.plot([sx, sx], [24.85, 25.55], color=C_AMBER, lw=1.15, zorder=4)

# Versal ACAP + EDIF STA
rbox(77.7, 15.7, 20.0, 6.4, fc=C_SURF, ec=C_LINE, lw=0.75, r=0.35, z=2)
ax.text(87.7, 21.1, "Versal ACAP + EDIF STA", fontsize=F_MINI, fontweight="bold", color=C_PETROL, ha="center")
for c in range(3):
    ax.add_patch(Rectangle((78.9 + c*2.35, 17.55), 1.75, 2.45,
                           facecolor=C_MIST, edgecolor=C_TEAL, lw=0.65, zorder=3))
ax.text(82.1, 16.55, "15.4M nodes", fontsize=6.4, color=C_MUTED, ha="center", va="center", zorder=4)

dag_pts = [(89.0, 18.6), (92.0, 19.75), (92.0, 17.45), (95.9, 18.6)]
for (a, b) in [(0,1), (0,2), (1,3), (2,3), (1,2)]:
    col_e = C_AMBER if (a, b) in [(0,1), (1,3)] else C_TEAL
    lw_e = 1.3 if (a, b) in [(0,1), (1,3)] else 0.9
    ax.plot([dag_pts[a][0], dag_pts[b][0]], [dag_pts[a][1], dag_pts[b][1]], color=col_e, lw=lw_e, zorder=3)
for idx, (dxp, dyp) in enumerate(dag_pts):
    ax.add_patch(Circle((dxp, dyp), 0.39, facecolor=C_AMBER if idx in (0,1,3) else C_PETROL,
                        edgecolor="white", lw=0.55, zorder=4))
ax.text(92.4, 16.55, "Timing DAG", fontsize=6.4, color=C_MUTED, ha="center", va="center", zorder=4)

# Unified FEM2 Bridge
arrow(87.7, 14.75, 87.7, 12.95, col=C_PETROL, lw=1.2, head=3.8)
rbox(76.8, 8.7, 21.8, 4.15, fc=C_MIST, ec=C_PETROL, lw=0.85, r=0.45, z=2)
ax.text(87.7, 11.45, "Unified FEM2 Bridge", fontsize=F_HDR, fontweight="bold", color=C_PETROL, ha="center", va="center")
ax.text(87.7, 9.75, "Locked start.dcp $\\leftrightarrow$ GPU", fontsize=F_MINI, color=C_TEAL, ha="center", va="center")

# Vivado 2023.2 Zero-Assist Signoff
arrow(87.7, 8.65, 87.7, 6.95, col=C_SAGE, lw=1.2, head=3.8)
rbox(76.8, 1.4, 21.8, 5.45, fc=C_SAGE_L, ec=C_SAGE, lw=0.95, r=0.5, z=2)
ax.add_patch(Circle((79.9, 4.12), 1.45, facecolor=C_SAGE, edgecolor="none", zorder=3))
ax.plot([79.15, 79.72, 80.85], [4.12, 3.50, 4.85], color="white", lw=1.9,
        solid_capstyle="round", solid_joinstyle="round", zorder=4)
ax.text(82.3, 5.0, "Vivado 2023.2 Signoff", fontsize=F_HDR, fontweight="bold", color=C_INK, ha="left", va="center")
ax.text(82.3, 3.15, "41/41 Legal · 0 Err · 0 Assist", fontsize=F_MINI, fontweight="bold", color=C_SAGE, ha="left", va="center")

# Inter-panel pipeline arrows
arrow(31.95, 16.5, 33.55, 16.5, col=C_PETROL, lw=1.7, head=5.0)
arrow(74.05, 16.5, 75.65, 16.5, col=C_PETROL, lw=1.7, head=5.0)

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/architecture_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/architecture_overview.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved standardized Figure 1 (10.5 in, bare bottom (a)/(b)/(c)).")
