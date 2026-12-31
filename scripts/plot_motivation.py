#!/usr/bin/env python3
"""Generate publication-grade 2-panel Figure 1 (Motivation & Running Example) for FEMRoute.
Strict visual unity across ALL figures (Figs. 1-5):
  - Fixed width 10.5 in (identical 1:1 printed scale)
  - Libertinus Sans + STIX math, pure black (#000000) text on light backgrounds
  - Strictly 3 unified font sizes: F_LARGE=12.0, F_MED=9.5, F_SMALL=7.8
  - Cohesive Petrol Teal / Warm Amber / Slate palette, zero overlapping text
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

F_LARGE = 12.0   # bare (a), (b)
F_MED   = 9.5    # card headers
F_SMALL = 7.8    # annotations / axis ticks

C_BLACK    = "#000000"
C_MUTED    = "#475569"
C_SURF     = "#F7F9FA"
C_LINE     = "#CBD5E1"
C_GRID     = "#E2E8F0"

C_PETROL   = "#1B4D5C"
C_TEAL     = "#4C8E9A"
C_MIST     = "#E6F1F3"
C_MIST_MID = "#A3C6CE"

C_AMBER    = "#D4822A"
C_AMBER_L  = "#FDF2E4"
C_SAGE     = "#2B7A5E"
C_CORAL    = "#B94A3E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Libertinus Sans", "Linux Biolinum O", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": F_SMALL,
    "text.color": C_BLACK,
})

fig, ax = plt.subplots(figsize=(10.5, 2.75), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(-2.1, 24.4)
ax.axis("off")


def rbox(x, y, w, h, fc="white", ec=C_GRID, lw=0.8, r=0.55, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, col=C_MUTED, lw=1.1, rad=0.0, ls="-", z=5, head=4.0, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=f"{style},head_length={head},head_width={head*0.58}",
                        color=col, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)


def panel_frame(x, y, w, h, letter):
    rbox(x, y, w, h, fc=C_SURF, ec=C_LINE, lw=0.85, r=0.7, z=0)
    ax.text(x + w / 2.0, y - 1.45, f"({letter})", fontsize=F_LARGE, fontweight="bold",
            color=C_BLACK, va="center", ha="center", zorder=4)


# =========================================================================
# PANEL (a): Two-Net Switchbox Contention & Intra-Net Sharing
# =========================================================================
panel_frame(0.4, 0.4, 41.2, 23.6, "a")

rbox(1.4, 1.3, 39.2, 21.8, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(21.0, 21.9, "Switchbox Contention & Sharing",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

cols, rows = 9, 7
gx0, gy0 = 4.2, 4.45
dx, dy = 4.20, 2.58

# CLB tiles
for r in range(rows - 1):
    for c in range(cols - 1):
        bx = gx0 + c * dx + 0.65
        by = gy0 + r * dy + 0.42
        ax.add_patch(Rectangle((bx, by), dx - 1.30, dy - 0.84,
                               facecolor="#F8FAFC", edgecolor="#EDF1F5", lw=0.45, zorder=1.5))

# Dual routing channels
for r in range(rows):
    ty = gy0 + r * dy
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty - 0.08, ty - 0.08], color="#E5E9F0", lw=0.48, zorder=2)
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty + 0.08, ty + 0.08], color="#E5E9F0", lw=0.48, zorder=2)
for c in range(cols):
    tx = gx0 + c * dx
    ax.plot([tx - 0.08, tx - 0.08], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.48, zorder=2)
    ax.plot([tx + 0.08, tx + 0.08], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.48, zorder=2)

# Switchboxes
for r in range(rows):
    for c in range(cols):
        tx, ty = gx0 + c * dx, gy0 + r * dy
        ax.add_patch(Rectangle((tx - 0.28, ty - 0.22), 0.56, 0.44,
                               facecolor="white", edgecolor="#AEB9C6", lw=0.45, zorder=3))


def pt(c, r, ox=0.0, oy=0.0):
    return gx0 + c * dx + ox, gy0 + r * dy + oy


# Shared trunk u at (2, 4) — both branches of Net 1 share u cleanly
ux, uy = pt(2, 4)
ax.add_patch(Rectangle((ux - 1.35, uy - 0.30), 2.70, 0.60,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=0.75, alpha=0.85, zorder=3.3))
ax.text(ux, uy + 1.02, "Trunk $u$ (shared)", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_LINE, lw=0.55, alpha=0.96))

# Contention wire v at (4, 3) — single branch s1->t1 meets Net 2
hx, hy = pt(4, 3)
for rad_g, alp in [(1.85, 0.12), (1.22, 0.22), (0.72, 0.36)]:
    ax.add_patch(Circle((hx, hy), rad_g, facecolor=C_AMBER, edgecolor="none", alpha=alp, zorder=3.2))
ax.add_patch(Rectangle((hx - 0.38, hy - 0.30), 0.76, 0.60,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=1.1, zorder=5))
ax.text(hx + 2.55, hy, "Wire $v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_AMBER, lw=0.7, alpha=0.96))

# Net 1: Critical 2-sink Steiner tree (Warm Amber)
p1_a = [pt(0, 4, 0, 0.08), pt(4, 4, 0, 0.08), pt(4, 2, 0, 0.08), pt(8, 2, 0, 0.08)]
p1_b = [pt(4, 4, 0, 0.08), pt(4, 5, 0, 0.08), pt(7, 5, 0, 0.08)]
ax.plot([p[0] for p in p1_a], [p[1] for p in p1_a], color=C_AMBER, lw=2.1, solid_capstyle="round", zorder=4.5)
ax.plot([p[0] for p in p1_b], [p[1] for p in p1_b], color=C_AMBER, lw=1.9, solid_capstyle="round", zorder=4.5)
p1_alt = [pt(0, 4, 0, 0.08), pt(2, 4), pt(2, 2), pt(8, 2)]
ax.plot([p[0] for p in p1_alt], [p[1] for p in p1_alt], color=C_AMBER, lw=0.9, ls="--", alpha=0.55, zorder=4)
ax.add_patch(Circle(pt(4, 4, 0, 0.08), 0.34, facecolor=C_AMBER, edgecolor="white", lw=0.65, zorder=6))

# Net 2: Slack-rich net (direct congested candidate dashed + detour solid Petrol Teal)
p2_direct = [pt(0, 2, 0, -0.08), pt(4, 2, -0.14, -0.08), pt(4, 4, -0.14, -0.08), pt(8, 4, 0, -0.08)]
ax.plot([p[0] for p in p2_direct], [p[1] for p in p2_direct], color=C_TEAL, lw=1.1, ls="--", alpha=0.72, zorder=4)
p2_detour = [pt(0, 2, 0, -0.08), pt(1, 2, 0, -0.08), pt(1, 0, 0, -0.08),
             pt(6, 0, 0, -0.08), pt(6, 4, 0, -0.08), pt(8, 4, 0, -0.08)]
ax.plot([p[0] for p in p2_detour], [p[1] for p in p2_detour], color=C_PETROL, lw=2.0, solid_capstyle="round", zorder=4.4)

# Pin badges
for (px, py), lbl, col in [
    (pt(0, 4), "$s_1$", C_AMBER),
    (pt(8, 2), "$t_1$", C_AMBER),
    (pt(7, 5), "$t_1'$", C_AMBER),
    (pt(0, 2), "$s_2$", C_PETROL),
    (pt(8, 4), "$t_2$", C_PETROL),
]:
    ax.add_patch(Circle((px, py), 0.96, facecolor=col, edgecolor="white", lw=0.85, zorder=6))
    ax.text(px, py, lbl, fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=7)

# Compact legend strip at bottom of Panel (a)
ax.plot([3.2, 5.5], [2.45, 2.45], color=C_AMBER, lw=2.1, zorder=5)
ax.text(6.1, 2.45, "Net 1 (critical)", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([16.5, 18.8], [2.45, 2.45], color=C_PETROL, lw=2.0, zorder=5)
ax.text(19.4, 2.45, "Net 2 (detour)", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([29.8, 32.1], [2.45, 2.45], color=C_TEAL, lw=1.1, ls="--", zorder=5)
ax.text(32.7, 2.45, "Alt. path", fontsize=F_SMALL, color=C_BLACK, va="center")


# =========================================================================
# PANEL (b): Discrete Oscillation vs. Pairwise Mean-Field Separation
# =========================================================================
panel_frame(43.4, 0.4, 56.2, 23.6, "b")

# Left sub-card: Discrete Lockstep vs. Mean-Field Cooling
rbox(44.4, 1.3, 27.6, 21.8, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(58.2, 21.9, "Discrete vs. Mean-Field",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Top sub-box: Discrete Parallel Ping-Pong
rbox(45.4, 12.1, 25.6, 8.5, fc=C_SURF, ec=C_LINE, lw=0.7, r=0.45, z=2)
ax.text(58.2, 19.4, "Discrete parallel: lockstep oscillation",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# State t: both on v (conflict!)
rbox(46.4, 13.0, 9.6, 5.1, fc="white", ec=C_CORAL, lw=0.8, r=0.35, z=3)
ax.text(51.2, 17.1, "Round $t$: collide", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([47.4, 55.0], [15.2, 15.2], color=C_AMBER, lw=2.0, zorder=4)
ax.plot([47.4, 55.0], [14.6, 14.6], color=C_PETROL, lw=2.0, zorder=4)
ax.add_patch(Circle((51.2, 14.9), 0.72, facecolor=C_CORAL, edgecolor="white", lw=0.7, zorder=5))
ax.text(51.2, 14.9, "$\\times$", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=6)

# Bidirectional swap arrow
arrow(56.3, 16.0, 59.9, 16.0, col=C_CORAL, lw=1.1, head=3.5)
arrow(59.9, 14.7, 56.3, 14.7, col=C_CORAL, lw=1.1, head=3.5)

# State t+1: both detour (ping-pong!)
rbox(60.2, 13.0, 9.8, 5.1, fc="white", ec=C_LINE, lw=0.8, r=0.35, z=3)
ax.text(65.1, 17.1, "Round $t{+}1$: swap", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([61.2, 62.6, 62.6, 67.6, 67.6, 69.0], [15.0, 15.0, 16.1, 16.1, 15.0, 15.0], color=C_AMBER, lw=1.7, zorder=4)
ax.plot([61.2, 62.6, 62.6, 67.6, 67.6, 69.0], [14.8, 14.8, 13.7, 13.7, 14.8, 14.8], color=C_PETROL, lw=1.7, zorder=4)

# Bottom sub-box: Mean-field + Timing-aware Cooling
rbox(45.4, 2.2, 25.6, 8.8, fc=C_MIST, ec=C_TEAL, lw=0.8, r=0.45, z=2)
ax.text(58.2, 9.8, "Mean-field + $T_1 < T_2$ cooling",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Fractional state q1 = q2 = 0.5
rbox(46.4, 3.1, 9.6, 5.4, fc="white", ec=C_TEAL, lw=0.8, r=0.35, z=3)
ax.text(51.2, 7.55, "$q_{1,v} = q_{2,v} = 0.5$", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
# Mini bars showing 0.5/0.5 on v
ax.add_patch(Rectangle((48.2, 3.75), 2.2, 2.4, facecolor=C_AMBER, edgecolor="white", lw=0.7, zorder=4))
ax.add_patch(Rectangle((51.8, 3.75), 2.2, 2.4, facecolor=C_PETROL, edgecolor="white", lw=0.7, zorder=4))
ax.text(49.3, 4.95, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)
ax.text(52.9, 4.95, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)

arrow(56.3, 5.8, 59.9, 5.8, col=C_PETROL, lw=1.35, head=4.0)
ax.text(58.1, 7.0, "$T_c \\downarrow$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")

# Converged clean separation
rbox(60.2, 3.1, 9.8, 5.4, fc="white", ec=C_SAGE, lw=0.9, r=0.35, z=3)
ax.text(65.1, 7.55, "Net 1 locks $v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([61.2, 69.0], [5.85, 5.85], color=C_AMBER, lw=2.1, zorder=4)
ax.plot([61.2, 62.6, 62.6, 67.6, 67.6, 69.0], [4.70, 4.70, 3.70, 3.70, 4.70, 4.70], color=C_PETROL, lw=1.9, zorder=4)

# Right sub-card: Quantitative 1D Penalty Curve (Hinge vs. Pairwise Expectation)
rbox(73.1, 1.3, 25.5, 21.8, fc="white", ec=C_GRID, lw=0.75, r=0.5, z=1)
ax.text(85.85, 21.9, "Conflict Penalty at $S_v = 1$",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Embedded plot coordinates inside right card: x in [77.0, 96.8], y in [5.4, 19.6]
px0, px1 = 77.0, 96.6
py0, py1 = 5.3, 19.4

def map_x(q): return px0 + q * (px1 - px0)
def map_y(val): return py0 + val * (py1 - py0)

# Axes
ax.plot([px0, px1], [py0, py0], color=C_BLACK, lw=0.9, zorder=3)
ax.plot([px0, px0], [py0, py1], color=C_BLACK, lw=0.9, zorder=3)

# Light gridlines
for yv in [0.25, 0.5, 0.75, 1.0]:
    yy = map_y(yv)
    ax.plot([px0, px1], [yy, yy], color=C_GRID, lw=0.55, ls=":", zorder=2)
    ax.text(px0 - 0.55, yy, f"{yv:.2f}" if yv == 0.25 else f"{yv:.1f}",
            fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")
ax.text(px0 - 0.55, py0, "0", fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")

for qv in [0.0, 0.5, 1.0]:
    xx = map_x(qv)
    ax.plot([xx, xx], [py0, py0 - 0.35], color=C_BLACK, lw=0.8, zorder=3)
    ax.text(xx, py0 - 1.05, f"{qv:.1f}", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text((px0 + px1) / 2.0, 2.55, "Symmetric net prob. $q_{1,v} = q_{2,v} = q$",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text(74.1, (py0 + py1) / 2.0, "Penalty at $v$",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", rotation=90)

# Vertical marker at q = 0.5 (S_v = 1)
ax.plot([map_x(0.5), map_x(0.5)], [py0, py1], color=C_AMBER, lw=0.95, ls="--", alpha=0.85, zorder=2.5)
ax.text(map_x(0.5), py1 + 0.65, "$S_v = 1$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center")

# Curves:
qs = np.linspace(0.0, 1.0, 120)
phi_pair = qs ** 2
hinge = np.maximum(0.0, 2.0 * qs - 1.0) ** 2

ax.plot(map_x(qs), map_y(hinge), color=C_MUTED, lw=1.8, ls="--", zorder=4)
ax.plot(map_x(qs), map_y(phi_pair), color=C_PETROL, lw=2.3, zorder=4.5)

# Highlight q=0.5 operating points
ax.scatter([map_x(0.5)], [map_y(0.25)], color=C_AMBER, edgecolor="white", s=44, lw=0.9, zorder=6)
ax.scatter([map_x(0.5)], [map_y(0.0)], color=C_MUTED, edgecolor="white", s=34, lw=0.8, zorder=6)

# Tangent cue at q = 0.5 (slope = 0.5 per net)
q_tan = np.array([0.32, 0.68])
y_tan = 0.25 + 1.0 * (q_tan - 0.5)
ax.plot(map_x(q_tan), map_y(y_tan), color=C_AMBER, lw=1.35, zorder=5)

# Clean non-overlapping annotations
ax.text(map_x(0.45), map_y(0.55), "$\\Phi_{\\mathrm{pair}}=0.25$\n$\\partial/\\partial q = 0.5$",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc=C_AMBER_L, ec=C_AMBER, lw=0.65))
arrow(map_x(0.43), map_y(0.43), map_x(0.49), map_y(0.27), col=C_AMBER, lw=0.95, head=3.2)

ax.text(map_x(0.84), map_y(0.08), "Hinge $= 0$",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
arrow(map_x(0.67), map_y(0.075), map_x(0.52), map_y(0.012), col=C_MUTED, lw=0.9, head=3.0)

# Upper-left legend inside plot (matches paper figure standard!)
ax.plot([77.8, 79.8], [18.55, 18.55], color=C_PETROL, lw=2.2, zorder=5)
ax.text(80.3, 18.55, "$\\Phi_{\\mathrm{pair}}(v)$", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([77.8, 79.8], [16.95, 16.95], color=C_MUTED, lw=1.7, ls="--", zorder=5)
ax.text(80.3, 16.95, "$(S_v{-}1)_+^2$", fontsize=F_SMALL, color=C_BLACK, va="center")

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/motivation_example.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/motivation_example.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved Figure 1 (motivation_example.png/.pdf).")
