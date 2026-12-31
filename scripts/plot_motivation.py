#!/usr/bin/env python3
"""Generate clean, minimal single-column 2-row Figure 1 (Motivation & Running Example) for FEMRoute.
Width 5.25 in (printed in 3.33 in ACM \columnwidth -> exact 0.634x scale, matching 10.5 in -> 6.7 in
double-column figures so all printed font sizes across Figs. 1-5 are 100% identical!).
Zero nested gray wrapper boxes: pure white editorial canvas with exact 1:1 physical square switchbox grid (a)
and crisp state diagram + 4-sided framed Conflict Penalty plot with X/Y grid background (b).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

F_LARGE = 10.5   # bare (a), (b)
F_MED   = 8.4    # panel headers
F_SMALL = 6.9    # annotations / axis ticks

C_BLACK    = "#1E293B"
C_MUTED    = "#64748B"
C_LINE     = "#CBD5E1"
C_GRID     = "#E5EBF2"

C_PETROL   = "#7C8EA6"   # Soft Dusty Slate-Indigo (Net 2 / secondary)
C_TEAL     = "#9CB0C4"   # Soft Mist-Slate (alt path / accent)
C_AMBER    = "#5E9E8B"   # Soft Sage-Emerald (Net 1 critical / primary)
C_AMBER_L  = "#ECF5F2"   # Pale Sage Wash
C_SAGE     = "#5E9E8B"   # Soft Sage-Emerald
C_CORAL    = "#C5888A"   # Soft Dusty Rose (conflict badge)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Libertinus Sans", "Linux Biolinum O", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": F_SMALL,
    "text.color": C_BLACK,
})

# Exact 1:1 physical aspect ratio: x in [0, 100], y in [-1.0, 75.5] -> y_span = 76.5
FIG_W = 5.25
Y_MIN, Y_MAX = -1.0, 75.5
Y_SPAN = Y_MAX - Y_MIN
FIG_H = FIG_W * (Y_SPAN / 100.0)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(Y_MIN, Y_MAX)
ax.set_aspect("equal", adjustable="box")
ax.axis("off")


def rbox(x, y, w, h, fc="white", ec=C_LINE, lw=0.8, r=0.8, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, col=C_MUTED, lw=1.15, rad=0.0, ls="-", z=5, head=4.0, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=f"{style},head_length={head},head_width={head*0.58}",
                        color=col, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)


# =========================================================================
# TOP PANEL (a): Exact Square-Grid Switchbox Contention (clean white canvas)
# =========================================================================
ax.text(50.0, 73.2, "Switchbox Contention",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Compact 7x5 switchbox grid (6x4 EXACT physical square tiles: dx == dy == 5.45!)
cols, rows = 7, 5
step = 5.45
grid_w = (cols - 1) * step  # 32.70
grid_h = (rows - 1) * step  # 21.80
gx0 = 9.0
gy0 = 47.4
dx = dy = step

# Exact square CLB tiles (subtle outline only, pure white interior)
tile_pad = 0.85
for r in range(rows - 1):
    for c in range(cols - 1):
        bx = gx0 + c * dx + tile_pad
        by = gy0 + r * dy + tile_pad
        ax.add_patch(Rectangle((bx, by), dx - 2 * tile_pad, dy - 2 * tile_pad,
                               facecolor="#FAFCFE", edgecolor="#E6ECF2", lw=0.5, zorder=1.5))

# Dual routing channels (symmetric in X and Y)
ch_off = 0.14
for r in range(rows):
    ty = gy0 + r * dy
    ax.plot([gx0, gx0 + grid_w], [ty - ch_off, ty - ch_off], color="#E3E8EF", lw=0.45, zorder=2)
    ax.plot([gx0, gx0 + grid_w], [ty + ch_off, ty + ch_off], color="#E3E8EF", lw=0.45, zorder=2)
for c in range(cols):
    tx = gx0 + c * dx
    ax.plot([tx - ch_off, tx - ch_off], [gy0, gy0 + grid_h], color="#E3E8EF", lw=0.45, zorder=2)
    ax.plot([tx + ch_off, tx + ch_off], [gy0, gy0 + grid_h], color="#E3E8EF", lw=0.45, zorder=2)

# Square switchboxes
sb_half = 0.48
for r in range(rows):
    for c in range(cols):
        tx, ty = gx0 + c * dx, gy0 + r * dy
        ax.add_patch(Rectangle((tx - sb_half, ty - sb_half), 2 * sb_half, 2 * sb_half,
                               facecolor="white", edgecolor="#AEB9C6", lw=0.45, zorder=3))


def pt(c, r, ox=0.0, oy=0.0):
    return gx0 + c * dx + ox, gy0 + r * dy + oy


# Shared trunk u between (1,3) and (2,3)
ux, uy = pt(1.5, 3)
ax.add_patch(Rectangle((ux - 2.35, uy - 0.58), 4.70, 1.16,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=0.75, alpha=0.90, zorder=3.3))
ax.text(ux, uy + 2.75, "Trunk $u$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

# Contention wire v at (3, 2)
hx, hy = pt(3, 2)
for rad_g, alp in [(3.0, 0.13), (2.0, 0.23), (1.2, 0.36)]:
    ax.add_patch(Circle((hx, hy), rad_g, facecolor=C_AMBER, edgecolor="none", alpha=alp, zorder=3.2))
ax.add_patch(Rectangle((hx - 0.72, hy - 0.72), 1.44, 1.44,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=1.05, zorder=5))
ax.text(hx + 5.1, hy, "Wire $v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

# Net 1: Critical 2-sink Steiner tree
p1_a = [pt(0, 3, 0, ch_off), pt(3, 3, 0, ch_off), pt(3, 1, 0, ch_off), pt(6, 1, 0, ch_off)]
p1_b = [pt(3, 3, 0, ch_off), pt(3, 4, 0, ch_off), pt(5, 4, 0, ch_off)]
ax.plot([p[0] for p in p1_a], [p[1] for p in p1_a], color=C_AMBER, lw=2.0, solid_capstyle="round", zorder=4.5)
ax.plot([p[0] for p in p1_b], [p[1] for p in p1_b], color=C_AMBER, lw=1.85, solid_capstyle="round", zorder=4.5)
p1_alt = [pt(0, 3, 0, ch_off), pt(2, 3), pt(2, 1), pt(6, 1)]
ax.plot([p[0] for p in p1_alt], [p[1] for p in p1_alt], color=C_AMBER, lw=1.25, ls=(0, (3.0, 2.0)), alpha=0.85, zorder=4)
ax.add_patch(Circle(pt(3, 3, 0, ch_off), 0.70, facecolor=C_AMBER, edgecolor="white", lw=0.6, zorder=6))

# Net 2: Slack-rich net s2(0,1) -> t2(6,3)
p2_direct = [pt(0, 1, 0, -ch_off), pt(3, 1, -0.26, -ch_off), pt(3, 3, -0.26, -ch_off), pt(6, 3, 0, -ch_off)]
ax.plot([p[0] for p in p2_direct], [p[1] for p in p2_direct], color=C_TEAL, lw=1.35, ls=(0, (3.0, 2.0)), alpha=0.92, zorder=4)
p2_detour = [pt(0, 1, 0, -ch_off), pt(1, 1, 0, -ch_off), pt(1, 0, 0, -ch_off),
             pt(5, 0, 0, -ch_off), pt(5, 3, 0, -ch_off), pt(6, 3, 0, -ch_off)]
ax.plot([p[0] for p in p2_detour], [p[1] for p in p2_detour], color=C_PETROL, lw=1.95, solid_capstyle="round", zorder=4.4)

# Exact physical circles for pin badges
for (px, py), lbl, col in [
    (pt(0, 3), "$s_1$", C_AMBER),
    (pt(6, 1), "$t_1$", C_AMBER),
    (pt(5, 4), "$t'_1$", C_AMBER),
    (pt(0, 1), "$s_2$", C_PETROL),
    (pt(6, 3), "$t_2$", C_PETROL),
]:
    ax.add_patch(Circle((px, py), 2.05, facecolor=col, edgecolor="white", lw=0.8, zorder=6))
    ax.text(px, py - 0.06, lbl, fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=7)

# Clean frameless right-hand legend (zero nested gray boxes!)
lx0 = 56.5
ax.plot([lx0, lx0 + 5.4], [66.2, 66.2], color=C_AMBER, lw=2.0, zorder=4)
ax.text(lx0 + 7.0, 66.2, "Net 1 (critical)", fontsize=F_SMALL, color=C_BLACK, va="center")

ax.plot([lx0, lx0 + 5.4], [62.2, 62.2], color=C_PETROL, lw=1.95, zorder=4)
ax.text(lx0 + 7.0, 62.2, "Net 2 (slack-rich)", fontsize=F_SMALL, color=C_BLACK, va="center")

ax.plot([lx0, lx0 + 5.4], [58.2, 58.2], color=C_TEAL, lw=1.35, ls=(0, (3.0, 2.0)), zorder=4)
ax.text(lx0 + 7.0, 58.2, "Alt. candidate", fontsize=F_SMALL, color=C_BLACK, va="center")

ax.plot([lx0, 92.5], [55.2, 55.2], color=C_GRID, lw=0.75, zorder=2)
ax.text(lx0, 52.6, "$u$: shared (0 clash)", fontsize=F_SMALL, color=C_BLACK, ha="left", va="center")
ax.text(lx0, 49.4, "$v$: cross-net clash", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="left", va="center")

# Panel (a) label
ax.text(50.0, 42.8, "(a)", fontsize=F_LARGE, fontweight="bold", color=C_BLACK, va="center", ha="center")


# =========================================================================
# BOTTOM PANEL (b): Discrete vs. Mean-Field + Framed Conflict Penalty Plot
# =========================================================================
# Left half: Discrete vs. Mean-Field (only the 4 crisp state cards, zero outer/mid wrapper boxes!)
ax.text(24.8, 37.8, "Discrete vs. Mean-Field",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Top row: Discrete parallel (oscillate)
ax.text(24.8, 34.0, "Discrete parallel (oscillate)",
        fontsize=F_SMALL, fontweight="bold", color=C_MUTED, ha="center", va="center", zorder=3)

rbox(2.5, 22.0, 18.2, 9.8, fc="white", ec=C_CORAL, lw=0.9, r=0.65, z=3)
ax.text(11.6, 29.8, "Collide", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([4.4, 18.8], [26.2, 26.2], color=C_AMBER, lw=2.0, zorder=4)
ax.plot([4.4, 18.8], [25.0, 25.0], color=C_PETROL, lw=2.0, zorder=4)
ax.add_patch(Circle((11.6, 25.6), 1.45, facecolor=C_CORAL, edgecolor="white", lw=0.7, zorder=5))
ax.text(11.6, 25.6, "$\\times$", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=6)

arrow(21.4, 28.0, 28.2, 28.0, col=C_CORAL, lw=1.1, head=3.5)
arrow(28.2, 25.4, 21.4, 25.4, col=C_CORAL, lw=1.1, head=3.5)

rbox(28.9, 22.0, 18.2, 9.8, fc="white", ec=C_LINE, lw=0.9, r=0.65, z=3)
ax.text(38.0, 29.8, "Swap", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([30.8, 33.2, 33.2, 42.8, 42.8, 45.2], [26.0, 26.0, 28.0, 28.0, 26.0, 26.0], color=C_AMBER, lw=1.7, zorder=4)
ax.plot([30.8, 33.2, 33.2, 42.8, 42.8, 45.2], [25.5, 25.5, 23.5, 23.5, 25.5, 25.5], color=C_PETROL, lw=1.7, zorder=4)

# Bottom row: Mean-field waves (T_1 < T_2)
ax.text(24.8, 18.6, "Mean-field waves ($T_1 < T_2$)",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

rbox(2.5, 5.8, 18.2, 10.6, fc="white", ec=C_TEAL, lw=0.9, r=0.65, z=3)
ax.text(11.6, 14.5, "Fractional", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.add_patch(Rectangle((5.8, 7.1), 4.2, 4.8, facecolor=C_AMBER, edgecolor="white", lw=0.8, zorder=4))
ax.add_patch(Rectangle((13.2, 7.1), 4.2, 4.8, facecolor=C_PETROL, edgecolor="white", lw=0.8, zorder=4))
ax.text(7.9, 9.5, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)
ax.text(15.3, 9.5, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)

arrow(21.4, 11.1, 28.2, 11.1, col=C_PETROL, lw=1.35, head=4.0)
ax.text(24.8, 8.4, "Wave", fontsize=F_SMALL - 0.3, fontweight="bold", color=C_BLACK, ha="center")

rbox(28.9, 5.8, 18.2, 10.6, fc="white", ec=C_SAGE, lw=0.95, r=0.65, z=3)
ax.text(38.0, 14.5, "Resolved", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([30.8, 45.2], [11.1, 11.1], color=C_AMBER, lw=2.1, zorder=4)
ax.plot([30.8, 33.2, 33.2, 42.8, 42.8, 45.2], [8.9, 8.9, 7.0, 7.0, 8.9, 8.9], color=C_PETROL, lw=1.9, zorder=4)

# Right half: Conflict Penalty Plot (4-sided box frame + X/Y grid background, NO outer card!)
ax.text(78.2, 37.8, "Conflict Penalty",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

px0, px1 = 60.5, 96.5
py0, py1 = 9.0, 34.0
YMAX = 0.55

def map_x(q): return px0 + q * (px1 - px0)
def map_y(val): return py0 + (val / YMAX) * (py1 - py0)

# 4-sided box frame + subtle X/Y grid background
ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0,
                       facecolor="white", edgecolor="#64748B", lw=0.75, zorder=1.8))
for qg in [0.25, 0.50, 0.75]:
    xx = map_x(qg)
    ax.plot([xx, xx], [py0, py1], color=C_GRID, lw=0.55, zorder=2.0)
for yg in [0.125, 0.25, 0.375, 0.50]:
    yy = map_y(yg)
    ax.plot([px0, px1], [yy, yy], color=C_GRID, lw=0.55, zorder=2.0)
ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0,
                       facecolor="none", edgecolor="#64748B", lw=0.75, zorder=5.2))

for yv, ylbl in [(0.25, "0.25"), (0.50, "0.50")]:
    yy = map_y(yv)
    ax.plot([px0 - 0.55, px0], [yy, yy], color="#64748B", lw=0.7, zorder=5.2)
    ax.text(px0 - 1.0, yy, ylbl, fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")
ax.text(px0 - 1.0, py0, "0", fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")

for qv in [0.0, 0.5, 1.0]:
    xx = map_x(qv)
    ax.plot([xx, xx], [py0, py0 - 0.6], color="#64748B", lw=0.7, zorder=5.2)
    ax.text(xx, py0 - 1.9, f"{qv:.1f}", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text((px0 + px1) / 2.0, 4.3, "$q_{1,v}$ (fixed $q_{2,v}=0.5$)",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text(53.2, (py0 + py1) / 2.0, "Penalty",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", rotation=90)

# Vertical marker at q_{1,v} = 0.5 (S_v = 1)
ax.plot([map_x(0.5), map_x(0.5)], [py0, py1], color=C_AMBER, lw=0.95, ls="--", alpha=0.85, zorder=2.8)
ax.text(map_x(0.5), py1 + 1.25, "$S_v = 1$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center")

qs = np.linspace(0.0, 1.0, 120)
phi_pair = 0.5 * qs
hinge = np.maximum(0.0, qs - 0.5) ** 2

ax.plot(map_x(qs), map_y(hinge), color=C_MUTED, lw=1.7, ls="--", zorder=4)
ax.plot(map_x(qs), map_y(phi_pair), color=C_PETROL, lw=2.2, zorder=4.5)

ax.scatter([map_x(0.5)], [map_y(0.25)], color=C_AMBER, edgecolor="white", s=46, lw=0.9, zorder=6)
ax.scatter([map_x(0.5)], [map_y(0.0)], color=C_MUTED, edgecolor="white", s=38, lw=0.8, zorder=6)

# Clean frameless slope callouts
ax.text(map_x(0.20), map_y(0.305), "Slope $=0.5$",
        fontsize=F_SMALL - 0.1, fontweight="bold", color=C_BLACK, ha="center", va="center")
arrow(map_x(0.37), map_y(0.292), map_x(0.475), map_y(0.258), col=C_AMBER, lw=0.95, head=2.9)

ax.text(map_x(0.31), map_y(0.058), "Slope $=0$",
        fontsize=F_SMALL - 0.1, color=C_BLACK, ha="center", va="center")
arrow(map_x(0.435), map_y(0.044), map_x(0.480), map_y(0.012), col=C_MUTED, lw=0.9, head=2.9)

# Clean upper-left legend inside plot border
rbox(61.3, 28.1, 13.0, 5.2, fc="white", ec=C_GRID, lw=0.6, r=0.45, z=4.8, alpha=0.96)
ax.plot([62.0, 64.9], [31.9, 31.9], color=C_PETROL, lw=2.0, zorder=5)
ax.text(65.7, 31.9, "$\\Phi_{\\mathrm{pair}}$", fontsize=F_SMALL - 0.1, color=C_BLACK, va="center", zorder=5)
ax.plot([62.0, 64.9], [29.4, 29.4], color=C_MUTED, lw=1.5, ls="--", zorder=5)
ax.text(65.7, 29.4, "$(S_v{-}1)_+^2$", fontsize=F_SMALL - 0.1, color=C_BLACK, va="center", zorder=5)

# Panel (b) label
ax.text(50.0, 0.5, "(b)", fontsize=F_LARGE, fontweight="bold", color=C_BLACK, va="center", ha="center")

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/motivation_example.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/motivation_example.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved clean frameless Figure 1 (motivation_example.png/.pdf).")
