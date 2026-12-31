#!/usr/bin/env python3
"""Generate publication-grade single-column 2-row Figure 1 (Motivation & Running Example) for FEMRoute.
Width 5.25 in (printed in 3.33 in ACM \columnwidth -> exact 0.634x scale, matching 10.5 in -> 6.7 in
double-column figures so all printed font sizes across Figs. 1-5 are 100% identical!).
  - Top (a): Two-Net Switchbox Contention & Intra-Net Sharing
  - Bottom (b): Left = Discrete Lockstep vs. Mean-Field Waves; Right = Exact Penalty Slice (q_{2,v}=0.5)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

F_LARGE = 10.5   # bare (a), (b)
F_MED   = 8.4    # card headers
F_SMALL = 6.9    # annotations / axis ticks

C_BLACK    = "#1E293B"
C_MUTED    = "#64748B"
C_SURF     = "#FAFBFD"
C_LINE     = "#D8E0EA"
C_GRID     = "#E8EDF3"

C_PETROL   = "#7C8EA6"   # Soft Dusty Slate-Indigo (Net 2 / secondary)
C_TEAL     = "#9CB0C4"   # Soft Mist-Slate (alt path / accent)
C_MIST     = "#F1F5F8"   # Pale Cool Wash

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

fig, ax = plt.subplots(figsize=(5.25, 5.15), dpi=300)
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(-2.6, 97.5)
ax.axis("off")


def rbox(x, y, w, h, fc="white", ec=C_GRID, lw=0.8, r=1.0, z=2, ls="-", alpha=1.0):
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


def panel_frame(x, y, w, h, letter):
    rbox(x, y, w, h, fc=C_SURF, ec=C_LINE, lw=0.85, r=1.3, z=0)
    ax.text(x + w / 2.0, y - 2.4, f"({letter})", fontsize=F_LARGE, fontweight="bold",
            color=C_BLACK, va="center", ha="center", zorder=4)


# =========================================================================
# TOP PANEL (a): Two-Net Switchbox Contention & Intra-Net Sharing
# =========================================================================
panel_frame(0.8, 53.0, 98.4, 43.8, "a")
rbox(2.6, 54.8, 94.8, 40.2, fc="white", ec=C_GRID, lw=0.75, r=0.9, z=1)
ax.text(50.0, 92.6, "Switchbox Contention & Intra-Net Sharing",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

cols, rows = 9, 7
gx0, gy0 = 9.0, 61.0
dx, dy = 10.25, 4.75

# CLB tiles
for r in range(rows - 1):
    for c in range(cols - 1):
        bx = gx0 + c * dx + 1.55
        by = gy0 + r * dy + 0.78
        ax.add_patch(Rectangle((bx, by), dx - 3.10, dy - 1.56,
                               facecolor="#F8FAFC", edgecolor="#EDF1F5", lw=0.45, zorder=1.5))

# Dual routing channels
for r in range(rows):
    ty = gy0 + r * dy
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty - 0.14, ty - 0.14], color="#E5E9F0", lw=0.48, zorder=2)
    ax.plot([gx0, gx0 + (cols - 1) * dx], [ty + 0.14, ty + 0.14], color="#E5E9F0", lw=0.48, zorder=2)
for c in range(cols):
    tx = gx0 + c * dx
    ax.plot([tx - 0.16, tx - 0.16], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.48, zorder=2)
    ax.plot([tx + 0.16, tx + 0.16], [gy0, gy0 + (rows - 1) * dy], color="#E5E9F0", lw=0.48, zorder=2)

# Switchboxes
for r in range(rows):
    for c in range(cols):
        tx, ty = gx0 + c * dx, gy0 + r * dy
        ax.add_patch(Rectangle((tx - 0.65, ty - 0.42), 1.30, 0.84,
                               facecolor="white", edgecolor="#AEB9C6", lw=0.45, zorder=3))


def pt(c, r, ox=0.0, oy=0.0):
    return gx0 + c * dx + ox, gy0 + r * dy + oy


# Shared trunk u at (2, 4)
ux, uy = pt(2, 4)
ax.add_patch(Rectangle((ux - 3.1, uy - 0.55), 6.2, 1.10,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=0.75, alpha=0.85, zorder=3.3))
ax.text(ux, uy + 1.95, "Trunk $u$ (shared)", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_LINE, lw=0.55, alpha=0.96))

# Contention wire v at (4, 3)
hx, hy = pt(4, 3)
for rad_g, alp in [(3.6, 0.12), (2.4, 0.22), (1.45, 0.36)]:
    ax.add_patch(Circle((hx, hy), rad_g, facecolor=C_AMBER, edgecolor="none", alpha=alp, zorder=3.2))
ax.add_patch(Rectangle((hx - 0.90, hy - 0.56), 1.80, 1.12,
                       facecolor=C_AMBER_L, edgecolor=C_AMBER, lw=1.1, zorder=5))
ax.text(hx + 6.2, hy, "Wire $v$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK,
        ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_AMBER, lw=0.7, alpha=0.96))

# Net 1: Critical 2-sink Steiner tree
p1_a = [pt(0, 4, 0, 0.14), pt(4, 4, 0, 0.14), pt(4, 2, 0, 0.14), pt(8, 2, 0, 0.14)]
p1_b = [pt(4, 4, 0, 0.14), pt(4, 5, 0, 0.14), pt(7, 5, 0, 0.14)]
ax.plot([p[0] for p in p1_a], [p[1] for p in p1_a], color=C_AMBER, lw=2.1, solid_capstyle="round", zorder=4.5)
ax.plot([p[0] for p in p1_b], [p[1] for p in p1_b], color=C_AMBER, lw=1.9, solid_capstyle="round", zorder=4.5)
p1_alt = [pt(0, 4, 0, 0.14), pt(2, 4), pt(2, 2), pt(8, 2)]
ax.plot([p[0] for p in p1_alt], [p[1] for p in p1_alt], color=C_AMBER, lw=1.35, ls=(0, (3.2, 2.0)), alpha=0.85, zorder=4)
ax.add_patch(Circle(pt(4, 4, 0, 0.14), 0.78, facecolor=C_AMBER, edgecolor="white", lw=0.65, zorder=6))

# Net 2: Slack-rich net
p2_direct = [pt(0, 2, 0, -0.14), pt(4, 2, -0.32, -0.14), pt(4, 4, -0.32, -0.14), pt(8, 4, 0, -0.14)]
ax.plot([p[0] for p in p2_direct], [p[1] for p in p2_direct], color=C_TEAL, lw=1.40, ls=(0, (3.2, 2.0)), alpha=0.90, zorder=4)
p2_detour = [pt(0, 2, 0, -0.14), pt(1, 2, 0, -0.14), pt(1, 0, 0, -0.14),
             pt(6, 0, 0, -0.14), pt(6, 4, 0, -0.14), pt(8, 4, 0, -0.14)]
ax.plot([p[0] for p in p2_detour], [p[1] for p in p2_detour], color=C_PETROL, lw=2.0, solid_capstyle="round", zorder=4.4)

# Pin badges (circle aspect in data coords: x spans 100 over 5.25 in, y spans 100.1 over 5.15 in -> ~1:1!)
for (px, py), lbl, col in [
    (pt(0, 4), "$s_1$", C_AMBER),
    (pt(8, 2), "$t_1$", C_AMBER),
    (pt(7, 5), "$t'_1$", C_AMBER),
    (pt(0, 2), "$s_2$", C_PETROL),
    (pt(8, 4), "$t_2$", C_PETROL),
]:
    ax.add_patch(Circle((px, py), 2.35, facecolor=col, edgecolor="white", lw=0.85, zorder=6))
    ax.text(px, py - 0.08, lbl, fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=7)

# Compact bottom legend strip inside Panel (a)
ax.plot([8.0, 13.5], [57.1, 57.1], color=C_AMBER, lw=2.1, zorder=5)
ax.text(14.8, 57.1, "Net 1 (critical)", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([41.0, 46.5], [57.1, 57.1], color=C_PETROL, lw=2.0, zorder=5)
ax.text(47.8, 57.1, "Net 2 (detour)", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([73.0, 78.5], [57.1, 57.1], color=C_TEAL, lw=1.35, ls=(0, (3.2, 2.0)), zorder=5)
ax.text(79.8, 57.1, "Alt. path", fontsize=F_SMALL, color=C_BLACK, va="center")


# =========================================================================
# BOTTOM PANEL (b): Discrete vs. Mean-Field + Exact Penalty Slice
# =========================================================================
panel_frame(0.8, 2.2, 98.4, 44.5, "b")

# Left sub-card: Discrete Lockstep vs. Mean-Field Waves
rbox(2.6, 4.0, 49.4, 40.9, fc="white", ec=C_GRID, lw=0.75, r=0.9, z=1)
ax.text(27.3, 42.5, "Discrete vs. Mean-Field",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

# Top sub-box: Discrete Parallel Ping-Pong
rbox(4.4, 24.4, 45.8, 15.8, fc=C_SURF, ec=C_LINE, lw=0.7, r=0.8, z=2)
ax.text(27.3, 38.0, "Discrete parallel: lockstep swap",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

rbox(6.0, 26.0, 17.5, 9.6, fc="white", ec=C_CORAL, lw=0.8, r=0.65, z=3)
ax.text(14.75, 33.7, "Round $t$: collide", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([7.8, 21.7], [30.1, 30.1], color=C_AMBER, lw=2.0, zorder=4)
ax.plot([7.8, 21.7], [28.9, 28.9], color=C_PETROL, lw=2.0, zorder=4)
ax.add_patch(Circle((14.75, 29.5), 1.45, facecolor=C_CORAL, edgecolor="white", lw=0.7, zorder=5))
ax.text(14.75, 29.5, "$\\times$", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=6)

arrow(24.0, 31.8, 30.5, 31.8, col=C_CORAL, lw=1.1, head=3.5)
arrow(30.5, 29.3, 24.0, 29.3, col=C_CORAL, lw=1.1, head=3.5)

rbox(31.0, 26.0, 17.6, 9.6, fc="white", ec=C_LINE, lw=0.8, r=0.65, z=3)
ax.text(39.8, 33.7, "Round $t{+}1$: swap", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([32.8, 35.2, 35.2, 44.4, 44.4, 46.8], [29.8, 29.8, 31.8, 31.8, 29.8, 29.8], color=C_AMBER, lw=1.7, zorder=4)
ax.plot([32.8, 35.2, 35.2, 44.4, 44.4, 46.8], [29.4, 29.4, 27.4, 27.4, 29.4, 29.4], color=C_PETROL, lw=1.7, zorder=4)

# Bottom sub-box: Mean-field + Criticality-Ordered Waves
rbox(4.4, 5.6, 45.8, 16.8, fc=C_MIST, ec=C_TEAL, lw=0.8, r=0.8, z=2)
ax.text(27.3, 20.1, "Mean-field ($E_{\\mathrm{dir}} < E_{\\mathrm{det}}$, $T_1 < T_2$)",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

rbox(6.0, 7.2, 17.5, 10.6, fc="white", ec=C_TEAL, lw=0.8, r=0.65, z=3)
ax.text(14.75, 15.9, "$q_{1,v} = q_{2,v} = 0.5$", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", zorder=4)
ax.add_patch(Rectangle((9.2, 8.5), 4.0, 4.7, facecolor=C_AMBER, edgecolor="white", lw=0.7, zorder=4))
ax.add_patch(Rectangle((16.2, 8.5), 4.0, 4.7, facecolor=C_PETROL, edgecolor="white", lw=0.7, zorder=4))
ax.text(11.2, 10.85, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)
ax.text(18.2, 10.85, "0.5", fontsize=F_SMALL, fontweight="bold", color="white", ha="center", va="center", zorder=5)

arrow(24.0, 12.6, 30.5, 12.6, col=C_PETROL, lw=1.35, head=4.0)
ax.text(27.25, 9.9, "1$\\to$2", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center")

rbox(31.0, 7.2, 17.6, 10.6, fc="white", ec=C_SAGE, lw=0.9, r=0.65, z=3)
ax.text(39.8, 15.9, "1: dir, 2: alt", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=4)
ax.plot([32.8, 46.8], [12.5, 12.5], color=C_AMBER, lw=2.1, zorder=4)
ax.plot([32.8, 35.2, 35.2, 44.4, 44.4, 46.8], [10.3, 10.3, 8.4, 8.4, 10.3, 10.3], color=C_PETROL, lw=1.9, zorder=4)

# Right sub-card: Exact 1D Penalty Slice Fixing q_{2,v} = 0.5
rbox(53.8, 4.0, 43.6, 40.9, fc="white", ec=C_GRID, lw=0.75, r=0.9, z=1)
ax.text(75.6, 42.5, "Penalty Slice ($q_{2,v} = 0.5$)",
        fontsize=F_MED, fontweight="bold", color=C_BLACK, ha="center", va="center", zorder=3)

px0, px1 = 62.0, 94.2
py0, py1 = 11.4, 37.8
YMAX = 0.55

def map_x(q): return px0 + q * (px1 - px0)
def map_y(val): return py0 + (val / YMAX) * (py1 - py0)

ax.plot([px0, px1], [py0, py0], color=C_BLACK, lw=0.9, zorder=3)
ax.plot([px0, px0], [py0, py1], color=C_BLACK, lw=0.9, zorder=3)

for yv, ylbl in [(0.25, "0.25"), (0.50, "0.50")]:
    yy = map_y(yv)
    ax.plot([px0, px1], [yy, yy], color=C_GRID, lw=0.55, ls=":", zorder=2)
    ax.text(px0 - 1.0, yy, ylbl, fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")
ax.text(px0 - 1.0, py0, "0", fontsize=F_SMALL, color=C_BLACK, ha="right", va="center")

for qv in [0.0, 0.5, 1.0]:
    xx = map_x(qv)
    ax.plot([xx, xx], [py0, py0 - 0.65], color=C_BLACK, lw=0.8, zorder=3)
    ax.text(xx, py0 - 2.0, f"{qv:.1f}", fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text((px0 + px1) / 2.0, 6.4, "Net 1 prob. $q_{1,v}$ ($q_{2,v} = 0.5$)",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
ax.text(55.4, (py0 + py1) / 2.0, "Penalty at $v$",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center", rotation=90)

# Vertical marker at q_{1,v} = 0.5 (S_v = 1)
ax.plot([map_x(0.5), map_x(0.5)], [py0, py1], color=C_AMBER, lw=0.95, ls="--", alpha=0.85, zorder=2.5)
ax.text(map_x(0.5), py1 + 1.25, "$S_v = 1$", fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="center", va="center")

qs = np.linspace(0.0, 1.0, 120)
phi_pair = 0.5 * qs
hinge = np.maximum(0.0, qs - 0.5) ** 2

ax.plot(map_x(qs), map_y(hinge), color=C_MUTED, lw=1.8, ls="--", zorder=4)
ax.plot(map_x(qs), map_y(phi_pair), color=C_PETROL, lw=2.3, zorder=4.5)

ax.scatter([map_x(0.5)], [map_y(0.25)], color=C_AMBER, edgecolor="white", s=44, lw=0.9, zorder=6)
ax.scatter([map_x(0.5)], [map_y(0.0)], color=C_MUTED, edgecolor="white", s=34, lw=0.8, zorder=6)

# Annotations in clear open white bands
ax.text(map_x(0.03), map_y(0.325), "$\\Phi_{\\mathrm{pair}}=0.25$\n$\\partial\\Phi/\\partial q_{1,v}=0.5$",
        fontsize=F_SMALL, fontweight="bold", color=C_BLACK, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc=C_AMBER_L, ec=C_AMBER, lw=0.65))
arrow(map_x(0.455), map_y(0.278), map_x(0.488), map_y(0.258), col=C_AMBER, lw=0.95, head=3.2)

ax.text(map_x(0.30), map_y(0.055), "Hinge$=0$",
        fontsize=F_SMALL, color=C_BLACK, ha="center", va="center")
arrow(map_x(0.43), map_y(0.038), map_x(0.485), map_y(0.012), col=C_MUTED, lw=0.9, head=3.0)

# Upper-left legend
ax.plot([63.0, 66.2], [37.1, 37.1], color=C_PETROL, lw=2.2, zorder=5)
ax.text(67.1, 37.1, "$\\Phi_{\\mathrm{pair}}(v)$", fontsize=F_SMALL, color=C_BLACK, va="center")
ax.plot([63.0, 66.2], [34.4, 34.4], color=C_MUTED, lw=1.7, ls="--", zorder=5)
ax.text(67.1, 34.4, "$(S_v{-}1)_+^2$", fontsize=F_SMALL, color=C_BLACK, va="center")

out_dir = "/home/byao/Desktop/fem_rev/fem-fpga-router/docs/figures"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/motivation_example.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.savefig(f"{out_dir}/motivation_example.pdf", bbox_inches="tight", pad_inches=0.04)
print("Saved single-column Figure 1 (motivation_example.png/.pdf).")
