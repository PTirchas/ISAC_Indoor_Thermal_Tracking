"""Classic Microsoft PowerPoint-style vector figures for VoI-OSR Merge 1.

Uses flat Office colors, pure white canvas, crisp straight arrows, zero drop
shadows, zero pill badges, and Arial / Liberation Sans typography. All icons
and geometric schematics are original royalty-free vector primitives.
"""

from __future__ import annotations

from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np

from geometry_figures import save


# Classic Microsoft Office / PowerPoint palette
TEXT_DARK  = "#1F1F1F"
TEXT_MUTED = "#595959"
WALL_DARK  = "#262626"

OFF_BLUE_EDGE   = "#2F5597"
OFF_BLUE_FILL   = "#D9E1F2"
OFF_ORANGE_EDGE = "#C55A11"
OFF_ORANGE_FILL = "#FCE4D6"
OFF_ORANGE_MARK = "#ED7D31"
OFF_GREEN_EDGE  = "#548235"
OFF_GREEN_FILL  = "#E2EFDA"
OFF_AMBER_EDGE  = "#BF8F00"
OFF_AMBER_FILL  = "#FFF2CC"
OFF_GRAY_EDGE   = "#595959"
OFF_GRAY_FILL   = "#F2F2F2"
OFF_GRID_LIGHT  = "#BFBFBF"


def _apply_font() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _box(ax, x, y, w, h, facecolor, edgecolor, lw=1.1, zorder=2):
    patch = Rectangle((x, y), w, h, facecolor=facecolor, edgecolor=edgecolor,
                      linewidth=lw, zorder=zorder)
    ax.add_patch(patch)
    return patch


def _arrow(ax, x0, y0, x1, y1, color=TEXT_DARK, lw=1.25, ls="-", scale=9, zorder=5):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=scale,
        linewidth=lw, linestyle=ls, color=color,
        shrinkA=0, shrinkB=0, zorder=zorder
    ))


def _dim_arrow(ax, x0, y0, x1, y1, label, horizontal=True, color=TEXT_MUTED, fontsize=5.8, zorder=6):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="<|-|>", mutation_scale=5.8,
        linewidth=0.75, color=color, shrinkA=0, shrinkB=0, zorder=zorder
    ))
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if horizontal:
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize, color=TEXT_DARK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65}, zorder=zorder + 0.1)
    else:
        ax.text(mx, my, label, ha="center", va="center", rotation=90, fontsize=fontsize, color=TEXT_DARK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65}, zorder=zorder + 0.1)


def _mini_thermal_grid(ax, x, y, w, h, zorder=4):
    gx, gy = np.meshgrid(np.linspace(0, 7, 8), np.linspace(0, 7, 8))
    data = 0.14 + 0.82 * np.exp(-((gx - 4.0) ** 2 / 3.4 + (gy - 3.3) ** 2 / 4.2))
    data += 0.22 * np.exp(-((gx - 4.0) ** 2 / 1.0 + (gy - 5.2) ** 2 / 0.9))
    data = np.clip(data, 0.08, 1.0)
    cmap = matplotlib.colormaps["inferno"]
    pw, ph = w / 8.0, h / 8.0
    for r in range(8):
        for c in range(8):
            ax.add_patch(Rectangle(
                (x + c * pw, y + r * ph), pw, ph,
                facecolor=cmap(float(data[r, c])), edgecolor="white", lw=0.22, zorder=zorder
            ))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=OFF_BLUE_EDGE, lw=0.85, zorder=zorder + 0.2))


def _mini_antenna(ax, cx, cy, size=0.28, color=OFF_ORANGE_EDGE, zorder=4):
    s = size
    ax.plot([cx - s * 0.24, cx, cx + s * 0.24], [cy - s * 0.34, cy + s * 0.18, cy - s * 0.34],
            color=color, lw=1.2, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    ax.plot([cx, cx], [cy - s * 0.34, cy + s * 0.26], color=color, lw=1.1, zorder=zorder)
    ax.add_patch(Circle((cx, cy + s * 0.28), s * 0.075, facecolor=color, edgecolor="none", zorder=zorder + 0.1))


# ---------------------------------------------------------------------------
# Single-Column Fig. 1 — Exact Square-Frustum Geometry (fig_frustum_geometry.pdf)
# ---------------------------------------------------------------------------

def draw_frustum_geometry(out_path: Path) -> None:
    """Exact Faulkner AMG8833 ceiling geometry: H=2.5 m, 60 deg x 60 deg aperture,
    1.10 m torso plane (half-width 0.81 m), floor FOV (half-width 1.443 m),
    inside a 6.0 m x 6.0 m workspace."""
    _apply_font()
    W, H = 3.48, 3.88
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # Exact physical dimensions (metres)
    ws_w = 6.0
    ceil_h = 2.5
    torso_h = 1.10
    half_angle = math.radians(30.0)
    hw_floor = ceil_h * math.tan(half_angle)              # 1.44338 m
    hw_torso = (ceil_h - torso_h) * math.tan(half_angle)  # 0.80829 m

    # ---------------- Panel (a): Side Elevation ----------------
    ax.text(W / 2, H - 0.13, "(a) Side Elevation of 60° Optical Frustum",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT_DARK)

    # Coordinate mapping for side view (true equal scale in metres)
    sc_s = 0.425  # in/m -> 6.0 m = 2.55 in wide, 2.5 m = 1.06 in high
    sx0 = (W - ws_w * sc_s) / 2 + 0.12
    sy0 = 2.48
    scx = sx0 + (ws_w / 2) * sc_s
    ceil_y = sy0 + ceil_h * sc_s
    torso_y = sy0 + torso_h * sc_s

    # Floor & ceiling lines
    ax.plot([sx0, sx0 + ws_w * sc_s], [ceil_y, ceil_y], color=WALL_DARK, lw=1.4, zorder=3)
    ax.plot([sx0, sx0 + ws_w * sc_s], [sy0, sy0], color=WALL_DARK, lw=1.6, zorder=3)
    # Side workspace bounds
    ax.plot([sx0, sx0], [sy0, ceil_y], color=OFF_GRID_LIGHT, ls=":", lw=0.75, zorder=2)
    ax.plot([sx0 + ws_w * sc_s, sx0 + ws_w * sc_s], [sy0, ceil_y], color=OFF_GRID_LIGHT, ls=":", lw=0.75, zorder=2)

    # Frustum cone polygon (orange translucent)
    ax.add_patch(Polygon(
        [[scx, ceil_y],
         [scx - hw_floor * sc_s, sy0],
         [scx + hw_floor * sc_s, sy0]],
        closed=True, facecolor=OFF_ORANGE_MARK, edgecolor=OFF_ORANGE_EDGE,
        alpha=0.18, lw=0.85, zorder=1.5
    ))
    # Core inner region polygon below torso plane (green tint)
    ax.add_patch(Polygon(
        [[scx - hw_torso * sc_s, sy0],
         [scx + hw_torso * sc_s, sy0],
         [scx + hw_torso * sc_s, torso_y],
         [scx - hw_torso * sc_s, torso_y]],
        closed=True, facecolor=OFF_GREEN_FILL, edgecolor="none", alpha=0.55, zorder=1.6
    ))
    # Dashed torso height plane
    ax.plot([sx0, sx0 + ws_w * sc_s], [torso_y, torso_y], color=OFF_GREEN_EDGE, ls="--", lw=0.8, zorder=2.5)
    # Frustum edge rays
    ax.plot([scx, scx - hw_floor * sc_s], [ceil_y, sy0], color=OFF_ORANGE_EDGE, lw=1.05, zorder=3.5)
    ax.plot([scx, scx + hw_floor * sc_s], [ceil_y, sy0], color=OFF_ORANGE_EDGE, lw=1.05, zorder=3.5)
    # Vertical axis
    ax.plot([scx, scx], [sy0, ceil_y], color=TEXT_MUTED, ls=":", lw=0.65, zorder=2.2)

    # Simple human silhouette inside core (torso height = 1.10 m)
    hx = scx + 0.34 * sc_s
    ax.add_patch(Circle((hx, torso_y + 0.14), 0.042, facecolor=OFF_BLUE_EDGE, edgecolor="white", lw=0.35, zorder=5))
    ax.add_patch(Rectangle((hx - 0.045, sy0 + 0.16), 0.09, torso_y - sy0 - 0.05,
                           facecolor=OFF_BLUE_EDGE, edgecolor="white", lw=0.35, zorder=5))
    ax.plot([hx - 0.022, hx - 0.022], [sy0, sy0 + 0.16], color=OFF_BLUE_EDGE, lw=1.6, zorder=4.8)
    ax.plot([hx + 0.022, hx + 0.022], [sy0, sy0 + 0.16], color=OFF_BLUE_EDGE, lw=1.6, zorder=4.8)

    # Ceiling sensor marker
    ax.add_patch(Rectangle((scx - 0.09, ceil_y - 0.04), 0.18, 0.08,
                           facecolor=OFF_ORANGE_MARK, edgecolor=OFF_ORANGE_EDGE, lw=0.8, zorder=6))
    ax.text(scx + 0.13, ceil_y + 0.06, "AMG8833 (60°)", ha="left", va="center",
            fontsize=5.7, fontweight="bold", color=OFF_ORANGE_EDGE)

    # Labels for Core / Rim / Out-of-FOV
    ax.text(sx0 + 0.25, torso_y + 0.075, "Torso 1.10 m", ha="left", va="bottom",
            fontsize=5.3, color=OFF_GREEN_EDGE, fontweight="bold")
    ax.text(sx0 + 0.27, sy0 + 0.11, "Out-of-FOV", ha="center", va="center",
            fontsize=5.1, color=TEXT_MUTED)
    ax.text(sx0 + ws_w * sc_s - 0.27, sy0 + 0.11, "Out-of-FOV", ha="center", va="center",
            fontsize=5.1, color=TEXT_MUTED)
    ax.text(scx, sy0 + 0.08, "Core", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=OFF_GREEN_EDGE,
            bbox={"facecolor": OFF_GREEN_FILL, "edgecolor": "none", "pad": 0.45}, zorder=5)
    ax.text(scx - (hw_torso + hw_floor) * 0.5 * sc_s, sy0 + 0.075, "Rim", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=OFF_ORANGE_EDGE)
    ax.text(scx + (hw_torso + hw_floor) * 0.5 * sc_s, sy0 + 0.075, "Rim", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=OFF_ORANGE_EDGE)

    # CAD dimension arrows
    _dim_arrow(ax, sx0 - 0.14, sy0, sx0 - 0.14, ceil_y, "2.50 m", horizontal=False, fontsize=5.5)
    _dim_arrow(ax, scx - hw_floor * sc_s, sy0 - 0.14, scx + hw_floor * sc_s, sy0 - 0.14, "2.89 m", horizontal=True, fontsize=5.4)
    _dim_arrow(ax, sx0, sy0 - 0.30, sx0 + ws_w * sc_s, sy0 - 0.30, "6.00 m workspace", horizontal=True, fontsize=5.4)

    # ---------------- Panel (b): Top-Down Workspace Plan ----------------
    ax.text(W / 2, 1.98, "(b) Top-Down Workspace Plan",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT_DARK)

    sc_p = 0.255  # 6.0 m = 1.53 in square
    pw = ws_w * sc_p
    px0 = (W - pw) / 2 + 0.06
    py0 = 0.26
    pcx, pcy = px0 + pw / 2, py0 + pw / 2

    # Outer workspace W
    ax.add_patch(Rectangle((px0, py0), pw, pw, facecolor=OFF_GRAY_FILL, edgecolor=WALL_DARK, lw=1.45, zorder=2))
    # Subtle quadrant dividers
    ax.plot([pcx, pcx], [py0, py0 + pw], color=OFF_GRID_LIGHT, ls=":", lw=0.65, zorder=2.2)
    ax.plot([px0, px0 + pw], [pcy, pcy], color=OFF_GRID_LIGHT, ls=":", lw=0.65, zorder=2.2)

    # Exact square floor FOV V (2.89 x 2.89 m)
    fw = 2 * hw_floor * sc_p
    ax.add_patch(Rectangle((pcx - fw / 2, pcy - fw / 2), fw, fw,
                           facecolor=OFF_ORANGE_FILL, edgecolor=OFF_ORANGE_EDGE, lw=1.1, ls="--", zorder=2.5))
    # Exact nadir inner core (1.62 x 1.62 m)
    cw = 2 * hw_torso * sc_p
    ax.add_patch(Rectangle((pcx - cw / 2, pcy - cw / 2), cw, cw,
                           facecolor=OFF_GREEN_FILL, edgecolor=OFF_GREEN_EDGE, lw=0.95, zorder=2.8))

    # Sensor center c
    ax.add_patch(Circle((pcx, pcy), 0.052, facecolor=OFF_ORANGE_MARK, edgecolor=OFF_ORANGE_EDGE, lw=0.8, zorder=5))
    ax.text(pcx, pcy - 0.115, "Core", ha="center", va="center", fontsize=5.3, fontweight="bold", color=OFF_GREEN_EDGE, zorder=5)
    ax.text(pcx, pcy + fw / 2 - 0.095, "Frustum Rim", ha="center", va="center", fontsize=5.2, fontweight="bold", color=OFF_ORANGE_EDGE, zorder=5)
    ax.text(pcx, py0 + pw - 0.11, "Out-of-FOV", ha="center", va="center", fontsize=5.3, color=TEXT_MUTED, zorder=5)

    # Dimension arrows on top-down plan
    _dim_arrow(ax, px0, py0 - 0.135, px0 + pw, py0 - 0.135, "6.00 m", horizontal=True, fontsize=5.5)
    _dim_arrow(ax, px0 - 0.15, py0, px0 - 0.15, py0 + pw, "6.00 m", horizontal=False, fontsize=5.5)
    _dim_arrow(ax, px0 + pw + 0.13, pcy - fw / 2, px0 + pw + 0.13, pcy + fw / 2, "2.89 m", horizontal=False, fontsize=5.3, color=OFF_ORANGE_EDGE)
    _dim_arrow(ax, pcx - cw / 2, pcy + 0.10, pcx + cw / 2, pcy + 0.10, "1.62 m", horizontal=True, fontsize=4.8, color=OFF_GREEN_EDGE)

    save(fig, out_path)


# ---------------------------------------------------------------------------
# Full-Width Fig. 2 — Classic PowerPoint VoI-OSR Overview (fig1_architecture.pdf)
# ---------------------------------------------------------------------------

def draw_voi_architecture(out_path: Path) -> None:
    """Classic Microsoft PowerPoint overview of the closed-loop VoI-OSR system.

    Enforces ZERO parentheses in all text labels and omits parameter clutter
    already documented in the paper body.
    """
    _apply_font()
    W, H = 7.10, 2.38
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    def txt(x, y, s, **kwargs):
        assert "(" not in s and ")" not in s, f"Parentheses forbidden in overview label: {s!r}"
        return ax.text(x, y, s, **kwargs)

    top_y, top_h = 0.90, 1.32

    # 1. Thermal Array
    _box(ax, 0.08, top_y, 0.98, top_h, OFF_GRAY_FILL, OFF_GRAY_EDGE, lw=1.1, zorder=2)
    txt(0.57, top_y + top_h - 0.17, "Thermal Array", ha="center", va="center",
        fontsize=7.3, fontweight="bold", color=TEXT_DARK, zorder=4)
    _mini_thermal_grid(ax, 0.28, top_y + 0.42, 0.58, 0.58, zorder=4)
    txt(0.57, top_y + 0.20, "Causal\nBackground", ha="center", va="center",
        fontsize=6.2, color=TEXT_MUTED, linespacing=1.15, zorder=4)

    _arrow(ax, 1.06, top_y + top_h / 2, 1.24, top_y + top_h / 2, lw=1.25, scale=8.5)

    # 2. HOC-Net
    _box(ax, 1.24, top_y, 1.00, top_h, OFF_BLUE_FILL, OFF_BLUE_EDGE, lw=1.1, zorder=2)
    txt(1.74, top_y + top_h - 0.17, "HOC-Net", ha="center", va="center",
        fontsize=7.5, fontweight="bold", color=OFF_BLUE_EDGE, zorder=4)
    txt(1.74, top_y + 0.62, "Position\nCovariance\nObservability", ha="center", va="center",
        fontsize=6.4, color=TEXT_DARK, linespacing=1.35, zorder=4)
    txt(1.74, top_y + 0.17, "CNN-LSTM", ha="center", va="center",
        fontsize=6.2, color=OFF_BLUE_EDGE, fontweight="bold", zorder=4)

    _arrow(ax, 2.24, top_y + top_h / 2, 2.42, top_y + top_h / 2, lw=1.25, scale=8.5)

    # 3. Local OG-KF
    _box(ax, 2.42, top_y, 1.02, top_h, OFF_GREEN_FILL, OFF_GREEN_EDGE, lw=1.1, zorder=2)
    txt(2.93, top_y + top_h - 0.17, "Local OG-KF", ha="center", va="center",
        fontsize=7.3, fontweight="bold", color=OFF_GREEN_EDGE, zorder=4)
    txt(2.93, top_y + 0.62, "Workspace-OU\nTwo-Regime\nFilter", ha="center", va="center",
        fontsize=6.4, color=TEXT_DARK, linespacing=1.35, zorder=4)
    txt(2.93, top_y + 0.17, "Local State", ha="center", va="center",
        fontsize=6.2, color=OFF_GREEN_EDGE, fontweight="bold", zorder=4)

    _arrow(ax, 3.44, top_y + top_h / 2, 3.62, top_y + top_h / 2, lw=1.25, scale=8.5)

    # 4. VoI-OSR Scheduler
    _box(ax, 3.62, top_y, 1.04, top_h, OFF_AMBER_FILL, OFF_AMBER_EDGE, lw=1.1, zorder=2)
    txt(4.14, top_y + top_h - 0.17, "VoI-OSR", ha="center", va="center",
        fontsize=7.5, fontweight="bold", color=OFF_ORANGE_EDGE, zorder=4)
    txt(4.14, top_y + 0.63, "Risk vs. Airtime\nScheduler", ha="center", va="center",
        fontsize=6.4, color=TEXT_DARK, linespacing=1.35, zorder=4)
    txt(4.14, top_y + 0.17, "Silence / UXY4 / SVU6", ha="center", va="center",
        fontsize=5.55, color=OFF_ORANGE_EDGE, fontweight="bold", zorder=4)

    _arrow(ax, 4.66, top_y + top_h / 2, 4.84, top_y + top_h / 2, lw=1.25, scale=8.5)

    # 5. OFDM Link
    _box(ax, 4.84, top_y, 1.04, top_h, OFF_ORANGE_FILL, OFF_ORANGE_EDGE, lw=1.1, zorder=2)
    txt(5.36, top_y + top_h - 0.17, "OFDM Link", ha="center", va="center",
        fontsize=7.3, fontweight="bold", color=OFF_ORANGE_EDGE, zorder=4)
    _mini_antenna(ax, 5.36, top_y + 0.87, size=0.30, color=OFF_ORANGE_EDGE, zorder=4)
    # 3-segment packet bar
    py, ph = top_y + 0.41, 0.21
    for sx, sw, scol, slbl in (
        (4.91, 0.30, OFF_BLUE_EDGE, "Pre"),
        (5.21, 0.28, OFF_GRAY_EDGE, "Hdr"),
        (5.49, 0.32, OFF_GREEN_EDGE, "Pay"),
    ):
        _box(ax, sx, py, sw, ph, scol, "white", lw=0.6, zorder=4)
        txt(sx + sw / 2, py + ph / 2, slbl, ha="center", va="center",
            fontsize=5.6, fontweight="bold", color="white", zorder=5)
    # Dashed ARQ Retry arc below packet strip
    ax.add_patch(FancyArrowPatch(
        (5.74, py - 0.02), (4.98, py - 0.02),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>", mutation_scale=6.5,
        linewidth=0.95, linestyle="--", color=OFF_ORANGE_EDGE, zorder=5
    ))
    txt(5.36, top_y + 0.15, "ARQ Retry", ha="center", va="center",
        fontsize=6.2, fontweight="bold", color=OFF_ORANGE_EDGE, zorder=4)

    _arrow(ax, 5.88, top_y + top_h / 2, 6.06, top_y + top_h / 2, lw=1.25, scale=8.5)

    # 6. Remote OG-KF
    _box(ax, 6.06, top_y, 0.96, top_h, OFF_GREEN_FILL, OFF_GREEN_EDGE, lw=1.1, zorder=2)
    txt(6.54, top_y + top_h - 0.17, "Remote OG-KF", ha="center", va="center",
        fontsize=7.0, fontweight="bold", color=OFF_GREEN_EDGE, zorder=4)
    txt(6.54, top_y + 0.62, "Tracked State\nCoasts When\nSilent or Lost", ha="center", va="center",
        fontsize=6.2, color=TEXT_DARK, linespacing=1.32, zorder=4)
    txt(6.54, top_y + 0.17, "Position Output", ha="center", va="center",
        fontsize=6.0, color=OFF_GREEN_EDGE, fontweight="bold", zorder=4)

    # Bottom feedback loop: CRC-16 & ACK -> Reverse ACK -> Mirror Predictor -> VoI-OSR
    bot_y, bot_h = 0.18, 0.40
    _arrow(ax, 6.54, top_y, 6.54, bot_y + bot_h, color=OFF_GRAY_EDGE, lw=1.15, scale=8.5)
    _box(ax, 6.06, bot_y, 0.96, bot_h, OFF_GRAY_FILL, OFF_GRAY_EDGE, lw=1.05, zorder=2)
    txt(6.54, bot_y + bot_h / 2, "CRC-16 & ACK", ha="center", va="center",
        fontsize=6.5, fontweight="bold", color=TEXT_DARK, zorder=4)

    _arrow(ax, 6.06, bot_y + bot_h / 2, 4.74, bot_y + bot_h / 2,
           color=OFF_ORANGE_EDGE, lw=1.15, ls="--", scale=8.5)
    txt(5.40, bot_y + bot_h / 2 + 0.11, "Reverse ACK Channel", ha="center", va="center",
        fontsize=6.0, color=OFF_ORANGE_EDGE, fontweight="bold", zorder=4)

    _box(ax, 3.54, bot_y, 1.20, bot_h, OFF_BLUE_FILL, OFF_BLUE_EDGE, lw=1.05, zorder=2)
    txt(4.14, bot_y + bot_h / 2, "Mirror Predictor", ha="center", va="center",
        fontsize=6.7, fontweight="bold", color=OFF_BLUE_EDGE, zorder=4)

    _arrow(ax, 4.14, bot_y + bot_h, 4.14, top_y, color=OFF_BLUE_EDGE, lw=1.15, scale=8.5)

    save(fig, out_path)
