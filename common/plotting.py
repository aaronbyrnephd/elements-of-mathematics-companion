"""Shared plotting style for the series.

Three rules every figure follows:

1. No information is carried by colour alone. Every helper that distinguishes
   two things does it with linestyle or marker shape as well as colour.
2. Everything stays legible in greyscale at half width. The palette below was
   chosen so its colours have visibly different lightness, not just different
   hue, which is what survives a greyscale conversion.
3. Figures are saved as SVG, so text stays selectable and the image scales to
   any width without blurring.

Usage:

    from common.plotting import figure, save, PALETTE

    fig, ax = figure()
    ax.plot(x, y, **PALETTE.line("primary"))
    save(fig, "articles/003-coordinates-and-projection/fig/01-projection.svg")
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib

# Non-interactive backend, so figures render the same in a notebook, a test,
# or a headless build.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
# Five colours, distinguishable to the common forms of colour blindness (no
# reliance on a red/green contrast) and spread out in greyscale lightness, so
# they stay distinguishable with the colour removed entirely.
#
# Approximate lightness, 0 (black) to 100 (white):
#   ink 20, primary 45, secondary 60, accent 70, muted 80

@dataclass(frozen=True)
class Palette:
    ink: str = "#1a1a1a"        # near-black: axes, main object, default text
    primary: str = "#2c5f8a"    # deep blue: the thing under discussion
    secondary: str = "#a34e2b"  # burnt orange: the thing being compared to it
    accent: str = "#4a7c59"     # green: a third object, used sparingly
    muted: str = "#8c8c8c"      # grey: context, construction lines, "before"

    def line(self, name: str = "primary", dashed: bool = False, **overrides) -> dict:
        """Keyword arguments for a line, with linestyle carrying the same
        distinction the colour does, so neither is load-bearing alone.

        Any keyword can be overridden at the call site, e.g.
        PALETTE.line("primary", linewidth=1.0), without the duplicate-keyword
        collision that passing it separately would cause.
        """
        style = {
            "color": getattr(self, name),
            "linestyle": "--" if dashed else "-",
            "linewidth": 1.8,
            "solid_capstyle": "round",
        }
        style.update(overrides)
        return style

    def marker(self, name: str = "primary", shape: str = "o", **overrides) -> dict:
        """Keyword arguments for scatter points. Shape distinguishes series
        independently of colour. Overridable exactly as line() is."""
        style = {
            "color": getattr(self, name),
            "marker": shape,
            "linestyle": "none",
            "markersize": 6,
            "markeredgewidth": 0,
        }
        style.update(overrides)
        return style


PALETTE = Palette()

# Marker shapes, in order, for a figure with several series: shape alone
# tells them apart in greyscale.
SHAPES = ["o", "s", "^", "D", "v"]


# --------------------------------------------------------------------------
# Figure construction
# --------------------------------------------------------------------------

# Base style: no gridlines unless a figure asks for them (gridlines are for
# reading values off, not decoration), no top or right spine, and a font size
# that stays readable at half width.
_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": PALETTE.ink,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": PALETTE.ink,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "text.color": PALETTE.ink,
    "xtick.color": PALETTE.ink,
    "ytick.color": PALETTE.ink,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "lines.antialiased": True,
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    # Text stays as text in the SVG, not paths: selectable, searchable,
    # screen-reader accessible.
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.size": 11,
    "mathtext.fontset": "dejavusans",
}

matplotlib.rcParams.update(_STYLE)


def figure(width: float = 6.0, height: float = 4.0, ncols: int = 1, **kwargs):
    """Create a figure and axes with the series style applied.

    width and height are in inches. The default 6x4 renders well at typical
    article column widths. Two-panel comparisons should use ncols=2 with
    width=10, which is the standard shape for a before/after figure.
    """
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), **kwargs)
    return fig, axes


def save(fig, path: str) -> str:
    """Save a figure as SVG, creating the directory if needed.

    Always SVG: text stays selectable, the image scales to any width, and the
    diff on a regenerated figure is inspectable rather than an opaque blob.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def annotate(ax, text: str, xy, xytext=None, arrow: bool = True):
    """Label an object inside the figure rather than in a legend.

    A reader tracking a legend is not looking at the picture, so the series
    default is to put the label next to the thing it names.
    """
    kwargs = {"fontsize": 10, "color": PALETTE.ink}
    if arrow and xytext is not None:
        kwargs["arrowprops"] = {
            "arrowstyle": "->",
            "color": PALETTE.muted,
            "linewidth": 1.0,
        }
    ax.annotate(text, xy=xy, xytext=xytext or xy, **kwargs)


def right_angle(ax, corner, dir1, dir2, size: float = 0.18):
    """Draw the little square that marks a right angle.

    corner is the vertex; dir1 and dir2 are the two directions the angle opens
    along, given as (dx, dy) pairs. They are normalised here, so the caller can
    pass the raw vectors.
    """
    import numpy as np

    c = np.asarray(corner, dtype=float)
    d1 = np.asarray(dir1, dtype=float)
    d2 = np.asarray(dir2, dtype=float)
    d1 = d1 / np.linalg.norm(d1) * size
    d2 = d2 / np.linalg.norm(d2) * size
    pts = np.array([c + d1, c + d1 + d2, c + d2])
    ax.plot(pts[:, 0], pts[:, 1], color=PALETTE.ink, linewidth=1.0)


def clean(ax, hide_ticks: bool = False):
    """Strip an axis down for a diagram where coordinates carry no meaning.

    Geometric diagrams (a projection, a simplicial complex) are about shape and
    relative position, so numbered axes are noise. Plots where the reader is
    meant to read values off keep their ticks.
    """
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)
    if hide_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
