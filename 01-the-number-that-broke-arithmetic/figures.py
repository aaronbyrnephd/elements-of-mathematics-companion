"""Figures for "The number that broke arithmetic".

One function per figure. Each returns a matplotlib Figure and is called both
by the notebook and by the build script, so a figure can never drift from the
computation behind it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.plotting import PALETTE, annotate, figure, save  # noqa: E402

import number_that_broke_arithmetic as m  # noqa: E402


# Figures are written into this repo, then copied to the site's
# public/images/<slug>/ directory. The slug matches the article's URL.
OUT = Path(__file__).resolve().parents[1] / "figures" / "the-number-that-broke-arithmetic"


def fig_descent():
    """The infinite-descent proof, drawn.

    Shows why the side and diagonal of a square can never both be whole
    numbers: from any whole-number square you can construct a strictly smaller
    one with the same shape, forever, and positive whole numbers cannot shrink
    forever.

    Labels match the chapter's own variable names exactly: the first square
    has side n and diagonal m, the fold marks off length n along the
    diagonal, the leftover piece m-n becomes the new square's side, and that
    new square's diagonal is 2n-m. The fold is shown happening again on the
    second square, with the same n/m labelling convention, so the reader
    sees the recursion actually repeat rather than being told it does. This
    is the proof's "move" made visible, which is exactly what the figure
    spec asks a figure to do.
    """
    from matplotlib.patches import Rectangle

    fig, ax = figure(width=8.6, height=3.6)

    # Start with a square of side n, diagonal m. Draw three generations,
    # each one the leftover piece of the last, shrinking by the same ratio
    # (m-n)/n = sqrt(2) - 1 every time, since the shape is preserved.
    #
    # The fold construction (mark off the side along the diagonal, label
    # the leftover m-n and the new diagonal 2n-m) is drawn on generations 0
    # and 1, using the chapter's own n/m labels both times: "side n,
    # diagonal m" on the first square, then "side m-n, diagonal 2n-m" on
    # the second, which is the recursion the prose describes, made visible
    # rather than a generic "smaller, same shape" caption. The third
    # generation is drawn but not relabelled, so the reader sees the
    # process continuing without a wall of repeated algebra.
    n_val = 1.0
    ratio = np.sqrt(2) - 1  # side_{k+1} / side_k
    x = 0.0
    for gen in range(3):
        side = n_val * ratio ** gen
        diag = side * np.sqrt(2)

        ax.add_patch(
            Rectangle(
                (x, 0), side, side,
                facecolor="none", edgecolor=PALETTE.primary, linewidth=1.6,
            )
        )
        # the diagonal, the length that is supposed to be a whole number too
        ax.plot([x, x + side], [0, side], **PALETTE.line("secondary", dashed=True))

        if gen in (0, 1):
            # Show the fold: mark off a length equal to this square's own
            # side along its own diagonal, measured from the bottom-left
            # corner. The leftover piece from that fold is exactly this
            # square's side minus its diagonal's excess, which becomes the
            # side of the next square drawn.
            frac = side / diag
            fold_x, fold_y = x + frac * side, frac * side
            ax.plot([fold_x], [fold_y], marker="o", markersize=5,
                    color=PALETTE.ink, zorder=5)
            ax.plot([x, fold_x], [0, fold_y], color=PALETTE.muted,
                    linewidth=2.8, solid_capstyle="round", zorder=4)

            if gen == 0:
                side_label, diag_label = "side $n$", "diagonal $m$"
                fold_label = "fold: marks off\nlength $n$"
            else:
                side_label, diag_label = "side $m-n$", "diagonal $2n-m$"
                fold_label = "fold again:\nsame move,\nsmaller square"

            ax.text(fold_x - 0.06, fold_y - 0.05, fold_label, fontsize=7,
                    color=PALETTE.muted, ha="right", va="top")
            ax.text(x + side / 2, -0.13, side_label,
                    ha="center", va="top", fontsize=9, color=PALETTE.ink)
            ax.text(x + side + 0.03, side + 0.03, diag_label,
                    ha="left", va="bottom", fontsize=9, color=PALETTE.ink)
        else:
            # Third generation: same construction again, unlabelled, so the
            # reader sees "and it keeps happening" without more algebra.
            ax.text(x + side / 2, -0.13, "$\\ldots$and\nagain",
                    ha="center", va="top", fontsize=8, color=PALETTE.muted)

        # Fixed minimum gap between squares, not just a multiple of the
        # current side: the third square is small enough that a pure
        # multiplicative gap would crowd its label against the second's.
        x += max(side * 1.5, 1.05)

    ax.set_xlim(-0.15, x - 0.35)
    ax.set_ylim(-0.35, 1.30)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


def fig_convergence():
    """Error against iteration for the Babylonian square root, log scale.

    The point of the log scale: quadratic convergence is a straight line that
    steepens, and the number of correct digits doubles each step. Plotted
    against a linearly convergent method for contrast, so the reader sees the
    difference rather than being told it.
    """
    fig, ax = figure(width=6.4, height=4.0)

    truth = np.sqrt(2.0)
    xs = [float(v) for v in m.babylonian(2.0, 1.0, 5)]
    errs = [abs(x - truth) for x in xs]
    steps = np.arange(1, len(errs) + 1)

    # A linearly convergent comparison: bisection on the same problem, whose
    # error is halved each step rather than squared.
    lin = [errs[0] * 0.5 ** k for k in range(len(errs))]

    ax.semilogy(steps, errs, **PALETTE.line("primary"),
                marker="o", markersize=6, label="averaging step (quadratic)")
    ax.semilogy(steps, lin, **PALETTE.line("secondary", dashed=True),
                marker="s", markersize=6, label="halving the interval (linear)")

    # Mark where double precision runs out, the chapter's own map/terrain point
    ax.axhline(2.2e-16, color=PALETTE.muted, linewidth=1.0, linestyle=":")
    ax.text(1.15, 3.4e-16, "resolution of a double", fontsize=9, color=PALETTE.muted)

    ax.set_xlabel("iteration")
    ax.set_ylabel("absolute error")
    ax.set_xticks(steps)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    return fig


def fig_float_spacing():
    """The number line is not evenly spaced.

    Gap between consecutive representable doubles, against magnitude. Both
    axes log. The straight line is the finding: the gap grows in proportion to
    the number, so precision is relative, not absolute.
    """
    fig, ax = figure(width=6.4, height=3.8)

    rows = m.float_spacing((1.0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16))
    mags = [r["magnitude"] for r in rows]
    gaps = [r["gap"] for r in rows]

    ax.loglog(mags, gaps, **PALETTE.line("primary"), marker="o", markersize=6)

    # The place it starts to matter for the worked example
    ax.axvline(1e4, color=PALETTE.muted, linewidth=1.0, linestyle=":")
    annotate(ax, "prices around 10,000:\ngap is about $2\\times10^{-12}$",
             xy=(1e4, 2e-12), xytext=(3e4, 8e-9))

    ax.set_xlabel("magnitude of the number")
    ax.set_ylabel("gap to the next representable value")
    return fig


def fig_cancellation():
    """The two variance formulas, as the mean moves away from zero.

    Same data, shifted. The textbook formula's relative error grows as the
    mean grows, because the two terms it subtracts get closer together; the
    Welford version does not move. This is the article's map-and-terrain point
    with a number attached rather than a warning.
    """
    fig, ax = figure(width=6.4, height=4.0)

    rng = np.random.default_rng(0)
    base = rng.standard_normal(1000) * 0.01
    reference = m.variance_textbook(base.tolist())

    centres = np.array([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7])
    textbook_err, welford_err = [], []
    for c in centres:
        xs = (base + c).tolist()
        textbook_err.append(abs(m.variance_textbook(xs) - reference) / reference)
        welford_err.append(max(abs(m.variance_welford(xs) - reference) / reference, 1e-17))

    ax.loglog(centres, textbook_err, **PALETTE.line("secondary"),
              marker="s", markersize=6, label="textbook formula")
    ax.loglog(centres, welford_err, **PALETTE.line("primary"),
              marker="o", markersize=6, label="Welford, running update")
    ax.axhline(1.0, color=PALETTE.muted, linewidth=1.0, linestyle=":")
    ax.text(1.3, 1.4, "100% error", fontsize=9, color=PALETTE.muted)

    ax.set_xlabel("mean of the data (spread held fixed at 0.01)")
    ax.set_ylabel("relative error in the variance")
    ax.legend(loc="upper left")
    return fig


ALL = {
    "01-infinite-descent": fig_descent,
    "02-quadratic-convergence": fig_convergence,
    "03-float-spacing": fig_float_spacing,
    "04-cancellation": fig_cancellation,
}


def build_all(out_dir: Path = OUT) -> list[str]:
    paths = []
    for name, fn in ALL.items():
        paths.append(save(fn(), str(out_dir / f"{name}.svg")))
    return paths


if __name__ == "__main__":
    for p in build_all():
        print("wrote", p)
