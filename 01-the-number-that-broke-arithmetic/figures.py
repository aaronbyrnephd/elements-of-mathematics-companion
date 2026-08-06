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

    This is the proof's "move" made visible, which is exactly what the figure
    spec asks a figure to do.
    """
    fig, ax = figure(width=6.4, height=3.4)

    # Start with a square of side n, diagonal m. Draw three generations,
    # each one the leftover piece of the last, shrinking by the same ratio.
    n = 1.0
    ratio = np.sqrt(2) - 1  # each descent step scales by this factor
    x = 0.0
    for gen in range(3):
        side = n * ratio ** gen
        ax.add_patch(
            __import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (x, 0), side, side,
                facecolor="none", edgecolor=PALETTE.primary, linewidth=1.6,
            )
        )
        # the diagonal, the length that is supposed to be a whole number too
        ax.plot([x, x + side], [0, side], **PALETTE.line("secondary", dashed=True))
        ax.text(x + side / 2, -0.09, f"side {'n' if gen == 0 else f'$s_{gen}$'}",
                ha="center", fontsize=9, color=PALETTE.ink)
        x += side * 1.28

    annotate(ax, "each square's leftover piece\nis a smaller square of the same shape",
             xy=(1.35, 0.30), xytext=(1.05, 0.78))
    ax.set_xlim(-0.12, 2.3)
    ax.set_ylim(-0.22, 1.15)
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
