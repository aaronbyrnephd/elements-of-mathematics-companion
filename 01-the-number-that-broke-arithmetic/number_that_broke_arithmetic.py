"""Companion code for "The number that broke arithmetic".

Every number quoted in the article is produced by a function in this file.
"""

from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

# --------------------------------------------------------------------------
# The Babylonian square root, which is Newton's method in disguise
# --------------------------------------------------------------------------

def babylonian(a: float | Fraction, x0: float | Fraction, steps: int) -> list:
    """Iterate x -> (x + a/x) / 2, the averaging step.

    The idea in one line: if your guess x is too small, then a/x is too big,
    so the truth is somewhere between them. Average the two and repeat.

    Works with Fraction as well as float. Passing Fractions is the interesting
    case: every iterate is then an exact rational number, which is what lets
    the article make its central point. The sequence lives entirely inside the
    rationals, and its limit does not.
    """
    x = x0
    out = [x]
    for _ in range(steps):
        x = (x + a / x) / 2
        out.append(x)
    return out


def babylonian_table(steps: int = 4) -> list[dict]:
    """The convergence table from the article, computed exactly.

    Returns one row per iterate: the exact fraction, its decimal value, and
    the error against the true square root of 2.
    """
    

    exact = babylonian(Fraction(2), Fraction(1), steps)
    truth = np.sqrt(2.0)
    rows = []
    for n, frac in enumerate(exact, start=1):
        value = float(frac)
        rows.append(
            {
                "n": n,
                "fraction": f"{frac.numerator}/{frac.denominator}",
                "value": value,
                "error": value - truth,
            }
        )
    return rows


def error_ratio(steps: int = 4) -> list[float]:
    """Check that the error really is squaring each step.

    Theory (chapter 1, exercise 5) says the next error is the current error
    squared, divided by twice the current iterate. So dividing the next error
    by the square of the current one should give roughly 1/(2*sqrt(2)) = 0.354
    every time. If that ratio is stable, convergence is quadratic; if it were
    a constant fraction of the error itself, convergence would be merely linear.
    """

    truth = np.sqrt(2.0)
    xs = [float(x) for x in babylonian(2.0, 1.0, steps)]
    errs = [x - truth for x in xs]
    ratios = []
    for i in range(1, len(errs) - 1):
        # Stop once the error reaches the resolution of a double. Past that
        # point the "error" is floating-point noise rather than the
        # mathematical error, and the ratio becomes meaningless. This is the
        # chapter's own point arriving inside its own demonstration: the map
        # (a sequence converging forever) and the terrain (a machine with
        # about sixteen digits) part company at exactly this iterate.
        if errs[i] != 0 and abs(errs[i]) > 1e-8:
            ratios.append(errs[i + 1] / errs[i] ** 2)
    return ratios


# --------------------------------------------------------------------------
# Floating point: the terrain, as against the map
# --------------------------------------------------------------------------

def binary_expansion(x: float, digits: int = 60) -> str:
    """The actual binary digits of a float between 0 and 1.

    Shows directly that 0.1 has no finite binary expansion, the same way 1/3
    has no finite decimal one. This is a fact about the number, not about the
    hardware, which is the article's point.
    """
    assert 0 < x < 1, "written for fractions between 0 and 1"
    out = []
    for _ in range(digits):
        x *= 2
        bit = int(x)
        out.append(str(bit))
        x -= bit
    return "".join(out)


def stored_value(x: float) -> Fraction:
    """The exact rational number a float actually holds.

    A double is a binary fraction, so it is exactly representable as a
    Fraction. Writing 0.1 in source code does not store one tenth; it stores
    the nearest available binary fraction, and this returns that value exactly.
    """
    return Fraction(x)


def sum_check() -> dict:
    """The 0.1 + 0.2 != 0.3 demonstration, with the reason attached."""
    lhs = 0.1 + 0.2
    rhs = 0.3
    return {
        "equal": lhs == rhs,
        "difference": lhs - rhs,
        "lhs_exact": Fraction(lhs),
        "rhs_exact": Fraction(rhs),
    }


def associativity_check() -> dict:
    """Addition of floats is not associative.

    Same three numbers, added in the same order, differing only in where the
    brackets go, giving two different answers.

    Grouping the two huge numbers first, they cancel exactly and the 1
    survives. Grouping the other way, adding 1 to -1e100 changes nothing at
    all, because 1 is far below the gap between representable numbers out at
    that magnitude, so the 1 is silently discarded before the cancellation
    happens. Nothing here is an error in the usual sense: every individual
    rounding is exact and deterministic. The sum simply is not associative.

    Any algorithm whose correctness argument assumes a sum can be regrouped,
    which includes anything that sums in parallel and combines partial
    results, is making a claim the arithmetic does not support.
    """
    big = 1e100
    left = (big + -big) + 1.0      # (huge cancellation) then add one
    right = big + (-big + 1.0)     # add one to a huge number, then cancel
    return {"left": left, "right": right, "equal": left == right}


def associativity_small_case() -> dict:
    """The same failure with numbers anyone can type, no huge magnitudes.

    0.1, 0.2 and 0.3 are the same three numbers in both groupings, and the two
    answers differ in the last bit. This one matters more in practice than the
    dramatic case above, because these are ordinary numbers.
    """
    left = (0.1 + 0.2) + 0.3
    right = 0.1 + (0.2 + 0.3)
    return {"left": left, "right": right, "equal": left == right,
            "difference": left - right}


# --------------------------------------------------------------------------
# Catastrophic cancellation, the one that costs money
# --------------------------------------------------------------------------

def variance_textbook(xs) -> float:
    """The formula from the statistics textbook: E[x^2] - n*mean^2.

    Algebraically correct. Numerically dangerous, because it subtracts two
    large nearly-equal numbers, and the leading digits cancel, promoting
    whatever noise was in the trailing digits to the front.
    """
    n = len(xs)
    total = sum(xs)
    total_sq = sum(x * x for x in xs)
    mean = total / n
    return (total_sq - n * mean * mean) / (n - 1)


def variance_welford(xs) -> float:
    """Welford's online algorithm: update the mean and the squared deviations
    together, so the dangerous subtraction never happens.

    This is what every production variance estimator actually uses.
    """
    n = 0
    mean = 0.0
    m2 = 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return m2 / (n - 1)


def cancellation_demo(centre: float = 10_000.0, spread: float = 0.01,
                      count: int = 1000, seed: int = 0) -> dict:
    """Prices around 10,000 with a standard deviation of 0.01.

    The two variance formulas are algebraically identical and numerically are
    not. This is the article's worked example of the map (real arithmetic)
    disagreeing with the terrain (what the machine can represent).
    """

    rng = np.random.default_rng(seed)
    xs = (centre + spread * rng.standard_normal(count)).tolist()

    textbook = variance_textbook(xs)
    welford = variance_welford(xs)
    # The reference value: same data shifted to near zero, where cancellation
    # cannot bite, so the textbook formula is trustworthy there.
    shifted = [x - centre for x in xs]
    reference = variance_textbook(shifted)

    return {
        "textbook": textbook,
        "welford": welford,
        "reference": reference,
        "textbook_relative_error": abs(textbook - reference) / reference,
        "welford_relative_error": abs(welford - reference) / reference,
    }


def float_spacing(magnitudes=(1.0, 1e3, 1e6, 1e9, 1e12, 1e15)) -> list[dict]:
    """The gap between consecutive representable doubles at each magnitude.

    Shows the number line is not evenly spaced: dense near zero, sparse far
    from it. This is the concrete content of "floating point is a third thing,
    neither the rationals nor the reals."
    """
    

    return [{"magnitude": m, "gap": math.ulp(m)} for m in magnitudes]
