"""Companion code for the appendix of derivations.

Checks the appendix's numerical claims: that the Gaussian integral equals the
square root of pi, that the bell curve's scaling constant really does make
the total area 1, that the erf identity is correct, and that compound
interest converges to e.
"""

from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------
# A. The bell curve
# --------------------------------------------------------------------------

def bell_curve(x):
    """The standard normal density: tall in the middle, falling away fast.

    The 1/sqrt(2*pi) at the front is the scaling constant whose job is to make
    the total area exactly 1. Where it comes from is the appendix's entry A.
    """
    x = np.asarray(x, dtype=float)
    return np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)


def gaussian_integral_numerically(limit: float = 12.0,
                                  points: int = 2_000_001) -> float:
    """Integrate exp(-x^2) across the real line, numerically.

    The appendix proves this equals sqrt(pi) with the polar-coordinates
    trick. A limit of 12 is effectively infinity here: exp(-144) is around
    1e-63.
    """
    x = np.linspace(-limit, limit, points)
    return float(np.trapezoid(np.exp(-x ** 2), x))


def total_area_under_bell_curve(limit: float = 12.0,
                                points: int = 2_000_001) -> float:
    """Confirm the scaling constant does its job: the total area is 1."""
    x = np.linspace(-limit, limit, points)
    return float(np.trapezoid(bell_curve(x), x))


def normal_cdf_by_integration(v: float, limit: float = 12.0,
                              points: int = 2_000_001) -> float:
    """Area under the bell curve to the left of v, computed by direct
    numerical integration rather than the erf-based formula below."""
    x = np.linspace(-limit, v, points)
    return float(np.trapezoid(bell_curve(x), x))


def normal_cdf_via_erf(v: float) -> float:
    """The identity the appendix states, and the code actually uses.

    N(x) = (1 + erf(x/sqrt(2))) / 2

    The sqrt(2) converts between the bell curve's exp(-x^2/2) and erf's
    exp(-t^2); the halving and the +1 convert erf's range of [-1, 1] into a
    probability's [0, 1].
    """
    return 0.5 * (1.0 + math.erf(v / math.sqrt(2.0)))


# --------------------------------------------------------------------------
# B. Euler's number
# --------------------------------------------------------------------------

def compound_interest(n: int) -> float:
    """One pound at 100% interest, compounded n times in the year.

    Compounding more often earns more, because earlier payments themselves
    earn interest. But it does not run away: it settles on e.
    """
    return (1.0 + 1.0 / n) ** n


def compounding_table() -> list[dict]:
    """The table in appendix entry B."""
    schedule = [(1, "once a year"), (12, "monthly"), (365, "daily"),
                (8760, "hourly")]
    return [{"n": n, "label": label, "value": compound_interest(n)}
            for n, label in schedule]


def discount_factor(rate: float, years: float) -> float:
    """What a future pound is worth today, at a continuously compounded rate.

    This is the e^{-rT} in the Black-Scholes formula: the strike is paid at
    expiry, but the option is priced today, so the strike is discounted back.
    """
    return math.exp(-rate * years)


# --------------------------------------------------------------------------
# C. Taylor expansion
# --------------------------------------------------------------------------

def taylor_terms(h: float, order: int = 4) -> list[float]:
    """Sizes of successive Taylor terms for a step of size h.

    Shows the shrinking that lets ordinary calculus discard everything past
    the first term: h, then h^2, then h^3, each much smaller than the last.
    """
    return [h ** k / math.factorial(k) for k in range(1, order + 1)]


def brownian_step_sizes(delta: float) -> dict:
    """Why the same argument fails along a Brownian path.

    For a smooth path the step over an interval delta is proportional to
    delta, so its square is proportional to delta^2, which is negligible.
    For a Brownian path the step is proportional to sqrt(delta), so its
    square is proportional to delta: the same order as the first-order term,
    and therefore not discardable.
    """
    return {
        "delta": delta,
        "smooth_step": delta,
        "smooth_step_squared": delta ** 2,
        "brownian_step": math.sqrt(delta),
        "brownian_step_squared": delta,
    }
