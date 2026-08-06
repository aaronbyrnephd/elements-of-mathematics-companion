"""Tests for the appendix of derivations.

Every number the appendix quotes is asserted here.
"""

from __future__ import annotations

import math

import appendix as ap


# --------------------------------------------------------------------------
# A. The bell curve
# --------------------------------------------------------------------------

def test_gaussian_integral_equals_root_pi():
    """The appendix's polar-coordinates derivation gives sqrt(pi)."""
    numeric = ap.gaussian_integral_numerically()
    assert math.isclose(numeric, math.sqrt(math.pi), rel_tol=1e-9), numeric


def test_scaling_constant_makes_total_area_one():
    """That is the entire job of the 1/sqrt(2*pi) at the front."""
    area = ap.total_area_under_bell_curve()
    assert math.isclose(area, 1.0, abs_tol=1e-12), area


def test_erf_identity_matches_direct_integration():
    """The appendix's conversion formula between N and erf."""
    for v in (-1.96, -1.0, -0.5, 0.0, 0.5, 1.0, 1.96):
        via_erf = ap.normal_cdf_via_erf(v)
        by_integration = ap.normal_cdf_by_integration(v)
        assert math.isclose(via_erf, by_integration, abs_tol=1e-5), (v, via_erf, by_integration)


def test_the_three_quoted_values():
    """The table in appendix entry A."""
    assert math.isclose(ap.normal_cdf_via_erf(0.0), 0.5, abs_tol=1e-15)
    assert math.isclose(ap.normal_cdf_via_erf(1.96), 0.975, abs_tol=1e-4)
    assert math.isclose(ap.normal_cdf_via_erf(-1.96), 0.025, abs_tol=1e-4)


def test_bell_curve_is_symmetric():
    """Squaring x is what makes the curve symmetric, as the appendix says."""
    for x in (0.3, 1.0, 2.5):
        assert math.isclose(float(ap.bell_curve(x)), float(ap.bell_curve(-x)),
                            rel_tol=1e-15)


# --------------------------------------------------------------------------
# B. Euler's number
# --------------------------------------------------------------------------

def test_compounding_table_matches_the_appendix():
    """The five-row table in entry B, to the precision shown."""
    rows = {r["label"]: r["value"] for r in ap.compounding_table()}
    assert math.isclose(rows["once a year"], 2.00000, abs_tol=5e-6)
    assert math.isclose(rows["monthly"], 2.61304, abs_tol=5e-6)
    assert math.isclose(rows["daily"], 2.71457, abs_tol=5e-6)
    assert math.isclose(rows["hourly"], 2.71813, abs_tol=5e-6)


def test_compounding_converges_to_e_from_below():
    """It increases, and it stays under e. That combination is exactly the
    condition the first article's convergence argument needs."""
    values = [ap.compound_interest(n) for n in (1, 12, 365, 8760, 10**6)]
    assert all(b > a for a, b in zip(values, values[1:]))
    assert all(v < math.e for v in values)
    assert math.isclose(values[-1], math.e, rel_tol=1e-6)


def test_discount_factor_quoted_in_the_appendix():
    """A pound a year out at 5% is worth about 95 pence today."""
    assert math.isclose(ap.discount_factor(0.05, 1.0), 0.9512, abs_tol=5e-5)


# --------------------------------------------------------------------------
# C. Taylor expansion
# --------------------------------------------------------------------------

def test_taylor_terms_shrink_fast_for_a_small_step():
    """The reason ordinary calculus discards everything past the first term."""
    terms = ap.taylor_terms(0.01, order=4)
    assert math.isclose(terms[0], 0.01)
    assert terms[1] < terms[0] / 100
    assert all(b < a for a, b in zip(terms, terms[1:]))


def test_brownian_squared_step_is_the_same_order_as_the_first_term():
    """The single fact that makes stochastic calculus different.

    For a smooth path the squared step is negligible against the step. For a
    Brownian path they are the same order, so the second-order Taylor term
    cannot be discarded.
    """
    for delta in (1e-2, 1e-4, 1e-6):
        s = ap.brownian_step_sizes(delta)
        # smooth: squared step is vanishingly small next to the step
        assert math.isclose(s["smooth_step_squared"] / s["smooth_step"], delta,
                            rel_tol=1e-12)
        # brownian: the squared step IS delta, the same size as a time step
        assert math.isclose(s["brownian_step_squared"], delta, rel_tol=1e-12)


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
                print(f"  pass  {name}")
            except AssertionError as exc:
                failed += 1
                print(f"  FAIL  {name}: {exc}")
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
