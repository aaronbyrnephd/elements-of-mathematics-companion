"""Tests for "The number that broke arithmetic".

Every number quoted in the prose is asserted here.

Run with:  python3 -m pytest test_number_that_broke_arithmetic.py
or simply: python3 test_number_that_broke_arithmetic.py
"""

from __future__ import annotations

import math

import number_that_broke_arithmetic as m


# --------------------------------------------------------------------------
# The convergence table quoted in the article
# --------------------------------------------------------------------------

def test_babylonian_fractions_match_article():
    """The exact fractions in the article's table."""
    rows = m.babylonian_table(4)
    assert [r["fraction"] for r in rows] == [
        "1/1", "3/2", "17/12", "577/408", "665857/470832",
    ]


def test_babylonian_decimals_match_article():
    """The decimal column, to the precision the article shows."""
    rows = m.babylonian_table(4)
    values = [round(r["value"], 9) for r in rows]
    assert values == [1.0, 1.5, 1.416666667, 1.414215686, 1.414213562]


def test_error_column_orders_of_magnitude():
    """The article quotes each error to one significant figure and an
    exponent. Check both."""
    rows = m.babylonian_table(4)
    errors = [r["error"] for r in rows]
    expected = [-4.1e-1, 8.6e-2, 2.5e-3, 2.1e-6, 1.6e-12]
    for got, want in zip(errors, expected):
        assert math.isclose(got, want, rel_tol=0.05), (got, want)


def test_convergence_is_quadratic_not_linear():
    """The article claims the number of correct digits doubles each step.

    Quantitatively: the next error divided by the square of the current one
    settles at about 1/(2*sqrt(2)) = 0.3536. If convergence were merely
    linear, this ratio would blow up instead of settling.
    """
    ratios = m.error_ratio(5)
    assert len(ratios) >= 3
    for r in ratios[-3:]:
        assert math.isclose(r, 1 / (2 * math.sqrt(2)), rel_tol=0.10), r


# --------------------------------------------------------------------------
# Floating point
# --------------------------------------------------------------------------

def test_point_one_plus_point_two_is_not_point_three():
    """The article's headline fact."""
    result = m.sum_check()
    assert result["equal"] is False
    # The article quotes the size of the discrepancy
    assert math.isclose(result["difference"], 5.55e-17, rel_tol=0.02)


def test_stored_value_is_not_the_literal_written():
    """0.1 in source code does not store one tenth.

    The article's point is that this is a fact about binary representation,
    not about hardware imprecision, so check the exact stored rational.
    """
    from fractions import Fraction
    assert m.stored_value(0.1) != Fraction(1, 10)
    assert m.stored_value(0.1) == Fraction(3602879701896397, 36028797018963968)
    # And the stored value is genuinely the closest double to 1/10
    assert abs(m.stored_value(0.1) - Fraction(1, 10)) < Fraction(1, 10**17)


def test_binary_expansion_of_one_tenth_repeats():
    """0.1 in binary is 0.0001100110011... repeating, like 1/3 in decimal."""
    bits = m.binary_expansion(0.1, 40)
    assert bits.startswith("0001100110011001100110011001")
    # the repeating block is 1100, after a 0001 lead-in
    assert bits[4:8] == bits[8:12] == bits[12:16] == "1001" or bits[4:8] == "1001"


def test_addition_is_not_associative():
    """Same three numbers, different bracketing, different answers.

    The article quotes 1 and 0 for the huge-magnitude case.
    """
    result = m.associativity_check()
    assert result["equal"] is False
    assert result["left"] == 1.0
    assert result["right"] == 0.0


def test_associativity_fails_for_ordinary_numbers_too():
    """The version with numbers anyone would type. The article quotes both."""
    result = m.associativity_small_case()
    assert result["equal"] is False
    assert result["left"] == 0.6000000000000001
    assert result["right"] == 0.6


# --------------------------------------------------------------------------
# Catastrophic cancellation
# --------------------------------------------------------------------------

def test_textbook_variance_loses_precision_at_scale():
    """The article's claim: with prices around 10,000 and a spread of 0.01,
    the textbook formula loses most of its significant digits while Welford
    does not."""
    d = m.cancellation_demo(centre=10_000.0, spread=0.01, count=1000, seed=0)
    # Textbook formula is wrong in about the fourth significant figure
    assert d["textbook_relative_error"] > 1e-5
    # Welford is accurate to near machine precision
    assert d["welford_relative_error"] < 1e-9
    # And the gap between them is many orders of magnitude
    assert d["textbook_relative_error"] / d["welford_relative_error"] > 1e4


def test_both_formulas_agree_when_the_mean_is_small():
    """The cancellation is caused by the mean being large relative to the
    spread, not by the formula being wrong. Near zero, both are fine, which is
    what makes the failure hard to notice in testing."""
    d = m.cancellation_demo(centre=0.0, spread=1.0, count=1000, seed=0)
    assert math.isclose(d["textbook"], d["welford"], rel_tol=1e-10)


# --------------------------------------------------------------------------
# Float spacing
# --------------------------------------------------------------------------

def test_gap_grows_with_magnitude():
    """The number line is denser near zero. Each tenfold increase in
    magnitude multiplies the gap by roughly ten."""
    rows = m.float_spacing((1.0, 1e3, 1e6, 1e9, 1e12, 1e15))
    gaps = [r["gap"] for r in rows]
    assert all(b > a for a, b in zip(gaps, gaps[1:]))
    # The article quotes the gap at 1.0 and at 1e15
    assert math.isclose(gaps[0], 2.22e-16, rel_tol=0.01)
    assert math.isclose(gaps[-1], 0.125, rel_tol=0.01)


def test_gap_at_ten_thousand_matches_article():
    """Prices around 10,000: the article quotes the spacing there."""
    gap = math.ulp(10_000.0)
    assert math.isclose(gap, 1.82e-12, rel_tol=0.02), gap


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
