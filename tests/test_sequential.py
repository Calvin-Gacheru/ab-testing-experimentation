import numpy as np
import pytest

from abkit import obf_spending, obrien_fleming_boundaries, sequential_fpr, simulate_peeking


def test_single_look_fpr_is_alpha():
    r = simulate_peeking(0.2, 20_000, 1, n_sims=20_000)
    assert abs(r.fpr_any_look - 0.05) < 0.007


def test_daily_peeking_inflates_false_positives():
    r = simulate_peeking(0.2, 28_000, 14, n_sims=20_000)
    assert r.fpr_any_look > 0.15
    assert abs(r.fpr_single_look - 0.05) < 0.007


def test_obf_boundaries_match_published_values():
    # Lan-DeMets OBF, 5 equally spaced looks, two-sided alpha 0.05
    # (e.g. gsDesign / Jennison & Turnbull): 4.877, 3.357, 2.680, 2.290, 2.031
    b = obrien_fleming_boundaries(5)["z_boundary"].to_numpy()
    assert b == pytest.approx([4.877, 3.357, 2.680, 2.290, 2.031], abs=0.005)


def test_boundaries_decrease():
    b = obrien_fleming_boundaries(8)["z_boundary"].to_numpy()
    assert np.all(np.diff(b) < 0)


def test_spending_ends_at_alpha():
    assert obf_spending(np.array([1.0]))[0] == pytest.approx(0.05)


def test_obf_keeps_fpr_at_alpha():
    b = obrien_fleming_boundaries(14)
    assert abs(sequential_fpr(b, 0.2, 28_000, n_sims=20_000) - 0.05) < 0.008


def test_many_looks_boundaries_are_finite():
    # With 14+ looks the alpha spent at look 1 is ~1e-16; it must not underflow to inf
    b = obrien_fleming_boundaries(30)["z_boundary"].to_numpy()
    assert np.all(np.isfinite(b))
    assert b[0] > 8
