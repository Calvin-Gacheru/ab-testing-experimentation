import numpy as np
import pytest
from scipy import stats

from abkit import (bootstrap_test, holm_adjust, standardized_mean_difference,
                   two_proportion_test, welch_test)


def test_two_proportion_p_value_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.proportion")
    r = two_proportion_test(8502, 44700, 8279, 45489)
    _, p = sm.proportions_ztest([8279, 8502], [45489, 44700])
    assert r.p_value == pytest.approx(p, rel=1e-9)


def test_two_proportion_ci_coverage():
    rng = np.random.default_rng(1)
    hits, sims = 0, 3000
    for _ in range(sims):
        xc, xt = rng.binomial(5000, 0.10), rng.binomial(5000, 0.12)
        r = two_proportion_test(xc, 5000, xt, 5000)
        hits += r.abs_ci_low <= 0.02 <= r.abs_ci_high
    assert abs(hits / sims - 0.95) < 0.015


def test_relative_ci_contains_point_and_is_asymmetric():
    r = two_proportion_test(100, 1000, 130, 1000)
    assert r.rel_ci_low < r.rel_lift < r.rel_ci_high
    assert (r.rel_ci_high - r.rel_lift) > (r.rel_lift - r.rel_ci_low)


def test_welch_matches_scipy():
    rng = np.random.default_rng(2)
    c, t = rng.exponential(10, 3000), rng.exponential(11, 2500)
    r = welch_test(c, t)
    assert r.p_value == pytest.approx(stats.ttest_ind(t, c, equal_var=False).pvalue, rel=1e-9)


def test_bootstrap_mean_ci_close_to_welch():
    rng = np.random.default_rng(3)
    c, t = rng.normal(10, 2, 4000), rng.normal(10.2, 2, 4000)
    w = welch_test(c, t)
    b = bootstrap_test(c, t, np.mean, n_boot=1500)
    assert abs(b.abs_ci_low - w.abs_ci_low) < 0.02
    assert abs(b.abs_ci_high - w.abs_ci_high) < 0.02


def test_holm_matches_statsmodels():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    ps = [0.01, 0.04, 0.03, 0.20]
    rs = [two_proportion_test(10, 100, 10, 100) for _ in ps]
    for r, p in zip(rs, ps):
        r.p_value = p
    holm_adjust(rs)
    expected = mt.multipletests(ps, method="holm")[1]
    assert [r.p_adjusted for r in rs] == pytest.approx(list(expected))


def test_aa_false_positive_rate_is_alpha():
    rng = np.random.default_rng(4)
    sims = 4000
    pos = sum(two_proportion_test(rng.binomial(4000, .2), 4000, rng.binomial(4000, .2), 4000).significant
              for _ in range(sims))
    assert abs(pos / sims - 0.05) < 0.01


def test_smd_zero_for_identical_groups():
    x = np.arange(100.0)
    assert standardized_mean_difference(x, x) == 0
