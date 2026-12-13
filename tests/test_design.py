import math

import numpy as np
import pytest
from scipy import stats

from abkit import (duration_days, mde_means, mde_proportions, power_proportions,
                   sample_size_means, sample_size_proportions)


def test_sample_size_proportions_hits_target_power_by_simulation():
    ss = sample_size_proportions(0.19, 0.01)  # 19% -> 20%
    rng = np.random.default_rng(0)
    sims = 4000
    xc = rng.binomial(ss.n_control, 0.19, sims)
    xt = rng.binomial(ss.n_treatment, 0.20, sims)
    pc, pt = xc / ss.n_control, xt / ss.n_treatment
    pool = (xc + xt) / (ss.n_control + ss.n_treatment)
    z = (pt - pc) / np.sqrt(pool * (1 - pool) * (1 / ss.n_control + 1 / ss.n_treatment))
    power = (np.abs(z) > 1.959964).mean()
    assert abs(power - 0.80) < 0.025


def test_relative_and_absolute_mde_agree():
    a = sample_size_proportions(0.10, 0.01, "absolute")
    r = sample_size_proportions(0.10, 0.10, "relative")
    assert a.n_control == r.n_control


def test_unequal_split_needs_more_users_in_total():
    equal = sample_size_proportions(0.2, 0.02)
    skewed = sample_size_proportions(0.2, 0.02, ratio=0.25)
    assert skewed.n_total > equal.n_total


def test_sample_size_means_matches_closed_form():
    ss = sample_size_means(100, sd=40, mde=2)
    expected = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 * 40**2 * 2 / 2**2
    assert ss.n_control == math.ceil(expected)


def test_sample_size_means_close_to_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.power")
    ss = sample_size_means(100, sd=40, mde=2)
    n_sm = sm.tt_ind_solve_power(effect_size=2 / 40, alpha=0.05, power=0.8)
    assert abs(ss.n_control - n_sm) / n_sm < 0.01


def test_mde_is_inverse_of_power():
    mde = mde_proportions(0.05, 20_000)
    assert abs(power_proportions(0.05, mde, 20_000) - 0.80) < 1e-6


def test_mde_means_shrinks_with_sqrt_n():
    assert abs(mde_means(10, 400) / mde_means(10, 1600) - 2) < 1e-9


def test_duration_rounds_up_to_full_weeks():
    assert duration_days(10_000, 1_000) == 14
    assert duration_days(1_000, 1_000) == 7
    assert duration_days(10_000, 1_000, traffic_share=0.5) == 21


def test_power_at_zero_effect_is_alpha():
    assert abs(power_proportions(0.19, 1e-9, 40_000) - 0.05) < 1e-4
