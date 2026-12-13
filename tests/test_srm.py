import pytest

from abkit import srm_test


def test_balanced_split_passes():
    assert srm_test({"a": 50_000, "b": 50_050}).status == "pass"


def test_cookie_cats_split_is_a_warning():
    r = srm_test({"gate_30": 44_700, "gate_40": 45_489})
    assert r.status == "warn"
    assert r.p_value == pytest.approx(0.0086, abs=0.0002)


def test_one_percent_imbalance_is_a_warning():
    # 50,000 vs 51,000 looks small but is p ~ 0.002
    assert srm_test({"a": 50_000, "b": 51_000}).status == "warn"


def test_large_imbalance_fails():
    assert srm_test({"a": 50_000, "b": 52_000}).status == "fail"


def test_custom_allocation():
    # 90/10 split observed exactly as planned
    assert srm_test({"a": 90_000, "b": 10_000}, [0.9, 0.1]).status == "pass"
    # same counts tested against 50/50 fail badly
    assert srm_test({"a": 90_000, "b": 10_000}).status == "fail"


def test_three_arms():
    r = srm_test({"x": 21_307, "y": 21_387, "z": 21_306})
    assert r.status == "pass"
