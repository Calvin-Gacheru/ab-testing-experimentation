from abkit import DONT_SHIP, INCONCLUSIVE, INVESTIGATE, SHIP, decide, srm_test, two_proportion_test


def test_significant_win_ships():
    r = two_proportion_test(1000, 10_000, 1150, 10_000)
    assert decide(r, 0.01).call == SHIP


def test_significant_loss_does_not_ship():
    r = two_proportion_test(1150, 10_000, 1000, 10_000)
    assert decide(r, 0.01).call == DONT_SHIP


def test_flat_and_precise_does_not_ship():
    r = two_proportion_test(10_000, 100_000, 10_020, 100_000)
    assert decide(r, 0.01).call == DONT_SHIP


def test_flat_and_noisy_is_inconclusive():
    r = two_proportion_test(100, 1000, 105, 1000)
    assert decide(r, 0.01).call == INCONCLUSIVE


def test_srm_failure_blocks_decision():
    r = two_proportion_test(1000, 10_000, 1150, 10_000)
    srm = srm_test({"a": 50_000, "b": 52_000})
    assert decide(r, 0.01, srm=srm).call == INVESTIGATE


def test_harmed_guardrail_blocks_ship():
    win = two_proportion_test(1000, 10_000, 1150, 10_000, metric="conversion")
    harm = two_proportion_test(500, 10_000, 650, 10_000, metric="refund_rate")
    d = decide(win, 0.01, guardrails=[harm], guardrail_higher_is_better=[False])
    assert d.call == DONT_SHIP


def test_lower_is_better_metric():
    r = two_proportion_test(1150, 10_000, 1000, 10_000, metric="churn")
    assert decide(r, 0.01, higher_is_better=False).call == SHIP
