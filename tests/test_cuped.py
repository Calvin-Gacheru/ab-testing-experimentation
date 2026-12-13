import numpy as np
import pandas as pd

from abkit import cuped_adjust, cuped_test


def _sim(n, rho, effect, rng):
    x = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    y_base = rho * x + np.sqrt(1 - rho**2) * noise
    g = rng.integers(0, 2, n)
    y = y_base + effect * g
    return pd.DataFrame({"x": x, "y": y, "g": np.where(g == 1, "t", "c")})


def test_variance_reduction_is_rho_squared():
    rng = np.random.default_rng(10)
    df = _sim(200_000, 0.6, 0.0, rng)
    r = cuped_test(df, "y", ["x"], "g", "c", "t")
    assert abs(r.variance_reduction - 0.36) < 0.01


def test_cuped_is_unbiased():
    rng = np.random.default_rng(11)
    ests = [cuped_test(_sim(4000, 0.7, 0.1, rng), "y", ["x"], "g", "c", "t").adjusted.abs_diff
            for _ in range(400)]
    assert abs(np.mean(ests) - 0.1) < 0.005


def test_cuped_keeps_false_positive_rate():
    rng = np.random.default_rng(12)
    pos = sum(cuped_test(_sim(2000, 0.7, 0.0, rng), "y", ["x"], "g", "c", "t").adjusted.significant
              for _ in range(1500))
    assert abs(pos / 1500 - 0.05) < 0.015


def test_theta_equals_cov_over_var():
    rng = np.random.default_rng(13)
    x = rng.normal(size=5000)
    y = 2.5 * x + rng.normal(size=5000)
    _, theta = cuped_adjust(y, x)
    assert abs(theta[0] - np.cov(x, y)[0, 1] / np.var(x, ddof=1)) < 1e-9


def test_cuped_narrows_ci():
    rng = np.random.default_rng(14)
    r = cuped_test(_sim(20_000, 0.8, 0.05, rng), "y", ["x"], "g", "c", "t")
    assert r.ci_width_reduction > 0.3
