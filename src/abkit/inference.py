"""
Effect estimation: point estimates, confidence intervals and p-values.

* ``two_proportion_test``  - binary metrics (conversion, retention)
* ``welch_test``           - continuous metrics (revenue, sessions)
* ``bootstrap_test``       - any statistic, e.g. the median of a skewed metric
* ``holm_adjust``          - control false positives across several metrics

Every function returns a ``TestResult`` with the absolute difference
(treatment - control), the relative lift (treatment / control - 1), and a
confidence interval for both.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class TestResult:
    __test__ = False  # stop pytest collecting this as a test class

    metric: str
    method: str
    n_control: int
    n_treatment: int
    control: float
    treatment: float
    abs_diff: float
    abs_ci_low: float
    abs_ci_high: float
    rel_lift: float
    rel_ci_low: float
    rel_ci_high: float
    p_value: float
    alpha: float = 0.05
    p_adjusted: float | None = None

    @property
    def significant(self) -> bool:
        p = self.p_adjusted if self.p_adjusted is not None else self.p_value
        return p < self.alpha

    def to_dict(self) -> dict:
        d = asdict(self)
        d["significant"] = self.significant
        return d

    def __str__(self) -> str:
        p = f"p={self.p_value:.4g}" + (f" (adj {self.p_adjusted:.4g})" if self.p_adjusted is not None else "")
        return (
            f"{self.metric} [{self.method}]: control {self.control:.4g} vs treatment {self.treatment:.4g} | "
            f"diff {self.abs_diff:+.4g} ({1 - self.alpha:.0%} CI {self.abs_ci_low:+.4g} to {self.abs_ci_high:+.4g}) | "
            f"lift {self.rel_lift:+.2%} ({self.rel_ci_low:+.2%} to {self.rel_ci_high:+.2%}) | {p}"
        )


def results_frame(results: Sequence[TestResult]) -> pd.DataFrame:
    """Tidy table of several results (one row per metric)."""
    return pd.DataFrame([r.to_dict() for r in results])


def _relative_ci(m_c: float, m_t: float, var_mc: float, var_mt: float, z: float) -> tuple[float, float, float]:
    """Relative lift and CI with the delta method on the log ratio.

    log(m_t / m_c) has variance ~ var_mt / m_t^2 + var_mc / m_c^2. Working on
    the log scale keeps the interval asymmetric and the lower bound above -100%.
    """
    if m_c <= 0 or m_t <= 0:
        return (m_t / m_c - 1 if m_c else float("nan")), float("nan"), float("nan")
    se_log = math.sqrt(var_mt / m_t**2 + var_mc / m_c**2)
    log_r = math.log(m_t / m_c)

    def _exp(v: float) -> float:
        return math.exp(v) if v < 700 else float("inf")  # avoid overflow when m_c is ~0

    return _exp(log_r) - 1, _exp(log_r - z * se_log) - 1, _exp(log_r + z * se_log) - 1


def two_proportion_test(
    successes_control: int,
    n_control: int,
    successes_treatment: int,
    n_treatment: int,
    metric: str = "conversion",
    alpha: float = 0.05,
) -> TestResult:
    """Two-sided z-test for a difference in proportions.

    The test statistic uses the pooled SE (correct under H0); the confidence
    interval uses the unpooled SE (correct under H1).
    """
    p_c, p_t = successes_control / n_control, successes_treatment / n_treatment
    z = stats.norm.ppf(1 - alpha / 2)

    p_pool = (successes_control + successes_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    z_stat = (p_t - p_c) / se_pool if se_pool > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z_stat))

    var_c, var_t = p_c * (1 - p_c) / n_control, p_t * (1 - p_t) / n_treatment
    se = math.sqrt(var_c + var_t)
    diff = p_t - p_c
    rel, rel_lo, rel_hi = _relative_ci(p_c, p_t, var_c, var_t, z)
    return TestResult(metric, "two-proportion z-test", n_control, n_treatment, p_c, p_t,
                      diff, diff - z * se, diff + z * se, rel, rel_lo, rel_hi, float(p_value), alpha)


def welch_test(control: np.ndarray, treatment: np.ndarray, metric: str = "metric",
               alpha: float = 0.05) -> TestResult:
    """Welch's t-test for a difference in means (unequal variances).

    With tens of thousands of users per arm the CLT makes this valid even for
    very skewed metrics such as revenue; check the bootstrap if in doubt.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = len(c), len(t)
    m_c, m_t = c.mean(), t.mean()
    var_c, var_t = c.var(ddof=1) / n_c, t.var(ddof=1) / n_t
    se = math.sqrt(var_c + var_t)
    df = (var_c + var_t) ** 2 / (var_c**2 / (n_c - 1) + var_t**2 / (n_t - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    diff = m_t - m_c
    p_value = 2 * stats.t.sf(abs(diff / se), df)
    rel, rel_lo, rel_hi = _relative_ci(m_c, m_t, var_c, var_t, tcrit)
    return TestResult(metric, "Welch t-test", n_c, n_t, float(m_c), float(m_t), float(diff),
                      float(diff - tcrit * se), float(diff + tcrit * se), rel, rel_lo, rel_hi,
                      float(p_value), alpha)


def bootstrap_test(
    control: np.ndarray,
    treatment: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    metric: str = "metric",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> TestResult:
    """Percentile bootstrap for any statistic (median, trimmed mean, p90...).

    The p-value is the two-sided share of bootstrap differences on the other
    side of zero (a standard bootstrap approximation).
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    s_c, s_t = statistic(c), statistic(t)
    diffs = np.empty(n_boot)
    rels = np.empty(n_boot)
    for i in range(n_boot):
        bc = statistic(c[rng.integers(0, len(c), len(c))])
        bt = statistic(t[rng.integers(0, len(t), len(t))])
        diffs[i] = bt - bc
        rels[i] = bt / bc - 1 if bc != 0 else np.nan
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    rlo, rhi = np.nanpercentile(rels, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_value = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return TestResult(metric, f"bootstrap ({statistic.__name__}, B={n_boot})", len(c), len(t),
                      float(s_c), float(s_t), float(s_t - s_c), float(lo), float(hi),
                      float(s_t / s_c - 1) if s_c else float("nan"), float(rlo), float(rhi),
                      float(p_value), alpha)


def holm_adjust(results: Sequence[TestResult]) -> list[TestResult]:
    """Holm-Bonferroni correction across a family of tests (in place + returned).

    Use it whenever you look at several metrics or several variants: with 10
    independent metrics at alpha = 0.05, the chance of at least one false
    "win" is about 40%.
    """
    m = len(results)
    order = np.argsort([r.p_value for r in results])
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * results[idx].p_value)
        running = max(running, adj)  # keep adjusted p-values monotone
        results[idx].p_adjusted = running
    return list(results)


def standardized_mean_difference(control: np.ndarray, treatment: np.ndarray) -> float:
    """Covariate balance check. |SMD| < 0.1 is the usual rule for 'balanced'."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    pooled = math.sqrt((c.var(ddof=1) + t.var(ddof=1)) / 2)
    return float((t.mean() - c.mean()) / pooled) if pooled > 0 else 0.0
