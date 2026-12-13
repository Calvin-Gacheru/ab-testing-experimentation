"""
CUPED: Controlled-experiment Using Pre-Experiment Data (Deng et al., 2013).

Idea: part of the noise in a metric is predictable from what users did
BEFORE the experiment. Subtract that predictable part and the treatment
effect stays the same while the variance shrinks:

    Y_cuped = Y - theta * (X - mean(X)),   theta = cov(X, Y) / var(X)

Variance falls by a factor of (1 - rho^2), where rho = corr(X, Y). That is
equivalent to running the test on 1 / (1 - rho^2) times as many users.

Rules that keep it unbiased:
  * X must be measured BEFORE assignment (it cannot be affected by treatment);
  * theta is estimated on the pooled data (both arms together).

With several covariates this generalises to regression adjustment: theta
becomes the vector of OLS coefficients of Y on X.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .inference import TestResult, welch_test


@dataclass
class CupedResult:
    metric: str
    covariates: list[str]
    theta: np.ndarray
    variance_reduction: float  # 1 - var(adjusted) / var(raw)
    equivalent_sample_multiplier: float  # 1 / (1 - variance_reduction)
    raw: TestResult
    adjusted: TestResult

    @property
    def ci_width_reduction(self) -> float:
        raw_w = self.raw.abs_ci_high - self.raw.abs_ci_low
        adj_w = self.adjusted.abs_ci_high - self.adjusted.abs_ci_low
        return 1 - adj_w / raw_w

    def summary(self) -> dict:
        return {
            "metric": self.metric,
            "covariates": ", ".join(self.covariates),
            "variance_reduction": self.variance_reduction,
            "ci_width_reduction": self.ci_width_reduction,
            "equivalent_sample_multiplier": self.equivalent_sample_multiplier,
            "raw_diff": self.raw.abs_diff,
            "raw_ci": (self.raw.abs_ci_low, self.raw.abs_ci_high),
            "raw_p": self.raw.p_value,
            "cuped_diff": self.adjusted.abs_diff,
            "cuped_ci": (self.adjusted.abs_ci_low, self.adjusted.abs_ci_high),
            "cuped_p": self.adjusted.p_value,
        }


def cuped_adjust(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (adjusted metric, theta). X is (n,) or (n, k); pooled over all arms."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    theta, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    return y - Xc @ theta, theta


def cuped_test(
    df: pd.DataFrame,
    metric: str,
    covariates: Sequence[str],
    group_col: str,
    control: str,
    treatment: str,
    alpha: float = 0.05,
) -> CupedResult:
    """Compare control vs treatment on ``metric`` with and without CUPED.

    Only rows from the two arms are used, so theta is pooled across exactly the
    users being compared. Categorical covariates must be one-hot encoded first.
    """
    d = df[df[group_col].isin([control, treatment])]
    y = d[metric].to_numpy(dtype=float)
    X = d[list(covariates)].to_numpy(dtype=float)
    y_adj, theta = cuped_adjust(y, X)
    is_t = (d[group_col] == treatment).to_numpy()

    raw = welch_test(y[~is_t], y[is_t], metric=metric, alpha=alpha)
    adj = welch_test(y_adj[~is_t], y_adj[is_t], metric=f"{metric} (CUPED)", alpha=alpha)
    # Report the adjusted effect relative to the raw control mean: CUPED moves
    # each arm's mean slightly, but the business baseline is the raw one.
    adj.control, adj.treatment = raw.control, raw.control + adj.abs_diff
    adj.rel_lift = adj.abs_diff / raw.control
    adj.rel_ci_low = adj.abs_ci_low / raw.control
    adj.rel_ci_high = adj.abs_ci_high / raw.control
    adj.method = "Welch t-test on CUPED-adjusted metric"

    vr = 1 - y_adj.var(ddof=1) / y.var(ddof=1)
    return CupedResult(metric, list(covariates), theta, float(vr), float(1 / (1 - vr)), raw, adj)
