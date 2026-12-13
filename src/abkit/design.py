"""
Experiment design: sample size, minimum detectable effect (MDE), power and
test duration. Run this BEFORE the experiment starts.

Conventions
-----------
* ``ratio`` = n_treatment / n_control (1.0 for a 50/50 split).
* MDE can be ``"absolute"`` (percentage points for proportions, units for
  means) or ``"relative"`` (fraction of the baseline, e.g. 0.05 = +5%).
* All tests are two-sided unless ``two_sided=False``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import optimize, stats


def _z(alpha: float, two_sided: bool) -> float:
    return stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)


def _absolute_delta(baseline: float, mde: float, mde_type: str) -> float:
    if mde_type == "absolute":
        return mde
    if mde_type == "relative":
        return baseline * mde
    raise ValueError("mde_type must be 'absolute' or 'relative'")


@dataclass(frozen=True)
class SampleSize:
    n_control: int
    n_treatment: int
    baseline: float
    target: float
    alpha: float
    power: float

    @property
    def n_total(self) -> int:
        return self.n_control + self.n_treatment

    def __str__(self) -> str:
        return (
            f"n_control={self.n_control:,}  n_treatment={self.n_treatment:,}  "
            f"total={self.n_total:,}  (baseline {self.baseline:.4g} -> {self.target:.4g}, "
            f"alpha={self.alpha}, power={self.power})"
        )


def sample_size_proportions(
    baseline: float,
    mde: float,
    mde_type: str = "absolute",
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> SampleSize:
    """Sample size for comparing two proportions (conversion, retention).

    Uses the standard normal-approximation formula with the pooled variance
    under H0 and unpooled variance under H1 (Fleiss).
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    delta = _absolute_delta(baseline, mde, mde_type)
    p1, p2 = baseline, baseline + delta
    if not 0 < p2 < 1:
        raise ValueError("baseline + MDE must stay between 0 and 1")

    z_a, z_b = _z(alpha, two_sided), stats.norm.ppf(power)
    p_bar = (p1 + ratio * p2) / (1 + ratio)
    num = (
        z_a * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
        + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)
    ) ** 2
    n_c = math.ceil(num / delta**2)
    return SampleSize(n_c, math.ceil(n_c * ratio), p1, p2, alpha, power)


def sample_size_means(
    baseline_mean: float,
    sd: float,
    mde: float,
    mde_type: str = "absolute",
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> SampleSize:
    """Sample size for comparing two means (revenue per user, sessions).

    ``sd`` is the standard deviation of the metric per user. With CUPED, pass
    the *adjusted* SD (``sd * sqrt(1 - rho**2)``) to get the reduced sample size.
    """
    delta = _absolute_delta(baseline_mean, mde, mde_type)
    z_a, z_b = _z(alpha, two_sided), stats.norm.ppf(power)
    n_c = math.ceil((z_a + z_b) ** 2 * sd**2 * (1 + 1 / ratio) / delta**2)
    return SampleSize(n_c, math.ceil(n_c * ratio), baseline_mean, baseline_mean + delta, alpha, power)


def power_proportions(
    baseline: float,
    mde: float,
    n_control: int,
    mde_type: str = "absolute",
    alpha: float = 0.05,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> float:
    """Power to detect ``mde`` with ``n_control`` users in control."""
    delta = _absolute_delta(baseline, mde, mde_type)
    p1, p2 = baseline, baseline + delta
    n_t = n_control * ratio
    p_bar = (p1 * n_control + p2 * n_t) / (n_control + n_t)
    se0 = math.sqrt(p_bar * (1 - p_bar) * (1 / n_control + 1 / n_t))
    se1 = math.sqrt(p1 * (1 - p1) / n_control + p2 * (1 - p2) / n_t)
    z_a = _z(alpha, two_sided)
    power = stats.norm.cdf((abs(delta) - z_a * se0) / se1)
    if two_sided:  # small chance of significance in the wrong direction
        power += stats.norm.cdf((-abs(delta) - z_a * se0) / se1)
    return float(power)


def mde_proportions(
    baseline: float,
    n_control: int,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> float:
    """Smallest absolute lift detectable with the given sample (positive direction)."""
    upper = (1 - baseline) * 0.999
    return float(
        optimize.brentq(
            lambda d: power_proportions(baseline, d, n_control, "absolute", alpha, ratio, two_sided) - power,
            1e-7,
            upper,
        )
    )


def mde_means(sd: float, n_control: int, alpha: float = 0.05, power: float = 0.80,
              ratio: float = 1.0, two_sided: bool = True) -> float:
    """Smallest absolute difference in means detectable with the given sample."""
    z_a, z_b = _z(alpha, two_sided), stats.norm.ppf(power)
    return (z_a + z_b) * sd * math.sqrt(1 / n_control + 1 / (n_control * ratio))


def duration_days(n_total: int, eligible_users_per_day: float, traffic_share: float = 1.0,
                  min_days: int = 7) -> int:
    """Days needed to collect ``n_total`` users, rounded UP to whole weeks.

    Whole weeks avoid day-of-week bias (weekend users behave differently).
    ``traffic_share`` is the fraction of eligible traffic put in the test.
    """
    days = math.ceil(n_total / (eligible_users_per_day * traffic_share))
    return max(min_days, math.ceil(days / 7) * 7)
