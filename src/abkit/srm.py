"""
Sample Ratio Mismatch (SRM) check.

If users were meant to be split 50/50 but the observed split is off by more
than chance allows, the randomisation or logging is broken (bots filtered in
one arm only, a redirect that drops users, a crash in one variant...). Any
effect estimate from such a test is suspect, however significant it looks.

Thresholds follow common industry practice (e.g. Microsoft's ExP and
Fabijan et al., 2019): p < 0.001 is a hard failure; 0.001-0.01 is a warning
worth investigating before trusting the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

FAIL_P = 0.001
WARN_P = 0.01


@dataclass(frozen=True)
class SRMResult:
    observed: dict[str, int]
    expected: dict[str, float]
    chi2: float
    p_value: float
    status: str  # "pass" | "warn" | "fail"
    observed_share: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        parts = ", ".join(
            f"{k}: {v:,} ({self.observed_share[k]:.2%} vs {self.expected[k] / sum(self.expected.values()):.2%} expected)"
            for k, v in self.observed.items()
        )
        return f"SRM {self.status.upper()}: chi2={self.chi2:.2f}, p={self.p_value:.4g} | {parts}"


def srm_test(
    counts: Mapping[str, int],
    expected_ratios: Sequence[float] | None = None,
    fail_p: float = FAIL_P,
    warn_p: float = WARN_P,
) -> SRMResult:
    """Chi-square goodness-of-fit test of observed group sizes vs the planned split.

    Parameters
    ----------
    counts : {"control": 50123, "treatment": 49877}
    expected_ratios : planned allocation, e.g. [0.5, 0.5] or [1, 1, 1].
        Defaults to an equal split.
    """
    names = list(counts)
    obs = np.array([counts[n] for n in names], dtype=float)
    ratios = np.ones(len(obs)) if expected_ratios is None else np.asarray(expected_ratios, dtype=float)
    if len(ratios) != len(obs):
        raise ValueError("expected_ratios must have one entry per group")
    exp = obs.sum() * ratios / ratios.sum()
    chi2, p = stats.chisquare(obs, exp)
    status = "fail" if p < fail_p else "warn" if p < warn_p else "pass"
    return SRMResult(
        observed={n: int(o) for n, o in zip(names, obs)},
        expected={n: float(e) for n, e in zip(names, exp)},
        chi2=float(chi2),
        p_value=float(p),
        status=status,
        observed_share={n: float(o / obs.sum()) for n, o in zip(names, obs)},
    )
