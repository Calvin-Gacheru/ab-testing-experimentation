"""
Peeking and sequential testing.

The problem: a fixed-horizon test promises a 5% false positive rate only if
you look at the p-value ONCE, at the planned sample size. Checking every day
and stopping at the first p < 0.05 gives the noise many chances to cross the
line. With 14 daily looks the real false positive rate is several times 5%.

Two tools here:
  * ``simulate_peeking`` - A/A simulation that measures the damage;
  * ``obrien_fleming_boundaries`` - group-sequential boundaries (Lan-DeMets
    O'Brien-Fleming alpha spending) that let you look at every planned
    checkpoint and still keep the overall false positive rate at alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PeekingResult:
    n_looks: int
    n_sims: int
    alpha: float
    fpr_single_look: float
    fpr_any_look: float

    def __str__(self) -> str:
        return (
            f"A/A, {self.n_looks} looks, {self.n_sims:,} sims: false positive rate "
            f"{self.fpr_single_look:.1%} when looking once vs {self.fpr_any_look:.1%} "
            f"when stopping at the first p < {self.alpha}"
        )


def _z_paths(p: float, n_per_look: int, n_looks: int, n_sims: int, rng) -> np.ndarray:
    """Z-statistics at each look for A/A tests on a binary metric. Shape (n_sims, n_looks)."""
    xc = rng.binomial(n_per_look, p, size=(n_sims, n_looks)).cumsum(axis=1)
    xt = rng.binomial(n_per_look, p, size=(n_sims, n_looks)).cumsum(axis=1)
    n = n_per_look * np.arange(1, n_looks + 1)
    pc, pt = xc / n, xt / n
    pool = (xc + xt) / (2 * n)
    se = np.sqrt(pool * (1 - pool) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pt - pc) / se, 0.0)
    return z


def simulate_peeking(p: float, n_per_group: int, n_looks: int, alpha: float = 0.05,
                     n_sims: int = 20_000, seed: int = 7) -> PeekingResult:
    """False positive rate of 'stop at the first significant look' in A/A tests.

    Users arrive evenly; the test is checked after each 1/n_looks of the
    planned sample. Both arms share the same true rate ``p``.
    """
    rng = np.random.default_rng(seed)
    z = _z_paths(p, n_per_group // n_looks, n_looks, n_sims, rng)
    crit = stats.norm.ppf(1 - alpha / 2)
    return PeekingResult(
        n_looks, n_sims, alpha,
        fpr_single_look=float((np.abs(z[:, -1]) > crit).mean()),
        fpr_any_look=float((np.abs(z) > crit).any(axis=1).mean()),
    )


def peeking_curve(p: float, n_per_group: int, looks: list[int], alpha: float = 0.05,
                  n_sims: int = 20_000, seed: int = 7) -> pd.DataFrame:
    """False positive rate for several look schedules (for a chart)."""
    rows = []
    for k in looks:
        r = simulate_peeking(p, n_per_group, k, alpha, n_sims, seed)
        rows.append({"n_looks": k, "false_positive_rate": r.fpr_any_look})
    return pd.DataFrame(rows)


def obf_spending(t: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Cumulative two-sided alpha spent by information fraction t.

    Lan-DeMets O'Brien-Fleming spending applied to each side at alpha/2 (the
    convention used by gsDesign, rpact and Jennison & Turnbull):
        per side: a(t) = 2 - 2 * Phi(z_{alpha/4} / sqrt(t)),  total = 2 * a(t).
    Spends almost nothing early and most of alpha near the end.
    """
    t = np.asarray(t, dtype=float)
    # 2 - 2*Phi(x) written as 2*sf(x): exact even when the spend is ~1e-30
    per_side = 2 * stats.norm.sf(stats.norm.isf(alpha / 4) / np.sqrt(t))
    return 2 * per_side


def obrien_fleming_boundaries(n_looks: int, alpha: float = 0.05,
                              info_fractions: np.ndarray | None = None,
                              grid_step: float = 0.002) -> pd.DataFrame:
    """Two-sided |z| boundaries for planned looks (Lan-DeMets OBF spending).

    Computed exactly by numerical integration (Armitage-McPherson-Rowe
    recursion): the density of the score process is propagated look by look
    over the "keep going" region, and each boundary is solved so that the
    probability of first crossing at that look equals the alpha budgeted for
    it. Any look schedule works via ``info_fractions``.

    Stop and declare a winner at look k only if |z_k| > z_boundary_k.
    """
    t = np.arange(1, n_looks + 1) / n_looks if info_fractions is None else np.asarray(info_fractions, float)
    spend = obf_spending(t, alpha)
    targets = np.diff(np.concatenate([[0.0], spend]))

    # Score process S(t) ~ Brownian motion with Var = t; Z_k = S_k / sqrt(t_k).
    half_width = 9.0 * np.sqrt(t[-1])
    s = np.arange(-half_width, half_width + grid_step / 2, grid_step)
    density = None
    bounds = []
    for k, tk in enumerate(t):
        if k == 0:
            density = stats.norm.pdf(s, scale=np.sqrt(tk))
        else:
            dt = tk - t[k - 1]
            kx = np.arange(-8 * np.sqrt(dt), 8 * np.sqrt(dt) + grid_step / 2, grid_step)
            kernel = stats.norm.pdf(kx, scale=np.sqrt(dt)) * grid_step
            density = np.convolve(density, kernel, mode="same")

        # P(|S_k| > c) for any c, from the cumulative mass on the grid
        mass = density * grid_step
        abs_s = np.abs(s)
        order = np.argsort(-abs_s)
        tail_c = abs_s[order]
        tail_p = np.cumsum(mass[order])
        target = targets[k]
        if k == 0 or target < 1e-9:
            # Exact (first look) or near-exact (alpha budget too small for the grid):
            # almost no path has crossed yet, so P(|Z_k| > b) ~= target, b = isf(target/2).
            c = float(stats.norm.isf(target / 2) * np.sqrt(tk))
        else:
            c = float(np.interp(target, tail_p, tail_c))
        bounds.append(c / np.sqrt(tk))
        density = np.where(abs_s <= c, density, 0.0)  # paths that cross stop here

    return pd.DataFrame({
        "look": np.arange(1, len(t) + 1),
        "info_fraction": t,
        "z_boundary": bounds,
        "nominal_p_boundary": [2 * stats.norm.sf(b) if np.isfinite(b) else 0.0 for b in bounds],
        "cumulative_alpha_spent": spend,
    })


def sequential_fpr(boundaries: pd.DataFrame, p: float, n_per_group: int, n_sims: int = 20_000,
                   seed: int = 7) -> float:
    """Check a boundary set on A/A simulations: should be close to alpha."""
    rng = np.random.default_rng(seed)
    k = len(boundaries)
    z = np.abs(_z_paths(p, n_per_group // k, k, n_sims, rng))
    return float((z > boundaries["z_boundary"].to_numpy()).any(axis=1).mean())


def z_path_from_data(control: np.ndarray, treatment: np.ndarray, n_looks: int) -> pd.DataFrame:
    """Z-statistic and naive p-value at each look, for binary data in arrival order."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    rows = []
    for k in range(1, n_looks + 1):
        nc, nt = int(len(c) * k / n_looks), int(len(t) * k / n_looks)
        xc, xt = c[:nc].sum(), t[:nt].sum()
        pc, pt = xc / nc, xt / nt
        pool = (xc + xt) / (nc + nt)
        se = np.sqrt(pool * (1 - pool) * (1 / nc + 1 / nt))
        zk = (pt - pc) / se
        rows.append({"look": k, "n_control": nc, "n_treatment": nt, "diff": pt - pc,
                     "z": zk, "p_value": 2 * stats.norm.sf(abs(zk))})
    return pd.DataFrame(rows)
