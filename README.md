# A/B Testing & Experimentation Toolkit

A tested Python toolkit (`abkit`) and an end-to-end analysis of two real
experiments, from the sample-size calculation **before** launch to a written
ship / don't-ship decision **after** it.

| | **Cookie Cats** (mobile game) | **Hillstrom** (email marketing) |
|---|---|---|
| Change tested | First progress gate moved from level 30 to level 40 | Men's email vs women's email vs no email |
| Sample | 90,189 players, 2 arms | 64,000 customers, 3 arms |
| Primary metric | 7-day retention | Spend per customer (2 weeks) |
| **Decision** | **DON'T SHIP**: retention fell 0.82 pp | **SHIP the men's email**: +$0.77 per customer |

Full walkthrough with charts: [`notebooks/ab_testing_walkthrough.ipynb`](notebooks/ab_testing_walkthrough.ipynb)
(committed with outputs). Decision memo: [`reports/decision_memo.md`](reports/decision_memo.md).

---

## What this project demonstrates

| Step | Question it answers | Where |
|---|---|---|
| **1. Design** | How many users and how many days do we need? | `abkit.design`: sample size, MDE, power, duration |
| **2. Sample ratio mismatch** | Did randomisation and logging work? | `abkit.srm`: chi-square SRM test with pass / warn / fail |
| **3. Covariate balance** | Are the arms comparable before treatment? | `abkit.standardized_mean_difference` |
| **4. Effect estimation** | How big is the effect, and how sure are we? | `abkit.inference`: z-test, Welch t-test, bootstrap; absolute and relative CIs |
| **5. Multiple testing** | Are we fooled by checking many metrics and arms? | `abkit.holm_adjust` |
| **6. Variance reduction** | Can pre-experiment data give the same answer with fewer users? | `abkit.cuped`: CUPED / regression adjustment |
| **7. Peeking** | What happens if we check the dashboard every day? How can we look early safely? | `abkit.sequential`: A/A peeking simulation, O'Brien-Fleming boundaries |
| **8. Decision** | Ship, don't ship, or keep testing? | `abkit.decide`: explicit rule with written reasons and caveats |

---

## Results

### Cookie Cats: gate at level 40 vs level 30

| Metric | Gate 30 | Gate 40 | Difference (95% CI) | Holm-adjusted p |
|---|---:|---:|---|---:|
| **7-day retention** (primary) | 19.02% | 18.20% | **−0.82 pp** (−1.33 to −0.31) | **0.006** |
| 1-day retention (guardrail) | 44.82% | 44.23% | −0.59 pp (−1.24 to +0.06) | 0.22 |
| Game rounds, median | 17 | 16 | −1 (−1 to 0) | 0.31 |

- **Decision: DON'T SHIP.** Keep the gate at level 30.
- **Caveat:** the split is 44,700 vs 45,489 players. That is a borderline **sample ratio mismatch** (p = 0.0086): below the 1% warning line but above the 0.1% hard-fail line. The memo asks engineering to explain the imbalance before the test is closed.
- **Design check:** the planned MDE of 1 pp needed 24,641 players per arm (2 weeks at an assumed 6,000 installs a day). The collected sample could detect 0.74 pp.

### Hillstrom: email vs no email

| Arm vs no email | Spend / customer (95% CI) | Conversion | Visits |
|---|---|---|---|
| **Men's email** | **+$0.77** (+$0.49 to +$1.05) | +0.68 pp (+119%) | +7.66 pp (+72%) |
| Women's email | +$0.42 (+$0.17 to +$0.68) | +0.31 pp (+54%) | +4.52 pp (+43%) |

- Randomisation checks pass: SRM p = 0.90; every pre-period covariate has |SMD| < 0.02.
- All 6 comparisons stay significant after Holm correction.
- Men's beats women's on spend head-to-head: +$0.35 per customer (95% CI +$0.03 to +$0.66).
- **Decision: SHIP the men's email**, worth about $7,700 incremental spend per 10,000 customers over two weeks. Next step: uplift targeting.

### Peeking

| Times the p-value is checked | 1 | 3 | 7 | **14** | 30 |
|---|---|---|---|---|---|
| A/A false positive rate | 4.9% | 10.6% | 16.7% | **21.9%** | 28.0% |

With O'Brien-Fleming boundaries the same 14 daily looks keep the false
positive rate at **5.2%** (A/A check). On Cookie Cats, a naive peeker would
have stopped on day 6; the sequential boundary allows a valid stop on day 10,
four days early.

### CUPED: an honest result

| Metric | Variance removed | CI narrower by |
|---|---:|---:|
| Visit rate | 2.6–2.9% | 1.3–1.5% |
| Conversion | 0.2% | 0.1% |
| Spend | 0.1% | < 0.1% |

The available pre-period variables (last year's spend, recency, product
lines, channel) barely predict two-week behaviour, so CUPED doesn't change
any conclusion here. The notebook shows by simulation that CUPED removes
ρ² of the variance. With a same-metric pre-period covariate (ρ ≈ 0.7, common
in practice) that halves the sample needed. **Takeaway: log pre-period
metrics for every experiment user.**

---

## Quick start

```bash
bash scripts/get_data.sh      # Kaggle CLI for Cookie Cats, direct download for Hillstrom
./setup.sh                    # venv, install, 42 unit tests, re-run the notebook
```

Manual:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest
jupyter lab notebooks/ab_testing_walkthrough.ipynb
```

### Using the toolkit on your own test

```python
import abkit as ab

# Before the test
plan = ab.sample_size_proportions(baseline=0.12, mde=0.05, mde_type="relative")
days = ab.duration_days(plan.n_total, eligible_users_per_day=8_000)

# After the test
srm = ab.srm_test({"control": 50_112, "treatment": 49_870})
res = ab.two_proportion_test(6_020, 50_112, 6_410, 49_870, metric="checkout conversion")
guard = ab.two_proportion_test(1_210, 50_112, 1_190, 49_870, metric="refund rate")
print(ab.decide(res, practical_threshold=0.006, srm=srm,
                guardrails=[guard], guardrail_higher_is_better=[False]))

# Revenue with CUPED (pre_revenue measured before assignment)
cuped = ab.cuped_test(df, "revenue", ["pre_revenue"], "group", "control", "treatment")
print(cuped.summary())

# Planned interim looks without inflating false positives
bounds = ab.obrien_fleming_boundaries(n_looks=4)
```

---

## Project structure

```
ab-testing-experimentation/
├── README.md
├── setup.sh                      # one-command setup, tests, notebook
├── pyproject.toml                # installable package: pip install -e .
├── requirements.txt
├── src/abkit/
│   ├── __init__.py
│   ├── design.py                 # sample size, MDE, power, duration
│   ├── srm.py                    # sample ratio mismatch
│   ├── inference.py              # z-test, Welch, bootstrap, Holm, SMD, TestResult
│   ├── cuped.py                  # CUPED / regression adjustment
│   ├── sequential.py             # peeking simulation, O'Brien-Fleming boundaries
│   └── decision.py               # ship / don't ship rule
├── tests/                        # 42 tests
│   ├── test_design.py  test_srm.py  test_inference.py
│   ├── test_cuped.py   test_sequential.py  test_decision.py
│   └── conftest.py
├── notebooks/
│   └── ab_testing_walkthrough.ipynb
├── reports/                      # written by the notebook
│   ├── decision_memo.md
│   ├── cookie_cats_results.csv  hillstrom_results.csv  hillstrom_cuped.csv
│   └── obrien_fleming_14_looks.csv
├── scripts/get_data.sh
└── data/raw/                     # cookie_cats.csv, hillstrom.csv (not committed)
```

---

## How the statistics are verified

Each method is checked against an independent reference, not just run:

| Check | Reference |
|---|---|
| Two-proportion p-values | identical to `statsmodels.proportions_ztest` |
| Welch p-values | identical to `scipy.stats.ttest_ind(equal_var=False)` |
| Holm adjustment | identical to `statsmodels.multipletests(method="holm")` |
| Sample size for means | within 1% of `statsmodels.tt_ind_solve_power` |
| Sample size for proportions | simulated power at the computed n is 80% ± 2.5 pp |
| CI coverage | simulated 95% CIs contain the true effect 95% ± 1.5 pp of the time |
| A/A false positive rate | 5% ± 1 pp for the z-test and for CUPED |
| CUPED | unbiased in simulation; variance reduction = ρ² |
| O'Brien-Fleming boundaries | match published values for 5 looks (4.877, 3.357, 2.680, 2.290, 2.031) within 0.005 |
| Sequential A/A false positive rate | ≈ 5% with 14 looks |

---

## Methods in brief

- **Sample size (proportions):** normal approximation with pooled variance under H₀ and unpooled under H₁. Duration is rounded up to whole weeks to cover weekly cycles.
- **SRM:** chi-square goodness of fit against the planned allocation. p < 0.001 fails, p < 0.01 warns.
- **Proportions:** pooled-SE z-test for the p-value, unpooled SE for the CI. **Relative lift CI** uses the delta method on the log ratio, so it's asymmetric and never goes below −100%.
- **Means:** Welch's t-test (no equal-variance assumption). Skewed metrics are cross-checked with a percentile bootstrap (median, capped mean).
- **Multiple testing:** Holm-Bonferroni across every metric × arm in the family.
- **CUPED:** Y − θ(X − X̄) with θ from pooled OLS on pre-period covariates (one or many). Covariates must be measured before assignment.
- **Sequential testing:** Lan-DeMets O'Brien-Fleming alpha spending (α/2 per side, the gsDesign / rpact convention). Boundaries are computed exactly by numerical integration (Armitage-McPherson-Rowe recursion), not looked up.
- **Decision rule:** SRM → guardrails → primary metric vs a practical threshold set in advance. Possible outcomes: SHIP, DON'T SHIP, INCONCLUSIVE (underpowered), INVESTIGATE (broken data).

---

## Limitations and extensions

- Cookie Cats has no timestamps, so the day-by-day peeking chart uses a random arrival order. The A/A false positive rates don't depend on that.
- The $0.10 practical threshold for the Hillstrom email and the 6,000 installs/day for Cookie Cats are stated assumptions, not data.
- Possible extensions: always-valid inference (mSPRT), Bayesian analysis with expected loss, heterogeneous effects with an uplift model on Hillstrom, and ratio metrics (e.g. revenue per session) with the delta method at the user level.

## Data credits

- **Cookie Cats**: Tactile Entertainment game data, distributed on Kaggle (`yufengsui/mobile-games-ab-testing`).
- **Hillstrom**: Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge*, 2008.

## References

- Deng, Xu, Kohavi, Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* (CUPED).
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments.*
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments.*
- Lan & DeMets (1983). *Discrete sequential boundaries for clinical trials.*
- Jennison & Turnbull (2000). *Group Sequential Methods with Applications to Clinical Trials.*
