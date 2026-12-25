> **Superseded on 25 December 2026. Do not quote its accuracy figures.** This model was scored on the 5-day realized volatility ending tomorrow, and four of those five returns are already known today. A formula with no AI (`the four known days plus a GARCH forecast`) scores 0.0407 on the same test, better than this model's 0.0561. On next-day risk, plain GARCH(1,1) was better than this model. See `research/model_selection/`.

# Validation report: `vol-20261223-v1`

Verdict on the untouched test period: **PASS**.
Pass rules: 95% and 99% VaR coverage tests pass and neither is in the Basel red zone, the 97.5% ES test passes, and the champion's test MSE beats GARCH(1,1).

## Issues found in the research code and fixed here

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Macro data aligned by observation date | May CPI used from 1 May, about six weeks before release; daily FRED rates and spreads used the evening before publication | Availability dates per series (`volengine/pit.py`), tested for truncation invariance |
| 2 | GARCH variance path started from the full-sample variance, including test data | Small look-ahead in early values; forecasts for past days changed as new data arrived | Starts from the training variance, stored in the bundle |
| 3 | RiskMetrics EWMA seeded with the full-sample variance | Same as 2 | Seeded with the training variance |
| 4 | HMM fitted from a single start | From some starts EM returns two states that alternate every day | Best of 10 starts, persistent states required, all starts logged |
| 5 | One training seed | Seed-to-seed test MSE ranges from 0.0532 to 0.0678, so a single run's number is partly luck | 5-seed ensemble; spread reported and used as a serving check |
| 6 | Smoothed HMM output risk | Already fixed in research: causal forward filter | Kept; filter reimplemented from stored parameters so serving needs no hmmlearn |
| 7 | Weekend values of daily FRED series sharing one availability date were picked in arbitrary order | Monday's real Fed funds rate could differ between a live run and a backfill; caught by the truncation-invariance test | Newest observation always wins (`sort by availability, then observation date`) |

## Expected Shortfall: what happened and what was changed

The first production bundle calibrated ES on the full training sample only. On the test period its McNeil-Frey exceedance test failed (p 0.024): on the worst days of 2025, losses went further past VaR than any 2014-2024 average suggested. GARCH(1,1) failed the same test (p 0.028), so the gap is in the tail calibration, not the volatility forecast. A heavier generalized-Pareto (EVT) tail did not close it: the fitted tail index on training residuals was close to zero.

Remediation adopted: calibrate ES to a period of stress, as Basel FRTB requires, by taking the more conservative of the full-sample and the most volatile 250 training days (2020-02-20 to 2021-02-16). The stress window is chosen from training data only. Result on test: p 0.065.

Disclosure: this change was made after the test period had been looked at once, so the test period is no longer untouched for the ES rule, and the ES test has low power (7 exceedances). The validator should weigh this; a fresh out-of-time period (data after 2026-09-08) is the clean check.

## Research vs production numbers (test MSE)

| Model | Research run | Production bundle |
|---|---|---|
| Regime-aware multi-task GARCH-GRU (5-seed ensemble) | 0.0628 | 0.0561 |
| HAR GARCH-GRU (5-seed ensemble) | 0.0488 | 0.0501 |
| GARCH(1,1) (challenger) | 0.1013 | 0.1017 |
| GJR-GARCH(1,1) | 0.0989 | 0.0990 |
| RiskMetrics EWMA (lambda 0.94) | 0.2345 | 0.2345 |

The champion's research number came from one seed; the production ensemble is better than that single run and within the seed spread above.

## Replay of daily operation, 2025-01-02 to 2026-09-04

The frozen model was run day by day as if live, starting ACTIVE, with every check and the monitor applied.

- Forecasts: 420; champion served on 261 days, GARCH(1,1) on the rest.
- Served-forecast breaches: 21 at 95%, 7 at 99%.
- Days with a data-quality failure: 0; days with an out-of-domain failure: 0.

Status events:
- 2026-01-16: moved to REVIEW: coverage_99: 6 breaches in 250 days (expected 2.5); Kupiec p 0.059, Christoffersen p 0.095, conditional coverage p 0.042

Champion monitor over the last 250 days of the replay:

| Rule | Level | Detail |
|---|---|---|
| coverage_95 | PASS | 8 breaches in 250 days (expected 12.5); Kupiec p 0.163, Christoffersen p 0.466, conditional coverage p 0.290 |
| coverage_99 | PASS | 3 breaches in 250 days (expected 2.5); Kupiec p 0.758, Christoffersen p 0.787, conditional coverage p 0.919 |
| basel_99 | PASS | GREEN zone: 3 breaches of 99% VaR in 250 days |
| es_975 | WARN | 3 exceedances, mean standardized shortfall -1.65, p 0.0 |
| accuracy_vs_challenger | PASS | champion MSE 0.0097 vs GARCH(1,1) 0.0479 over last 60 days (ratio 0.20) |
| ood_rate | PASS | 0% of the last 60 forecasts failed out-of-domain checks |
| macro_range_vix | PASS | 0% of last 60 days outside training range [9.14, 82.69] |
| macro_range_credit_spread | PASS | 0% of last 60 days outside training range [1.40, 4.31] |
| macro_range_term_spread | PASS | 0% of last 60 days outside training range [-1.89, 2.97] |
| macro_range_real_fed_funds | PASS | 0% of last 60 days outside training range [-8.24, 2.26] |
| psi_log_return | PASS | PSI 0.068 over last 250 days vs training (information only) |
| psi_cond_vol | WARN | PSI 0.466 over last 250 days vs training (information only) |
| psi_std_resid | PASS | PSI 0.063 over last 250 days vs training (information only) |
| psi_rv5 | PASS | PSI 0.248 over last 250 days vs training (information only) |
| psi_vix | WARN | PSI 2.234 over last 250 days vs training (information only) |
| psi_credit_spread | WARN | PSI 7.329 over last 250 days vs training (information only) |
| psi_term_spread | WARN | PSI 5.501 over last 250 days vs training (information only) |
| psi_real_fed_funds | WARN | PSI 4.128 over last 250 days vs training (information only) |
| regime_mix | PASS | 17% of last 250 days in the Stress regime |

## Open items before live use

- Independent validator review and sign-off (the owner cannot approve the model).
- Licensed price and macro feeds with publication timestamps instead of local CSV files.
- Store each day's log head hash outside the server (ticket system or write-once storage).
- Decide a re-approval policy after a REVIEW caused by a market shock.
