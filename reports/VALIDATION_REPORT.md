# Developer's test report: `vol-20261225-v2`

This is the **developer's own testing**. It is not the independent validation that a bank must obtain.

| Model | Gates of the protocol, all three periods |
|---|---|
| Champion (with neural correction) | PASS |
| Official formula (GJR-GARCH + VIX) | PASS |

## Correction to the first version

The first model (`vol-20261223-v1`) was reported as having about half the error of GARCH(1,1). That comparison was misleading. Its target was the 5-day realized volatility ending tomorrow, and four of those five returns are already known today. A formula with no AI, the four known days plus a GARCH forecast, scores 0.0407 on the same test against 0.0561 for that model. On tomorrow's risk itself, plain GARCH(1,1) did better than it (QLIKE 0.812 against 1.066, 2025 to September 2026; `old_claim_check.py`). The model is retired.

## Method

The rules were written before any result was seen (`research/model_selection/PROTOCOL.md`, a copy is in the bundle). Each forecast uses only data up to the previous close. The score is the FZ0 loss at 2.5%, which judges VaR and ES together; lower is better.

### Selection, 2014 to 2022

| Model | Score (FZ0) | 99% VaR broken | 97.5% VaR broken | Kupiec p (99 / 97.5) | Most in 250 days (99 / 97.5) | ES test p |
|---|---|---|---|---|---|---|
| GJR-GARCH + VIX + neural correction (champion, shadow) | 0.869 | 1.02% | 2.69% | 0.943 / 0.563 | 5 / 13 | 0.301 |
| Neural network alone | 0.899 | 0.93% | 2.43% | 0.723 / 0.823 | 6 / 12 | 0.226 |
| GJR-GARCH + VIX (official number) | 0.908 | 1.19% | 2.21% | 0.374 / 0.361 | 6 / 9 | 0.023 |
| HAR + VIX | 0.911 | 1.28% | 2.34% | 0.199 / 0.620 | 8 / 11 | 0.016 |
| Average of GJR and VIX | 0.927 | 1.15% | 2.38% | 0.491 / 0.719 | 5 / 12 | 0.186 |
| Average of five formulas | 0.927 | 1.19% | 2.34% | 0.374 / 0.620 | 6 / 12 | 0.103 |
| VIX alone | 0.943 | 1.41% | 2.87% | 0.063 / 0.272 | 10 / 13 | 0.169 |
| GJR-GARCH | 1.002 | 1.15% | 2.25% | 0.491 / 0.439 | 6 / 9 | 0.042 |
| GARCH(1,1) (backstop) | 1.010 | 1.24% | 2.56% | 0.277 / 0.856 | 6 / 11 | 0.077 |
| EWMA (RiskMetrics) | 1.086 | 1.41% | 2.74% | 0.063 / 0.478 | 7 / 13 | 0.120 |
| Historical simulation (500 days) | 1.348 | 1.68% | 3.71% | 0.003 / 0.001 | 11 / 25 | 0.072 |

### Confirmation, 2023 to 2024

| Model | Score (FZ0) | 99% VaR broken | 97.5% VaR broken | Kupiec p (99 / 97.5) | Most in 250 days (99 / 97.5) | ES test p |
|---|---|---|---|---|---|---|
| VIX alone | 0.707 | 0.60% | 1.39% | 0.327 / 0.084 | 3 / 6 | 0.730 |
| HAR + VIX | 0.716 | 0.60% | 2.59% | 0.327 / 0.898 | 3 / 9 | 0.993 |
| Average of GJR and VIX | 0.735 | 0.80% | 2.19% | 0.635 / 0.651 | 4 / 8 | 0.972 |
| Average of five formulas | 0.751 | 0.80% | 2.39% | 0.635 / 0.874 | 4 / 9 | 0.954 |
| GJR-GARCH + VIX (official number) | 0.772 | 1.00% | 2.39% | 0.993 / 0.874 | 4 / 8 | 0.543 |
| Neural network alone | 0.783 | 1.00% | 2.59% | 0.993 / 0.898 | 4 / 9 | 0.629 |
| GJR-GARCH + VIX + neural correction (champion, shadow) | 0.791 | 1.20% | 2.59% | 0.670 / 0.898 | 5 / 9 | 0.305 |
| GJR-GARCH | 0.825 | 1.20% | 2.59% | 0.670 / 0.898 | 4 / 9 | 0.772 |
| GARCH(1,1) (backstop) | 0.827 | 0.80% | 1.99% | 0.635 / 0.450 | 3 / 7 | 0.608 |
| EWMA (RiskMetrics) | 0.828 | 0.60% | 1.79% | 0.327 / 0.285 | 3 / 6 | 0.837 |
| Historical simulation (500 days) | 1.014 | 0.40% | 1.20% | 0.123 / 0.037 | 2 / 6 | 0.347 |

### Reused test, Jan 2025 to 8 Sep 2026

| Model | Score (FZ0) | 99% VaR broken | 97.5% VaR broken | Kupiec p (99 / 97.5) | Most in 250 days (99 / 97.5) | ES test p |
|---|---|---|---|---|---|---|
| GJR-GARCH + VIX + neural correction (champion, shadow) | 0.930 | 1.19% | 2.38% | 0.707 / 0.869 | 4 / 8 | 0.294 |
| GJR-GARCH + VIX (official number) | 0.958 | 0.95% | 2.38% | 0.917 / 0.869 | 3 / 9 | 0.425 |
| Neural network alone | 0.958 | 1.19% | 2.38% | 0.707 / 0.869 | 4 / 8 | 0.299 |
| HAR + VIX | 0.962 | 0.95% | 1.90% | 0.917 / 0.411 | 3 / 7 | 0.191 |
| Average of GJR and VIX | 0.965 | 0.95% | 1.66% | 0.917 / 0.242 | 3 / 6 | 0.149 |
| VIX alone | 0.975 | 0.95% | 1.66% | 0.917 / 0.242 | 3 / 6 | 0.167 |
| Average of five formulas | 0.982 | 0.95% | 1.66% | 0.917 / 0.242 | 3 / 6 | 0.091 |
| GJR-GARCH | 1.028 | 1.19% | 2.61% | 0.707 / 0.883 | 4 / 9 | 0.422 |
| GARCH(1,1) (backstop) | 1.100 | 1.19% | 2.14% | 0.707 / 0.626 | 4 / 7 | 0.104 |
| EWMA (RiskMetrics) | 1.111 | 1.19% | 1.90% | 0.707 / 0.411 | 4 / 7 | 0.171 |
| Historical simulation (500 days) | 1.272 | 1.43% | 3.33% | 0.410 / 0.301 | 6 / 13 | 0.170 |

### Long check, 1994 to 2013 (no VIX data)

| Model | Score (FZ0) | 99% VaR broken | 97.5% VaR broken | Kupiec p (99 / 97.5) | Most in 250 days (99 / 97.5) | ES test p |
|---|---|---|---|---|---|---|
| GJR-GARCH | 0.993 | 1.31% | 3.00% | 0.035 / 0.028 | 7 / 15 | 0.829 |
| GARCH(1,1) (backstop) | 1.011 | 1.27% | 2.86% | 0.064 / 0.110 | 10 / 16 | 0.748 |
| EWMA (RiskMetrics) | 1.017 | 1.27% | 2.74% | 0.064 / 0.282 | 11 / 15 | 0.826 |
| Historical simulation (500 days) | 1.204 | 1.69% | 3.22% | 0.000 / 0.002 | 21 / 30 | 0.023 |

## Is the difference real?

Gain in score, with the one-sided Diebold-Mariano p-value (small means unlikely to be luck):

| Comparison | Selection, 2014 to 2022 | Confirmation, 2023 to 2024 | Reused test, Jan 2025 to 8 Sep 2026 |
|---|---|---|---|
| Official formula over GARCH(1,1) | +0.102 (p below 0.001) | +0.055 (p 0.166) | +0.142 (p 0.001) |
| Champion over GARCH(1,1) | +0.141 (p below 0.001) | +0.036 (p 0.346) | +0.170 (p 0.014) |
| Champion over official formula | +0.039 (p 0.019) | -0.019 (p 0.683) | +0.028 (p 0.243) |

Reading:

1. Adding the VIX is the gain that holds up. The formula scored better than GARCH(1,1) in all three periods, clearly in two.
2. The neural correction won the selection period under the written rule, so it is the champion. The evidence for it is thin: 70% of its gain over the formula came from 5 days, it was slightly worse in 2023 to 2024, and the Model Confidence Set cannot separate the two (p 0.62 for the formula).
3. So the formula gives the official number, and the correction must prove itself on new days. This second step is the developer's judgement after seeing all three periods; the written rule alone would have preferred the champion.

## Weak points a validator should press on

- **Expected Shortfall.** In 2014 to 2022 the ES exceedance test gave p 0.023 for the official formula: on its worst days, losses went somewhat further than its ES. The later periods pass. ES was not a gate in the protocol.
- **Breaches cluster a little** for most models (Christoffersen test); p 0.33 for the official formula, which is fine, and lower for several others.
- **Multiple tries.** Eleven models were compared, so the winner's selection-period score is flattering. The network's settings were fixed once and not tuned.
- **2025 to September 2026 is not untouched.** The first version's report had already used it.
- **HAR with VIX** scored better than the official formula in 2023 to 2024 and about the same in the other periods. It is a fair alternative.
- **Refit frequency.** The contest refitted formulas every 21 days; the bundle is frozen. Yearly refitting gave the same scores (`refit_check.py`).

## Clean evidence still to come

Days after 2026-09-08 were not used for anything. `python -m volengine pilot` and the public page score them. 250 such days are required before the owner may ask for approval of the neural correction.

## Integrity checks

- Scrambling all data after 29 June 2018 changed no forecast before that date (no look-ahead).
- Three other sets of random seeds gave scores of 0.865 to 0.867 against 0.869.
- The NumPy serving code matches PyTorch, and the production fit uses the contest's own functions (`tests/test_hybrid.py`).
