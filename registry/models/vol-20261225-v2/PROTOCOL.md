# Model selection protocol (written before any result was seen)

**Question.** Which model should give the one-day-ahead VaR and Expected Shortfall for an S&P 500 position in a bank pilot?

**Why a new contest.** The first champion (regime-aware GARCH-GRU) was chosen on its error against `rv5`, the standard deviation of a 5-day window. For tomorrow's `rv5`, four of the five returns are already known today, so that score mostly rewards copying recent volatility. It does not measure the quality of tomorrow's risk number. This contest scores exactly what the bank uses.

**Forecast.** At the close of day t: VaR 95%, VaR 99%, VaR 97.5% and ES 97.5% for the return of day t+1.

**Data.** S&P 500 closes from 1990; VIX closes from 2010 (point in time, same-day close). No intraday data: the pilot feed has closes only.

**Design.** Walk-forward. Parameters are refitted every 21 trading days on a rolling window of at most 2,500 days that ends on the forecast day. Nothing after day t is used.

**Periods**

| Period | Dates | Use |
|---|---|---|
| Selection | 2014-01-01 to 2022-12-31 | choose the model |
| Confirmation | 2023-01-01 to 2024-12-31 | one look; can veto, cannot choose |
| Reused test | 2025-01-01 to 2026-09-08 | reported; already seen by the first champion's report, so not called untouched |
| Fresh | from 2026-09-09 | scored on the live server only after the model is frozen |
| Long check | 1994-01-01 to 2013-12-31 | models without VIX; includes 2000-02 and 2008 |

**Scores** (lower is better)

1. Primary: FZ0 loss at 2.5%, the joint score for VaR 97.5% and ES 97.5% (Fissler and Ziegel 2016; Patton, Ziegel and Chen 2019).
2. Secondary: quantile (pinball) loss at 1%.
3. Secondary: QLIKE of the variance forecast against the squared next-day return.

**Gates in the selection period.** Kupiec p >= 0.05 at 99% and at 97.5%; never more than 12 exceptions at 99% or 30 at 97.5% in any 250 days (the Basel desk-level limits, MAR32).

**Decision rule.** Among models that pass the gates, take the best primary score, then choose the SIMPLEST model whose primary loss is not significantly worse (Diebold-Mariano, one-sided, 10%). Complexity order: historical simulation < EWMA < VIX only < GARCH < GJR < GJR with VIX < HAR with VIX < combinations < neural network.

**Veto.** The choice is dropped if it fails the Kupiec test at 99% in the confirmation period or scores worse there than plain GARCH(1,1).
