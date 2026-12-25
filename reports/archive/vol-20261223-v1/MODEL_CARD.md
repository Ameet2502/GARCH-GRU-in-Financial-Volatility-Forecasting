> **Superseded on 25 December 2026. Do not quote its accuracy figures.** This model was scored on the 5-day realized volatility ending tomorrow, and four of those five returns are already known today. A formula with no AI (`the four known days plus a GARCH forecast`) scores 0.0407 on the same test, better than this model's 0.0561. On next-day risk, plain GARCH(1,1) was better than this model. See `research/model_selection/`.

# Model card: Regime-Aware Volatility & VaR Engine

| Field | Value |
|---|---|
| Model id | `vol-20261223-v1` |
| Status | SHADOW |
| Owner | Ameet Badhei |
| Bundle hash (SHA-256) | `5f6e0bfe6082771f31829f692c52ee0edda4fb40c64ec29d4d131bcc1c372acd` |
| Code version | `5004922e2e6a42b2` |
| Config fingerprint | `1512db136e9dbb2b` |
| Engine version | 1.0.0 |
| Created | 2026-12-23T15:35:01+00:00 |
| Data | S&P 500 closes 2013-01-02 to 2026-09-08 (3441 days) and FRED VIXCLS, BAA10Y, T10Y3M, DFF, CPIAUCSL |

## Purpose and use

Forecasts next-day S&P 500 volatility and turns it into one-day 95% and 99% Value-at-Risk and 97.5% Expected Shortfall, for a long index position. Outputs are return thresholds in percent; multiply by position value for money amounts.

Intended use: daily risk limits, position sizing and risk reporting for S&P 500 exposure. Not intended for: single stocks, other indices or currencies without retraining and revalidation; horizons longer than one day (no square-root-of-time scaling is validated); regulatory capital without independent validation.

## How it works

1. Inputs, point in time: daily returns, a GARCH(1,1) conditional volatility and standardized residual (scaled on training data), and the causal probabilities of a 3-state hidden Markov model on realized volatility, VIX, BAA credit spread, term spread and real Fed funds rate. Macro values enter only once published (CPI 45 days after its reference month starts; daily FRED rates and spreads one trading day late; VIX the same day).
2. Champion: two stacked HAR-GARCH-GRU layers (16 units, dropout 0.1) with a volatility head and a regime head (loss = MSE + 0.001 x soft cross-entropy), averaged over 5 seeds.
3. Risk: VaR = mu + q x sigma, ES = mu + e x sigma, with q taken from the champion's own standardized training residuals (q95 -2.370, q99 -3.844). The ES multiplier is the more conservative of the full training sample (-4.151) and the most volatile 250 training days, 2020-02-20 to 2021-02-16 (-4.722), following the FRTB principle of calibrating ES to a stress period: -4.722.
4. Challenger and fallback: GARCH(1,1) (omega 0.0369, alpha 0.1831, beta 0.7859), served whenever the champion is not approved or fails a check.

## Performance (target: 5-day realized volatility of the next day, percent)

Train 2014-01-01 to 2024-06-30; validation 2024-07-01 to 2024-12-31 (early stopping only); test from 2025-01-01, used once.

| Model | Validation MSE | Test MSE | Test R2 | Test QLIKE |
|---|---|---|---|---|
| Regime-aware multi-task GARCH-GRU (5-seed ensemble) | 0.0183 | 0.0561 | 0.836 | 0.1112 |
| HAR GARCH-GRU (5-seed ensemble) | 0.0191 | 0.0501 | 0.853 | 0.1038 |
| GARCH(1,1) (challenger) | 0.0526 | 0.1017 | 0.702 | 0.2368 |
| GJR-GARCH(1,1) | 0.0568 | 0.0990 | 0.710 | 0.2137 |
| RiskMetrics EWMA (lambda 0.94) | 0.0935 | 0.2345 | 0.313 | 0.3642 |

Seed spread of the champion's test MSE: 0.0532 to 0.0678. Diebold-Mariano, champion vs GARCH(1,1) on test: statistic -4.00, p 7.5e-05.

## Test-period backtest of the champion

| Measure | Breaches | Expected | Kupiec p | Christoffersen p | Basel zone |
|---|---|---|---|---|---|
| 95% VaR | 16 of 421 | 21.1 | 0.239 | 0.632 | GREEN |
| 99% VaR | 7 of 421 | 4.2 | 0.212 | 0.096 | GREEN |

97.5% ES exceedance test (McNeil-Frey), stressed calibration: 7 exceedances, p 0.065. With the full-sample calibration alone: p 0.024.

## Regimes

States are named by average realized volatility. Because the HMM also sees rates and spreads, they are joint macro-volatility states, not pure volatility states: Calm covers most of 2013 to 2018, Neutral the tighter-policy years (2019, 2023 onward), Stress 2020 to 2022 and short episodes such as April 2025.

## Limitations

- One index, one-day horizon, long position only.
- After a shock the champion's VaR can overshoot (99% VaR reached about -17% in April 2025), which is conservative but costly; the 5-day realized-volatility target chases recent moves.
- The HMM fit depends on its starting point; the production fit takes the best of 10 starts and requires persistent states, and its regimes are a different solution from the research run.
- The ES test has little power with about 10 exceedances in the test period.
- Monthly macro data and daily FRED data are taken from local files; a live deployment needs a licensed feed with publication timestamps.

## Monitoring and governance

Daily: data-quality and out-of-domain checks before each forecast; after each outcome, 95% and 99% coverage tests and the Basel traffic light over 250 days, an ES test, accuracy against GARCH(1,1) over 60 days, input-range checks and drift statistics. A REVIEW result moves the model to REVIEW and the service falls back to GARCH(1,1) until a validator other than the owner signs it back in. Every forecast, outcome and status change is written to hash-chained logs.
