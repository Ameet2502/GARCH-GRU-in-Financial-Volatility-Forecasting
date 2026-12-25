# Model card: S&P 500 one-day VaR and Expected Shortfall

| Field | Value |
|---|---|
| Model id | `vol-20261225-v2` |
| Status | SHADOW |
| Owner | Ameet Badhei |
| Independent validator | none yet |
| Bundle hash (SHA-256) | `a75d86ccb809f41b6f1a2619334c3aeb316c00f98200a29876bd411f27ae9eb3` |
| Trained on | 2013-01-15 to 2026-09-08 |
| Frozen on | 2026-12-25 |
| Next review | 12 months after freezing, or earlier if a stop rule fires |

## What it is for

One-day-ahead 95% and 99% VaR and 97.5% Expected Shortfall for a long S&P 500 position, for internal risk monitoring and limits. It is not for other indices, single stocks, longer horizons or regulatory capital.

## The three layers

| Layer | Model | Needs | Role |
|---|---|---|---|
| Champion | formula below x GRU correction (5 seeds, 16 units, last 22 days) | prices, VIX | shadow: shown and tested, not used |
| Official | `s2 = 8.3e-07 + 8.3e-07 e2 + 0.308 e2 (after a fall) + 0.695 s2 + 0.104 VIX2/252` | prices, VIX | the number in use |
| Backstop | `s2 = 0.0262 + 0.169 e2 + 0.817 s2` | prices | used if the VIX is missing, stale or out of range |

VaR and ES are the model's volatility times the quantile and tail mean of its own past standardized residuals (filtered historical simulation). The correction stayed between x0.62 and x1.38 in training; outside x0.50 to x1.73 it is ignored.

The regime shown on the page (calm, neutral, stress) is a display from the first version. No risk number uses it.

## Why it can be explained

The official number is one line of arithmetic. In the fitted formula, a fall adds 0.31 times its square to tomorrow's variance and a rise adds almost nothing directly; yesterday's variance carries over at 70%; the rest comes from the VIX. The neural part is reported as one multiplier per day, so its effect is always visible.

## Limits

- One index, one day, long position. An Indian book needs NIFTY and India VIX, a refit and a new validation.
- Closing prices only: no intraday information.
- The data files are free public data. A bank needs a licensed feed.
- After a sudden shock from a calm market (February 2018, for example), the first loss will exceed VaR. No model of this type avoids that.
- Expected Shortfall is the weakest output; see the validation report.
