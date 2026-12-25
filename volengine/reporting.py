"""Model card and validation report for the pilot bundle, written from the signed bundle itself."""
from __future__ import annotations

import json
import os

from .engine import ForecastEngine

REPORTED = ("selection", "confirmation", "reused_test")
NAMES = {"gru_hybrid": "GJR-GARCH + VIX + neural correction (champion, shadow)", "gjr_vix": "GJR-GARCH + VIX (official number)",
         "gru_pure": "Neural network alone", "har_vix": "HAR + VIX", "combo_gjr_vix_mean": "Average of GJR and VIX",
         "combo_all_mean": "Average of five formulas", "vix_only": "VIX alone", "gjr": "GJR-GARCH", "garch": "GARCH(1,1) (backstop)",
         "ewma": "EWMA (RiskMetrics)", "hs500": "Historical simulation (500 days)"}
TITLE = {"selection": "Selection, 2014 to 2022", "confirmation": "Confirmation, 2023 to 2024",
         "reused_test": "Reused test, Jan 2025 to 8 Sep 2026", "long_check": "Long check, 1994 to 2013 (no VIX data)"}


def _eval(engine: ForecastEngine) -> dict:
    if engine.kind != "hybrid_v2":
        raise ValueError("reports for the first bundle are archived in reports/archive")
    with open(os.path.join(engine.registry.bundle_dir(engine.model_id), "evaluation.json")) as fh:
        return json.load(fh)


def _table(rows: dict) -> str:
    out = ["| Model | Score (FZ0) | 99% VaR broken | 97.5% VaR broken | Kupiec p (99 / 97.5) | Most in 250 days (99 / 97.5) | ES test p |",
           "|---|---|---|---|---|---|---|"]
    for k, m in sorted(rows.items(), key=lambda kv: kv[1]["FZ0"]):
        out.append(f"| {NAMES[k]} | {m['FZ0']:.3f} | {m['b99%']:.2f}% | {m['b97.5%']:.2f}% | {m['kup99']:.3f} / {m['kup975']:.3f} | "
                   f"{m['max99_250']} / {m['max975_250']} | {m['ES_p']:.3f} |")
    return "\n".join(out)


def model_card(engine: ForecastEngine) -> str:
    man, p = engine.manifest, engine.hybrid.p
    g, b = p["gjr_vix"], p["garch11"]
    return f"""# Model card: S&P 500 one-day VaR and Expected Shortfall

| Field | Value |
|---|---|
| Model id | `{man['model_id']}` |
| Status | {engine.status()} |
| Owner | {man['owner']} |
| Independent validator | none yet |
| Bundle hash (SHA-256) | `{man['bundle_hash']}` |
| Trained on | {man['data']['first_date']} to {man['data']['last_date']} |
| Frozen on | {man['created_at'][:10]} |
| Next review | 12 months after freezing, or earlier if a stop rule fires |

## What it is for

One-day-ahead 95% and 99% VaR and 97.5% Expected Shortfall for a long S&P 500 position, for internal risk monitoring and limits. It is not for other indices, single stocks, longer horizons or regulatory capital.

## The three layers

| Layer | Model | Needs | Role |
|---|---|---|---|
| Champion | formula below x GRU correction (5 seeds, 16 units, last 22 days) | prices, VIX | shadow: shown and tested, not used |
| Official | `s2 = {g['omega']:.1e} + {g['alpha']:.1e} e2 + {g['gamma']:.3f} e2 (after a fall) + {g['beta']:.3f} s2 + {g['delta']:.3f} VIX2/252` | prices, VIX | the number in use |
| Backstop | `s2 = {b['omega']:.4f} + {b['alpha']:.3f} e2 + {b['beta']:.3f} s2` | prices | used if the VIX is missing, stale or out of range |

VaR and ES are the model's volatility times the quantile and tail mean of its own past standardized residuals (filtered historical simulation). The correction stayed between x{p['correction_range'][0]:.2f} and x{p['correction_range'][1]:.2f} in training; outside x{0.8 * p['correction_range'][0]:.2f} to x{1.25 * p['correction_range'][1]:.2f} it is ignored.

The regime shown on the page (calm, neutral, stress) is a display from the first version. No risk number uses it.

## Why it can be explained

The official number is one line of arithmetic. In the fitted formula, a fall adds {g['gamma']:.2f} times its square to tomorrow's variance and a rise adds almost nothing directly; yesterday's variance carries over at {g['beta']:.0%}; the rest comes from the VIX. The neural part is reported as one multiplier per day, so its effect is always visible.

## Limits

- One index, one day, long position. An Indian book needs NIFTY and India VIX, a refit and a new validation.
- Closing prices only: no intraday information.
- The data files are free public data. A bank needs a licensed feed.
- After a sudden shock from a calm market (February 2018, for example), the first loss will exceed VaR. No model of this type avoids that.
- Expected Shortfall is the weakest output; see the validation report.
"""


def validation_report(engine: ForecastEngine) -> str:
    man, ev = engine.manifest, _eval(engine)
    cmp = ev["comparisons"]
    pv = lambda x: "below 0.001" if x < 0.001 else f"{x:.3f}"
    line = lambda k: " | ".join(f"{cmp[p][k]['gain']:+.3f} (p {pv(cmp[p][k]['one_sided_p'])})" for p in REPORTED)
    tables = "\n\n".join(f"### {TITLE[p]}\n\n{_table(ev['periods'][p])}" for p in (*REPORTED, "long_check"))
    sel = ev["periods"]["selection"]
    v = lambda d: "PASS" if d["passed"] else "FAIL: " + "; ".join(d["reasons"])
    return f"""# Developer's test report: `{man['model_id']}`

This is the **developer's own testing**. It is not the independent validation that a bank must obtain.

| Model | Gates of the protocol, all three periods |
|---|---|
| Champion (with neural correction) | {v(man['validation'])} |
| Official formula (GJR-GARCH + VIX) | {v(man['official_model_validation'])} |

## Correction to the first version

The first model (`vol-20261223-v1`) was reported as having about half the error of GARCH(1,1). That comparison was misleading. Its target was the 5-day realized volatility ending tomorrow, and four of those five returns are already known today. A formula with no AI, the four known days plus a GARCH forecast, scores 0.0407 on the same test against 0.0561 for that model. On tomorrow's risk itself, plain GARCH(1,1) did better than it (QLIKE 0.812 against 1.066, 2025 to September 2026; `old_claim_check.py`). The model is retired.

## Method

The rules were written before any result was seen (`research/model_selection/PROTOCOL.md`, a copy is in the bundle). Each forecast uses only data up to the previous close. The score is the FZ0 loss at 2.5%, which judges VaR and ES together; lower is better.

{tables}

## Is the difference real?

Gain in score, with the one-sided Diebold-Mariano p-value (small means unlikely to be luck):

| Comparison | {' | '.join(TITLE[p] for p in REPORTED)} |
|---|---|---|---|
| Official formula over GARCH(1,1) | {line('gjr_vix_better_than_garch')} |
| Champion over GARCH(1,1) | {line('gru_hybrid_better_than_garch')} |
| Champion over official formula | {line('gru_hybrid_better_than_gjr_vix')} |

Reading:

1. Adding the VIX is the gain that holds up. The formula scored better than GARCH(1,1) in all three periods, clearly in two.
2. The neural correction won the selection period under the written rule, so it is the champion. The evidence for it is thin: {ev['gain_from_best_5_days']:.0%} of its gain over the formula came from 5 days, it was slightly worse in 2023 to 2024, and the Model Confidence Set cannot separate the two (p {ev['model_confidence_set_p']['gjr_vix']:.2f} for the formula).
3. So the formula gives the official number, and the correction must prove itself on new days. This second step is the developer's judgement after seeing all three periods; the written rule alone would have preferred the champion.

## Weak points a validator should press on

- **Expected Shortfall.** In 2014 to 2022 the ES exceedance test gave p {sel['gjr_vix']['ES_p']:.3f} for the official formula: on its worst days, losses went somewhat further than its ES. The later periods pass. ES was not a gate in the protocol.
- **Breaches cluster a little** for most models (Christoffersen test); p {sel['gjr_vix']['ind99']:.2f} for the official formula, which is fine, and lower for several others.
- **Multiple tries.** Eleven models were compared, so the winner's selection-period score is flattering. The network's settings were fixed once and not tuned.
- **2025 to September 2026 is not untouched.** The first version's report had already used it.
- **HAR with VIX** scored better than the official formula in 2023 to 2024 and about the same in the other periods. It is a fair alternative.
- **Refit frequency.** The contest refitted formulas every 21 days; the bundle is frozen. Yearly refitting gave the same scores (`refit_check.py`).

## Clean evidence still to come

Days after {man['data']['last_date']} were not used for anything. `python -m volengine pilot` and the public page score them. {engine.cfg['pilot']['min_fresh_days']} such days are required before the owner may ask for approval of the neural correction.

## Integrity checks

- Scrambling all data after 29 June 2018 changed no forecast before that date (no look-ahead).
- Three other sets of random seeds gave scores of 0.865 to 0.867 against 0.869.
- The NumPy serving code matches PyTorch, and the production fit uses the contest's own functions (`tests/test_hybrid.py`).
"""
