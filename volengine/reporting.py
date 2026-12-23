"""Model card and validation report, generated from the signed bundle and a replay."""
from __future__ import annotations

import json
import os

import pandas as pd

from .config import Config
from .engine import ForecastEngine

MODEL_LABELS = {"champion": "Regime-aware multi-task GARCH-GRU (5-seed ensemble)",
                "har_benchmark": "HAR GARCH-GRU (5-seed ensemble)", "garch11": "GARCH(1,1) (challenger)",
                "gjr_garch": "GJR-GARCH(1,1)", "ewma": "RiskMetrics EWMA (lambda 0.94)"}
RESEARCH = {"champion": 0.0628, "har_benchmark": 0.0488, "garch11": 0.1013, "gjr_garch": 0.0989, "ewma": 0.2345}


def _eval(engine: ForecastEngine) -> dict:
    with open(os.path.join(engine.registry.bundle_dir(engine.model_id), "evaluation.json")) as fh:
        return json.load(fh)


def _fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{nd}f}"


def model_card(cfg: Config, engine: ForecastEngine) -> str:
    man, ev = engine.manifest, _eval(engine)
    acc, bt = ev["accuracy"], ev["backtest_test"]
    p = engine.params
    rows = "\n".join(
        f"| {MODEL_LABELS[k]} | {_fmt(acc[k]['validation']['mse'])} | {_fmt(acc[k]['test']['mse'])} | "
        f"{_fmt(acc[k]['test']['r2'], 3)} | {_fmt(acc[k]['test']['qlike'])} |" for k in MODEL_LABELS)
    seeds = [k for k in acc if k.startswith("champion_seed")]
    seed_mse = [acc[k]["test"]["mse"] for k in seeds]
    c = bt["champion"]
    return f"""# Model card: Regime-Aware Volatility & VaR Engine

| Field | Value |
|---|---|
| Model id | `{man['model_id']}` |
| Status | {engine.status()} |
| Owner | {man['owner']} |
| Bundle hash (SHA-256) | `{man['bundle_hash']}` |
| Code version | `{man['code_version'][:16]}` |
| Config fingerprint | `{man['config_fingerprint'][:16]}` |
| Engine version | {man['engine_version']} |
| Created | {man['created_at']} |
| Data | S&P 500 closes {man['data']['first_date']} to {man['data']['last_date']} ({man['data']['n_prices']} days) and FRED VIXCLS, BAA10Y, T10Y3M, DFF, CPIAUCSL |

## Purpose and use

Forecasts next-day S&P 500 volatility and turns it into one-day 95% and 99% Value-at-Risk and 97.5% Expected Shortfall, for a long index position. Outputs are return thresholds in percent; multiply by position value for money amounts.

Intended use: daily risk limits, position sizing and risk reporting for S&P 500 exposure. Not intended for: single stocks, other indices or currencies without retraining and revalidation; horizons longer than one day (no square-root-of-time scaling is validated); regulatory capital without independent validation.

## How it works

1. Inputs, point in time: daily returns, a GARCH(1,1) conditional volatility and standardized residual (scaled on training data), and the causal probabilities of a 3-state hidden Markov model on realized volatility, VIX, BAA credit spread, term spread and real Fed funds rate. Macro values enter only once published (CPI 45 days after its reference month starts; daily FRED rates and spreads one trading day late; VIX the same day).
2. Champion: two stacked HAR-GARCH-GRU layers (16 units, dropout 0.1) with a volatility head and a regime head (loss = MSE + 0.001 x soft cross-entropy), averaged over {len(man['seeds'])} seeds.
3. Risk: VaR = mu + q x sigma, ES = mu + e x sigma, with q taken from the champion's own standardized training residuals (q95 {engine.tails['champion']['var_q']['0.05']:.3f}, q99 {engine.tails['champion']['var_q']['0.01']:.3f}). The ES multiplier is the more conservative of the full training sample ({engine.tails['champion']['es_mult_full']:.3f}) and the most volatile 250 training days, {ev['stress_window'][0]} to {ev['stress_window'][1]} ({engine.tails['champion'].get('es_mult_stressed', float('nan')):.3f}), following the FRTB principle of calibrating ES to a stress period: {engine.tails['champion']['es_mult']:.3f}.
4. Challenger and fallback: GARCH(1,1) (omega {p.garch['omega']:.4f}, alpha {p.garch['alpha']:.4f}, beta {p.garch['beta']:.4f}), served whenever the champion is not approved or fails a check.

## Performance (target: 5-day realized volatility of the next day, percent)

Train {cfg['splits']['train'][0]} to {cfg['splits']['train'][1]}; validation {cfg['splits']['validation'][0]} to {cfg['splits']['validation'][1]} (early stopping only); test from {cfg['splits']['test'][0]}, used once.

| Model | Validation MSE | Test MSE | Test R2 | Test QLIKE |
|---|---|---|---|---|
{rows}

Seed spread of the champion's test MSE: {min(seed_mse):.4f} to {max(seed_mse):.4f}. Diebold-Mariano, champion vs GARCH(1,1) on test: statistic {ev['diebold_mariano_test']['champion_vs_garch11']['statistic']:.2f}, p {ev['diebold_mariano_test']['champion_vs_garch11']['p_value']:.1e}.

## Test-period backtest of the champion

| Measure | Breaches | Expected | Kupiec p | Christoffersen p | Basel zone |
|---|---|---|---|---|---|
| 95% VaR | {c['var_95']['breaches']} of {c['var_95']['n_obs']} | {c['var_95']['expected']:.1f} | {c['var_95']['kupiec_p']:.3f} | {c['var_95']['christoffersen_p']:.3f} | {c['var_95']['basel_zone']} |
| 99% VaR | {c['var_99']['breaches']} of {c['var_99']['n_obs']} | {c['var_99']['expected']:.1f} | {c['var_99']['kupiec_p']:.3f} | {c['var_99']['christoffersen_p']:.3f} | {c['var_99']['basel_zone']} |

97.5% ES exceedance test (McNeil-Frey), stressed calibration: {c['es_975']['n_exceedances']} exceedances, p {c['es_975']['p_value']:.3f}. With the full-sample calibration alone: p {c['es_975_full_sample_only']['p_value']:.3f}.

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
"""


def validation_report(cfg: Config, engine: ForecastEngine, replay_result: dict | None) -> str:
    man, ev = engine.manifest, _eval(engine)
    acc = ev["accuracy"]
    comp = "\n".join(f"| {MODEL_LABELS[k]} | {RESEARCH[k]:.4f} | {acc[k]['test']['mse']:.4f} |" for k in MODEL_LABELS)
    out = f"""# Validation report: `{man['model_id']}`

Verdict on the untouched test period: **{'PASS' if man['validation']['passed'] else 'FAIL'}**{(' (' + '; '.join(man['validation']['reasons']) + ')') if man['validation']['reasons'] else ''}.
Pass rules: 95% and 99% VaR coverage tests pass and neither is in the Basel red zone, the 97.5% ES test passes, and the champion's test MSE beats GARCH(1,1).

## Issues found in the research code and fixed here

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Macro data aligned by observation date | May CPI used from 1 May, about six weeks before release; daily FRED rates and spreads used the evening before publication | Availability dates per series (`volengine/pit.py`), tested for truncation invariance |
| 2 | GARCH variance path started from the full-sample variance, including test data | Small look-ahead in early values; forecasts for past days changed as new data arrived | Starts from the training variance, stored in the bundle |
| 3 | RiskMetrics EWMA seeded with the full-sample variance | Same as 2 | Seeded with the training variance |
| 4 | HMM fitted from a single start | From some starts EM returns two states that alternate every day | Best of 10 starts, persistent states required, all starts logged |
| 5 | One training seed | Seed-to-seed test MSE ranges from {min(acc[k]['test']['mse'] for k in acc if k.startswith('champion_seed')):.4f} to {max(acc[k]['test']['mse'] for k in acc if k.startswith('champion_seed')):.4f}, so a single run's number is partly luck | 5-seed ensemble; spread reported and used as a serving check |
| 6 | Smoothed HMM output risk | Already fixed in research: causal forward filter | Kept; filter reimplemented from stored parameters so serving needs no hmmlearn |
| 7 | Weekend values of daily FRED series sharing one availability date were picked in arbitrary order | Monday's real Fed funds rate could differ between a live run and a backfill; caught by the truncation-invariance test | Newest observation always wins (`sort by availability, then observation date`) |

## Expected Shortfall: what happened and what was changed

The first production bundle calibrated ES on the full training sample only. On the test period its McNeil-Frey exceedance test failed (p {ev['backtest_test']['champion']['es_975_full_sample_only']['p_value']:.3f}): on the worst days of 2025, losses went further past VaR than any 2014-2024 average suggested. GARCH(1,1) failed the same test (p {ev['backtest_test']['garch11']['es_975_full_sample_only']['p_value']:.3f}), so the gap is in the tail calibration, not the volatility forecast. A heavier generalized-Pareto (EVT) tail did not close it: the fitted tail index on training residuals was close to zero.

Remediation adopted: calibrate ES to a period of stress, as Basel FRTB requires, by taking the more conservative of the full-sample and the most volatile 250 training days ({ev['stress_window'][0]} to {ev['stress_window'][1]}). The stress window is chosen from training data only. Result on test: p {ev['backtest_test']['champion']['es_975']['p_value']:.3f}.

Disclosure: this change was made after the test period had been looked at once, so the test period is no longer untouched for the ES rule, and the ES test has low power ({ev['backtest_test']['champion']['es_975']['n_exceedances']} exceedances). The validator should weigh this; a fresh out-of-time period (data after {man['data']['last_date']}) is the clean check.

## Research vs production numbers (test MSE)

| Model | Research run | Production bundle |
|---|---|---|
{comp}

The champion's research number came from one seed; the production ensemble is better than that single run and within the seed spread above.
"""
    if replay_result:
        s = replay_result["summary"]
        ev_lines = "\n".join(f"- {e['date']}: {e['event']}: {'; '.join(e['reasons'])}" for e in replay_result["events"]) or "- none"
        fm = replay_result["champion_monitor"]
        rules = "\n".join(f"| {r['rule']} | {r['level']} | {r['detail']} |" for r in fm["rules"])
        out += f"""
## Replay of daily operation, {s['start']} to {s['end']}

The frozen model was run day by day as if live, starting ACTIVE, with every check and the monitor applied.

- Forecasts: {s['days']}; champion served on {s['days_champion_served']} days, GARCH(1,1) on the rest.
- Served-forecast breaches: {s['breaches_95']} at 95%, {s['breaches_99']} at 99%.
- Days with a data-quality failure: {s['quality_fail_days']}; days with an out-of-domain failure: {s['ood_fail_days']}.

Status events:
{ev_lines}

Champion monitor over the last 250 days of the replay:

| Rule | Level | Detail |
|---|---|---|
{rules}
"""
    out += """
## Open items before live use

- Independent validator review and sign-off (the owner cannot approve the model).
- Licensed price and macro feeds with publication timestamps instead of local CSV files.
- Store each day's log head hash outside the server (ticket system or write-once storage).
- Decide a re-approval policy after a REVIEW caused by a market shock.
"""
    return out
