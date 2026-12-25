"""Ongoing monitoring: the checks a second-line risk team runs on a live VaR model.

Each rule yields PASS, WARN or REVIEW. Any REVIEW moves a serving model to
REVIEW status (the service then falls back to the challenger until a
validator signs it back in).

Rules (thresholds in configs/production.yaml -> monitoring)
  coverage_95 / coverage_99  Kupiec, Christoffersen and conditional-coverage p-values
                             over the last 250 days; any p < 0.05 -> REVIEW (99%: WARN
                             until a full 250-day window exists)
  basel_99                   Basel traffic light on 99% VaR, last 250 days:
                             YELLOW -> WARN, RED -> REVIEW
  es_975                     McNeil-Frey exceedance test; p < 0.05 -> WARN (low power)
  desk_limits                more than 12 breaches at 99% or 30 at 97.5% in 250 days
                             (Basel MAR32 desk-level limits) -> REVIEW
  score_vs_challenger        joint VaR/ES score (FZ0) of champion against challenger over
                             the last 250 days; champion significantly worse (5%) -> REVIEW,
                             worse but not significantly -> WARN
  ood_rate                   share of the last 60 forecasts that failed the
                             out-of-domain checks; above 10% -> REVIEW
  macro_range_<feature>      share of the last 60 days outside the training
                             min-max; above 20% WARN, above 50% REVIEW
  psi_<feature>              PSI over the last 250 days vs training; above 0.25 WARN.
                             PSI is information only: one year of a persistent
                             series (a calm year, a rate cycle) sits in a few
                             training deciles, so PSI is large without the model
                             being wrong. Backtests decide REVIEW.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .features import MONITORED, FeatureParams
from .risk import compare_fz0, coverage_tests, es_exceedance_test, psi


def evaluate_monitor(cfg: Config, params: FeatureParams, hist: pd.DataFrame,
                     f_recent: pd.DataFrame | None = None, prefix: str = "served") -> dict:
    """hist: one row per forecast with realized outcome; columns
    {prefix}_var_95, {prefix}_var_99, {prefix}_var_975, {prefix}_es_975, {prefix}_sigma,
    ret_next, and the same risk columns for champion and challenger."""
    mc = cfg["monitoring"]
    rules = []

    def add(rule, level, detail, value=None):
        rules.append({"rule": rule, "level": level, "detail": detail, "value": value})

    h = hist.dropna(subset=["ret_next"]).tail(mc["backtest_window"])
    n = len(h)
    if n < mc["min_obs_for_tests"]:
        add("coverage", "PASS", f"only {n} outcomes; tests start at {mc['min_obs_for_tests']}")
    else:
        r = h["ret_next"].to_numpy()
        for lvl, p in (("95", 0.05), ("99", 0.01)):
            res = coverage_tests(r < h[f"{prefix}_var_{lvl}"].to_numpy(), p, mc["test_significance"])
            worst = min(res.kupiec_p, res.christoffersen_p, res.conditional_coverage_p)
            # 99% tests on fewer than 250 days expect under 2.5 breaches and have
            # little power, so before a full Basel window they can only WARN
            fail_level = "REVIEW" if (lvl == "95" or n >= mc["backtest_window"]) else "WARN"
            add(f"coverage_{lvl}", "PASS" if res.passed else fail_level,
                f"{res.breaches} breaches in {n} days (expected {res.expected:.1f}); "
                f"Kupiec p {res.kupiec_p:.3f}, Christoffersen p {res.christoffersen_p:.3f}, "
                f"conditional coverage p {res.conditional_coverage_p:.3f}", worst)
            if lvl == "99":
                zone = res.basel_zone
                add("basel_99", {"GREEN": "PASS", "YELLOW": "WARN", "RED": "REVIEW"}[zone],
                    f"{zone} zone: {res.breaches} breaches of 99% VaR in {n} days", res.breaches)
        var975 = h[f"{prefix}_var_975"].to_numpy() if f"{prefix}_var_975" in h else h[f"{prefix}_es_975"].to_numpy()
        es = es_exceedance_test(r, var975, h[f"{prefix}_es_975"].to_numpy(), h[f"{prefix}_sigma"].to_numpy())
        add("es_975", "PASS" if es["passed"] else "WARN",
            f"{es['n_exceedances']} exceedances, mean standardized shortfall {es['mean_resid']:.2f}, p {es['p_value']}",
            es["p_value"])

        n975 = int((r < var975).sum())
        n99 = int((r < h[f"{prefix}_var_99"].to_numpy()).sum())
        add("desk_limits", "REVIEW" if n99 > 12 or n975 > 30 else "PASS",
            f"{n99} breaches at 99% (limit 12) and {n975} at 97.5% (limit 30) in {n} days", n99)
        cols = [f"{w}_{k}" for w in ("champion", "challenger") for k in ("var_975", "es_975")]
        c = h.dropna(subset=cols) if set(cols) <= set(h.columns) else h.iloc[:0]
        if len(c) >= mc["min_obs_for_tests"]:
            z = compare_fz0(c["ret_next"], (c[cols[0]], c[cols[1]]), (c[cols[2]], c[cols[3]]))
            worse = z["loss_a"] > z["loss_b"]
            add("score_vs_challenger", "REVIEW" if z["b_better_p"] < mc["test_significance"] else ("WARN" if worse else "PASS"),
                f"VaR/ES score {z['loss_a']:.3f} vs challenger {z['loss_b']:.3f} over {len(c)} days (lower is better); "
                f"p that the gap is luck {min(z['a_better_p'], z['b_better_p']):.3f}", z["loss_a"] - z["loss_b"])

    if "ood_fail" in hist.columns:
        o = hist.tail(mc["error_window"])
        rate = float(o["ood_fail"].map(lambda x: len(x) > 0).mean()) if len(o) else 0.0
        add("ood_rate", "REVIEW" if rate > mc["ood_rate_review"] else "PASS",
            f"{rate:.0%} of the last {len(o)} forecasts failed out-of-domain checks", rate)

    if f_recent is not None and len(f_recent):
        recent = f_recent.tail(mc["backtest_window"])
        last60 = f_recent.tail(mc["error_window"])
        for c, (lo, hi) in getattr(params, "macro_range", {}).items():
            share = float(((last60[c] < lo) | (last60[c] > hi)).mean())
            level = "REVIEW" if share > mc["macro_range_review"] else ("WARN" if share > mc["macro_range_warn"] else "PASS")
            add(f"macro_range_{c}", level,
                f"{share:.0%} of last {len(last60)} days outside training range [{lo:.2f}, {hi:.2f}]", share)
        for name in MONITORED:
            if name not in recent or name not in params.psi_bins:
                continue
            b = params.psi_bins[name]
            v = psi(recent[name].to_numpy(), b["edges"], b["train_props"])
            add(f"psi_{name}", "WARN" if v > mc["psi_review"] else "PASS",
                f"PSI {v:.3f} over last {len(recent)} days vs training (information only)", v)
        stress = float((recent["p_stress"] > 0.5).mean()) if "p_stress" in recent else float("nan")
        add("regime_mix", "PASS", f"{stress:.0%} of last {len(recent)} days in the Stress regime", stress)

    levels = [x["level"] for x in rules]
    overall = "REVIEW" if "REVIEW" in levels else ("WARN" if "WARN" in levels else "PASS")
    return {"overall": overall, "n_outcomes": n, "rules": rules,
            "review_reasons": [f"{x['rule']}: {x['detail']}" for x in rules if x["level"] == "REVIEW"]}
