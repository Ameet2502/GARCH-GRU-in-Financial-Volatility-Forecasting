"""Daily operation, outcome recording and historical replay."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .audit import HashChainLog
from .config import Config
from .engine import ForecastEngine
from .monitoring import evaluate_monitor
from .quality import check_inputs
from .registry import SERVING

SERVED_COLS = ["sigma", "var_95", "var_99", "var_975", "es_975"]


def _logs(cfg: Config) -> str:
    return cfg.resolve(cfg["governance"]["logs_dir"])


def record_outcomes(engine: ForecastEngine, f: pd.DataFrame) -> list[dict]:
    """Attach the realized next-day return to every logged prediction whose
    target day is now known. Each outcome is written once."""
    out_log = HashChainLog(os.path.join(_logs(engine.cfg), "outcomes.jsonl"))
    done = {(r["payload"]["model_id"], r["payload"]["asof"]) for r in out_log.records()}
    new = []
    idx = {d: i for i, d in enumerate(f.index)}
    for rec in engine.pred_log.records():
        p = rec["payload"]
        key = (p["model_id"], p["asof"])
        t = pd.Timestamp(p["asof"])
        if key in done or t not in idx or idx[t] + 1 >= len(f):
            continue
        j = idx[t] + 1
        r = float(f["log_return"].iloc[j])
        payload = {"model_id": p["model_id"], "asof": p["asof"], "target_date": str(f.index[j].date()),
                   "prediction_seq": rec["seq"], "prediction_hash": rec["hash"],
                   "ret_next": r, "rv_next": float(f["rv5"].iloc[j]),
                   "breach_95": r < p["risk_pct"]["var_95"], "breach_99": r < p["risk_pct"]["var_99"]}
        new.append(out_log.append("outcome", payload)["payload"])
        done.add(key)
    return new


def history_from_logs(engine: ForecastEngine) -> pd.DataFrame:
    preds = {(r["payload"]["model_id"], r["payload"]["asof"]): r["payload"] for r in engine.pred_log.records()}
    out_log = HashChainLog(os.path.join(_logs(engine.cfg), "outcomes.jsonl"))
    rows = []
    for o in out_log.records():
        p = preds.get((o["payload"]["model_id"], o["payload"]["asof"]))
        if not p or p["model_id"] != engine.model_id:
            continue
        rows.append({"date": p["asof"], "served_sigma": p["sigma_pct"],
                     **{f"served_{k}": v for k, v in p["risk_pct"].items()},
                     "champion_sigma": (p["champion"] or {}).get("sigma_pct", np.nan),
                     "challenger_sigma": p["challenger"]["sigma_pct"],
                     "ret_next": o["payload"]["ret_next"], "rv_next": o["payload"]["rv_next"]})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def run_daily(cfg: Config, asof: str | None = None, portfolio_value: float | None = None,
              engine: ForecastEngine | None = None) -> dict:
    engine = engine or ForecastEngine(cfg)
    forecast = engine.forecast(asof, portfolio_value=portfolio_value)
    _, _, f = engine.features(forecast["asof"])
    new_outcomes = record_outcomes(engine, f)
    hist = history_from_logs(engine)
    report = evaluate_monitor(cfg, engine.params, hist, f) if len(hist) else {"overall": "PASS", "rules": [],
                                                                              "review_reasons": [], "n_outcomes": 0}
    action = None
    if report["overall"] == "REVIEW" and engine.status() in SERVING:
        action = engine.registry.transition(engine.model_id, "REVIEW", actor="monitor", role="system",
                                            reason="; ".join(report["review_reasons"]), evidence=report)["payload"]
    report.update({"asof": forecast["asof"], "model_id": engine.model_id, "status_after": engine.status(),
                   "action": action, "new_outcomes": len(new_outcomes)})
    with open(os.path.join(_logs(cfg), "monitor_latest.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    return {"forecast": forecast, "monitor": report}


def replay(cfg: Config, start: str, end: str | None = None, engine: ForecastEngine | None = None,
           initial_status: str = "ACTIVE") -> dict:
    """Run the service day by day over history with a frozen model, as if it
    had been live: daily checks, decisions, outcomes and monitoring. Nothing
    is written to the production logs."""
    engine = engine or ForecastEngine(cfg)
    close, panel, f = engine.features(None)
    dates = f.index
    sel = np.where((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end or dates[-1])))[0]
    sel = sel[sel + 1 < len(f)]                     # outcome must be known
    fr = engine.forecast_frame(f, sel)
    status = initial_status
    rows, events = [], []
    for k, pos in enumerate(sel):
        t = dates[pos]
        q = check_inputs(cfg, close.loc[:t], panel.loc[:t], t)
        ood = engine._ood_checks(f, pos)
        row = fr.iloc[k]
        ok = q.status != "FAIL" and all(o["status"] != "FAIL" for o in ood) and \
            row["champion_seed_cv"] <= cfg["serving"]["seed_disagreement_cv"]
        if status == "ACTIVE" and ok:
            served = "champion"
        elif status == "LIMITED" and ok:
            served = "champion" if row["champion_var_99"] <= row["challenger_var_99"] else "challenger"
        else:
            served = "challenger"
        rec = {"date": t, "status": status, "served": served, "quality": q.status,
               "ood_fail": [o["name"] for o in ood if o["status"] == "FAIL"],
               "ret_next": float(f["log_return"].iloc[pos + 1]), "rv_next": float(f["rv5"].iloc[pos + 1]),
               "champion_sigma": row["champion_sigma"], "challenger_sigma": row["challenger_sigma"],
               "p_stress": row["p_stress"]}
        for c in SERVED_COLS:
            rec[f"served_{c}"] = row[f"{served}_{c}"]
            rec[f"champion_{c}"] = row[f"champion_{c}"]
        rows.append(rec)
        hist = pd.DataFrame(rows).set_index("date")
        rep = evaluate_monitor(cfg, engine.params, hist, f.loc[:t])
        if rep["overall"] == "REVIEW" and status in SERVING:
            events.append({"date": str(t.date()), "event": "moved to REVIEW", "reasons": rep["review_reasons"]})
            status = "REVIEW"
    hist = pd.DataFrame(rows).set_index("date")
    final = evaluate_monitor(cfg, engine.params, hist, f.loc[:hist.index[-1]])
    champ_only = evaluate_monitor(cfg, engine.params, hist.rename(columns=lambda c: c), f.loc[:hist.index[-1]],
                                  prefix="champion")
    return {"history": hist, "events": events, "final_monitor": final, "champion_monitor": champ_only,
            "summary": {"days": int(len(hist)), "start": str(hist.index[0].date()), "end": str(hist.index[-1].date()),
                        "days_champion_served": int((hist["served"] == "champion").sum()),
                        "breaches_95": int((hist["ret_next"] < hist["served_var_95"]).sum()),
                        "breaches_99": int((hist["ret_next"] < hist["served_var_99"]).sum()),
                        "quality_fail_days": int((hist["quality"] == "FAIL").sum()),
                        "ood_fail_days": int(hist["ood_fail"].map(len).gt(0).sum())}}
