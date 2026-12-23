import json
import os

import numpy as np
import pandas as pd
import pytest

from volengine.engine import ForecastEngine
from volengine.ops import replay, run_daily
from volengine.registry import IntegrityError

ASOF = "2026-08-14"


def _approve(sb, to="ACTIVE"):
    sb["reg"].transition(sb["model_id"], to, "Test Validator", "validator", "test approval")


def test_shadow_serves_challenger_and_logs_champion(sandbox):
    r = ForecastEngine(sandbox["cfg"]).forecast(ASOF, portfolio_value=1e6)
    assert r["status"] == "SHADOW" and r["served_model"] == "garch11_challenger"
    assert r["champion"]["sigma_pct"] > 0 and r["challenger"]["sigma_pct"] > 0
    assert r["risk_pct"]["var_99"] < r["risk_pct"]["var_95"] < 0
    assert r["risk_money"]["var_99"] == pytest.approx(-r["risk_pct"]["var_99"] * 1e4, rel=1e-6)
    assert sum(r["regime"].values()) == pytest.approx(1.0, abs=1e-6)
    assert r["data_quality"]["status"] in ("PASS", "WARN")


def test_active_serves_champion(sandbox):
    _approve(sandbox)
    r = ForecastEngine(sandbox["cfg"]).forecast(ASOF)
    assert r["served_model"] == "regime_aware_multitask_ensemble"
    assert r["sigma_pct"] == pytest.approx(r["champion"]["sigma_pct"])


def test_limited_serves_more_conservative(sandbox):
    _approve(sandbox, "LIMITED")
    r = ForecastEngine(sandbox["cfg"]).forecast(ASOF)
    assert r["risk_pct"]["var_99"] == pytest.approx(min(r["champion"]["var_99_pct"], r["challenger"]["var_99_pct"]))


def test_out_of_domain_input_falls_back(sandbox):
    _approve(sandbox)
    cfg = sandbox["cfg"].copy_with(**{"serving.ood_scaled_band": [0.45, 0.55]})
    r = ForecastEngine(cfg).forecast(ASOF)
    assert r["served_model"] == "garch11_challenger"
    assert any("out of domain" in x for x in r["fallback_reasons"])


def test_stale_data_falls_back(sandbox):
    _approve(sandbox)
    cfg = sandbox["cfg"].copy_with(**{"data.quality.max_staleness_bdays": {"daily": 0, "monthly": 70}})
    r = ForecastEngine(cfg).forecast(ASOF)
    assert r["data_quality"]["status"] == "FAIL" and r["served_model"] == "garch11_challenger"


def test_blocked_model_never_serves_champion(sandbox):
    _approve(sandbox)
    sandbox["reg"].transition(sandbox["model_id"], "BLOCKED", "Ops", "owner", "incident")
    assert ForecastEngine(sandbox["cfg"]).forecast(ASOF)["served_model"] == "garch11_challenger"


def test_tampered_bundle_refuses_to_forecast(sandbox):
    path = os.path.join(sandbox["reg"].bundle_dir(sandbox["model_id"]), "tails.json")
    tails = json.load(open(path))
    tails["champion"]["var_q"]["0.01"] = -0.1          # someone loosens the 99% VaR
    json.dump(tails, open(path, "w"))
    eng = ForecastEngine(sandbox["cfg"])
    assert eng.status() == "BLOCKED"
    with pytest.raises(IntegrityError):
        eng.forecast(ASOF)


def test_forecasts_are_deterministic_and_logged(sandbox):
    eng = ForecastEngine(sandbox["cfg"])
    a, b = eng.forecast(ASOF), eng.forecast(ASOF)
    assert a["sigma_pct"] == b["sigma_pct"] and a["champion"] == b["champion"]
    assert eng.pred_log.verify()["ok"] and len(eng.pred_log.records()) == 2


def test_served_model_reproduces_validated_numbers(sandbox):
    """The weights the service loads give exactly the test MSE recorded at validation."""
    eng = ForecastEngine(sandbox["cfg"])
    _, _, f = eng.features(None)
    w = eng.mcfg["model"]["window"]
    pos = np.arange(w - 1, len(f) - 1)
    tgt = f.index[pos + 1]
    test = (tgt >= pd.Timestamp(eng.mcfg["splits"]["test"][0]))
    fr = eng.forecast_frame(f, pos[test])
    y = f["rv5"].to_numpy()[pos[test] + 1]
    mse = float(((fr["champion_sigma"].to_numpy() - y) ** 2).mean())
    ev = json.load(open(os.path.join(eng.registry.bundle_dir(eng.model_id), "evaluation.json")))
    assert mse == pytest.approx(ev["accuracy"]["champion"]["test"]["mse"], rel=1e-5)


def test_run_daily_records_outcomes_and_monitors(sandbox):
    _approve(sandbox)
    cfg = sandbox["cfg"]
    for d in ["2026-08-10", "2026-08-11", "2026-08-12"]:
        out = run_daily(cfg, d)
    assert out["monitor"]["new_outcomes"] >= 1
    assert os.path.exists(os.path.join(cfg.resolve(cfg["governance"]["logs_dir"]), "monitor_latest.json"))


def test_replay_moves_model_to_review_on_backtest_failure(sandbox):
    res = replay(sandbox["cfg"], "2025-01-01")
    assert res["summary"]["days"] > 400
    assert res["events"] and res["events"][0]["event"] == "moved to REVIEW"
    hist = res["history"]
    after = hist.loc[hist.index > pd.Timestamp(res["events"][0]["date"])]
    assert (after["served"] == "challenger").all()
