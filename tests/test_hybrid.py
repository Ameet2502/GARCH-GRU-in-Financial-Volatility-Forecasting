"""The pilot model: same numbers as the contest, no look-ahead, safe when inputs fail."""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from volengine.engine import ForecastEngine
from volengine.hybrid import GRU, recursion, statistical_paths
from volengine.monitoring import evaluate_monitor
from volengine.pilot import pilot_status
from volengine.risk import compare_fz0, fz0_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research", "model_selection"))
ASOF = "2026-08-14"


@pytest.fixture()
def eng(sandbox):
    return ForecastEngine(sandbox["cfg"])


def _approve(sb, to="ACTIVE"):
    sb["reg"].transition(sb["model_id"], to, "Test Validator", "validator", "test approval")


def _cfg_with_macro(sandbox, edit):
    """A copy of the macro folder with one series changed."""
    d = sandbox["tmp"] / "macro"
    shutil.copytree(os.path.join(ROOT, "data", "macro"), d)
    edit(d)
    return sandbox["cfg"].copy_with(**{"data.macro_dir": str(d)})


def _edit_csv(name, fn):
    def go(d):
        t = pd.read_csv(d / f"{name}.csv")
        fn(t)
        t.to_csv(d / f"{name}.csv", index=False)
    return go


def test_recursion_is_garch():
    rng = np.random.default_rng(1)
    d, s = rng.random(50), [0.7]
    for x in d:
        s.append(x + 0.9 * s[-1])
    np.testing.assert_allclose(recursion(d, 0.9, 0.7), s, rtol=1e-12)


def test_formula_is_the_one_that_won_the_contest(eng):
    contest = pytest.importorskip("contest")
    p, f = eng.hybrid.p, eng.features()[2]
    paths = statistical_paths(p, f["log_return"].to_numpy(), f["vix"].to_numpy())
    b, logit = p["gjr_vix"], lambda v: np.log(v / (1 - v))
    th = [np.log(b["omega"]), np.log(b["alpha"]), np.log(b["gamma"]), logit(b["beta"]), np.log(b["delta"])]
    np.testing.assert_allclose(paths["base"], contest.v_gjrx(th, paths["e"], paths["x"], p["init_var"]), rtol=1e-9)


def test_numpy_gru_matches_pytorch(eng):
    torch = pytest.importorskip("torch")
    from neural import Net
    x = np.random.default_rng(0).normal(0, 1.5, (300, 22, 5)).astype(np.float32)
    for s in eng.manifest["seeds"]:
        path = os.path.join(eng.registry.bundle_dir(eng.model_id), f"correction_seed{s}.pt")
        net = Net(5)
        net.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            ref = net.eval()(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(GRU(path)(x), ref, atol=2e-6)


def test_forecasts_never_change_when_the_future_arrives(eng):
    f = eng.features()[2]
    pos = np.arange(1000, 3000, 97)
    full = eng.forecast_frame(f, pos)
    for i in (0, 7, 20):
        cut = eng.forecast_frame(f.iloc[: pos[i] + 1], np.array([pos[i]])).iloc[0]
        np.testing.assert_allclose(cut.to_numpy(float), full.iloc[i].to_numpy(float), rtol=1e-9)


def test_risk_numbers_are_ordered(eng):
    f = eng.features()[2]
    h = eng.forecast_frame(f, np.arange(500, len(f), 11))
    for w in ("champion", "challenger", "backstop"):
        assert (h[f"{w}_var_99"] < h[f"{w}_var_975"]).all() and (h[f"{w}_var_975"] < h[f"{w}_var_95"]).all()
        assert (h[f"{w}_es_975"] < h[f"{w}_var_975"]).all()


def test_shadow_serves_the_formula_not_the_network(eng):
    r = eng.forecast(ASOF)
    assert r["status"] == "SHADOW" and r["served_model"] == "gjr_vix"
    assert r["risk_pct"]["es_975"] == r["challenger"]["es_975_pct"] != r["champion"]["es_975_pct"]
    assert r["champion"]["sigma_pct"] / r["challenger"]["sigma_pct"] == pytest.approx(r["neural_correction"], rel=0.02)


@pytest.mark.parametrize("status", ["SHADOW", "ACTIVE"])
def test_missing_vix_uses_prices_only(sandbox, status):
    if status == "ACTIVE":
        _approve(sandbox)
    cfg = _cfg_with_macro(sandbox, _edit_csv("VIXCLS", lambda t: t.drop(t[t.iloc[:, 0] > "2026-07-20"].index, inplace=True)))
    r = ForecastEngine(cfg).forecast(ASOF)
    assert r["served_model"] == "garch11" and any("vix_fresh" in x for x in r["fallback_reasons"])
    clean = ForecastEngine(sandbox["cfg"]).forecast(ASOF)
    assert r["risk_pct"]["var_99"] == pytest.approx(clean["backstop"]["var_99_pct"])      # untouched by the bad VIX


def test_vix_beyond_anything_seen_uses_prices_only(sandbox):
    def spike(t):
        t.loc[t.iloc[:, 0] == ASOF, "VIXCLS"] = 140.0
    r = ForecastEngine(_cfg_with_macro(sandbox, _edit_csv("VIXCLS", spike))).forecast(ASOF)
    assert r["served_model"] == "garch11"


def test_series_the_model_does_not_read_cannot_stop_it(sandbox):
    _approve(sandbox)
    cfg = _cfg_with_macro(sandbox, _edit_csv("BAA10Y", lambda t: t.drop(t[t.iloc[:, 0] > "2026-07-20"].index, inplace=True)))
    r = ForecastEngine(cfg).forecast(ASOF)
    assert r["data_quality"]["status"] == "FAIL" and r["served_model"] == "gjr_vix_neural"


def test_extreme_correction_is_ignored(sandbox, monkeypatch):
    _approve(sandbox)
    e = ForecastEngine(sandbox["cfg"])
    e.hybrid.p["correction_range"] = [5.0, 6.0]
    r = e.forecast(ASOF)
    assert r["served_model"] == "gjr_vix" and any("correction" in x for x in r["fallback_reasons"])


def test_fz0_prefers_the_true_risk():
    r = np.random.default_rng(3).standard_normal(200_000)
    v, es = -1.95996, -2.33780                                          # true 2.5% VaR and ES of N(0,1)
    score = lambda k: fz0_loss(r, np.full_like(r, v * k), np.full_like(r, es * k)).mean()
    assert score(1.0) < min(score(0.8), score(1.25))
    z = compare_fz0(r[:5000], (np.full(5000, v), np.full(5000, es)), (np.full(5000, 2 * v), np.full(5000, 2 * es)))
    assert z["a_better_p"] < 0.01


def test_monitor_enforces_desk_limits(eng):
    rng = np.random.default_rng(0)
    n = 250
    h = pd.DataFrame({"ret_next": rng.normal(0, 1, n)})
    for w in ("served", "champion", "challenger"):
        for k, v in {"sigma": 1.0, "var_95": -1.645, "var_99": -2.326, "var_975": -1.96, "es_975": -2.338}.items():
            h[f"{w}_{k}"] = v
    h["ret_next"] = np.clip(h["ret_next"], -2.2, None)
    ok = {r["rule"]: r["level"] for r in evaluate_monitor(eng.cfg, eng.params, h)["rules"]}
    assert ok["desk_limits"] == "PASS" and ok["score_vs_challenger"] == "PASS"
    h.loc[::19, "ret_next"] = -3.0                                       # 14 breaches at 99%
    bad = {r["rule"]: r["level"] for r in evaluate_monitor(eng.cfg, eng.params, h)["rules"]}
    assert bad["desk_limits"] == "REVIEW"


def test_pilot_counts_only_days_after_the_freeze(eng):
    s = pilot_status(eng)
    assert s["trained_to"] == "2026-09-08" and s["fresh_days"] == 0 and not s.get("ready_for_validator")
    eng.manifest["data"]["last_date"] = "2026-06-30"                     # pretend it was frozen earlier
    s = pilot_status(eng)
    f = eng.features()[2]
    assert s["fresh_days"] == int((f.index > "2026-06-30").sum()) and s["first_day"] > "2026-06-30"
    assert any("trading days" in m for m in s["missing"]) and any("validator" in m for m in s["missing"])


def test_bundle_carries_the_rules_and_results(eng):
    d = eng.registry.bundle_dir(eng.model_id)
    with open(os.path.join(d, "PROTOCOL.md")) as a, open(os.path.join(ROOT, "research", "model_selection", "PROTOCOL.md")) as b:
        assert a.read() == b.read()
    ev = json.load(open(os.path.join(d, "evaluation.json")))
    sel = ev["periods"]["selection"]
    assert min(sel, key=lambda k: sel[k]["FZ0"]) == "gru_hybrid"
    assert ev["comparisons"]["confirmation"]["gru_hybrid_better_than_gjr_vix"]["gain"] < 0   # the weak spot stays on record
    assert eng.manifest["validation"]["passed"] and eng.manifest["official_model_validation"]["passed"]


def test_legacy_bundle_still_reproduces(legacy):
    r = ForecastEngine(legacy["cfg"]).forecast(ASOF)
    assert r["served_model"] == "garch11_challenger" and r["champion"]["es_975_pct"] < 0
