"""The public page's snapshot: right numbers, never blocks, survives failures."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from volengine.engine import ForecastEngine
from volengine.live import LiveState, build_snapshot


@pytest.fixture()
def engine(sandbox):
    return ForecastEngine(sandbox["cfg"])


def test_snapshot_matches_the_engine(engine):
    s = build_snapshot(engine, today=pd.Timestamp("2026-09-09"))
    f = engine.forecast(log=False)
    assert s["forecast"]["risk_pct"] == f["risk_pct"] and s["data_stale"] is False
    h = s["history"]
    assert {len(v) for v in h.values()} == {250}
    row = [b for b in s["backtest"] if b["model"] == "GJR-GARCH + VIX" and b["level"] == "99%"][0]
    assert row["breaches"] == sum(np.array(h["return"]) < np.array(h["challenger_var_99"]))
    json.dumps(s, allow_nan=False)                          # valid JSON for browsers


def test_history_dates_are_the_days_forecast_not_the_days_made(engine):
    """Each return sits beside the VaR made at the PREVIOUS close (no look-ahead on the chart)."""
    s = build_snapshot(engine)
    _, _, f = engine.features()
    d = pd.Timestamp(s["history"]["date"][-10])
    i = f.index.get_loc(d)
    assert s["history"]["return"][-10] == pytest.approx(f["log_return"].iloc[i], abs=1e-3)
    prev = engine.forecast(f.index[i - 1], log=False)
    assert s["history"]["champion_var_99"][-10] == pytest.approx(prev["champion"]["var_99_pct"], abs=1e-3)


def test_old_data_is_declared(engine):
    assert build_snapshot(engine, today=pd.Timestamp("2026-12-24"))["data_stale"] is True


def test_failed_download_keeps_the_page_up(engine):
    def broken(_cfg):
        raise OSError("FRED is down")

    live = LiveState(lambda: engine, fetch_live=True, update=broken)
    live.refresh()
    assert live.snapshot and live.snapshot["forecast"]["sigma_pct"] > 0


def test_refresh_uses_new_data(engine):
    calls = []
    live = LiveState(lambda: engine, fetch_live=True, update=lambda cfg: calls.append(1) or {"SP500": {"status": "UPDATED"}})
    live.refresh()
    assert calls == [1] and live.snapshot["data_update"] == {"SP500": "UPDATED"}


def test_tampered_bundle_is_never_published(sandbox):
    with open(f"{sandbox['reg'].bundle_dir(sandbox['model_id'])}/tails.json", "a") as fh:
        fh.write(" ")
    live = LiveState(lambda: ForecastEngine(sandbox["cfg"]))
    live.refresh()
    assert live.snapshot is None


def test_public_routes_and_closed_api(sandbox, monkeypatch):
    import yaml

    from volengine import api

    path = sandbox["tmp"] / "config.yaml"
    path.write_text(yaml.safe_dump(sandbox["cfg"].raw))
    monkeypatch.setenv("VOLENGINE_CONFIG", str(path))
    monkeypatch.delenv("VOLENGINE_API_KEY", raising=False)
    monkeypatch.setenv("VOLENGINE_REQUIRE_KEY", "1")
    api.get_engine.cache_clear()
    monkeypatch.setattr(api.live, "snapshot", None)
    client = TestClient(api.app)
    page = client.get("/")
    assert page.status_code == 200 and "default-src 'none'" in page.headers["content-security-policy"]
    assert client.get("/public/snapshot").status_code == 503     # still preparing, not an error page
    api.live.rebuild()
    assert client.get("/public/snapshot").json()["forecast"]["status"] == "SHADOW"
    assert client.get("/v1/model").status_code == 503            # no key configured: closed, not open
    assert client.post("/v1/forecast", json={}).status_code == 503
    api.get_engine.cache_clear()


def test_page_is_told_to_wait_for_fresh_data_after_a_cold_start(engine, monkeypatch):
    """The first visitor wakes the server: old numbers must be marked, never cached, then replaced."""
    from volengine import api

    seen = {}
    client = TestClient(api.app)

    def update(_cfg):
        r = client.get("/public/snapshot")               # a visitor arrives during the download
        seen.update(updating=r.json()["updating"], cache=r.headers["cache-control"])
        return {"SP500": {"status": "UPDATED"}}

    live = LiveState(lambda: engine, fetch_live=True, update=update)
    monkeypatch.setattr(api, "live", live)
    live.refresh()
    assert seen == {"updating": True, "cache": "no-store"}
    r = client.get("/public/snapshot")
    assert r.json()["updating"] is False and "max-age" in r.headers["cache-control"]


def test_a_failed_download_also_ends_the_waiting(engine):
    live = LiveState(lambda: engine, fetch_live=True, update=lambda cfg: 1 / 0)
    live.refresh()
    assert live.updating is False
