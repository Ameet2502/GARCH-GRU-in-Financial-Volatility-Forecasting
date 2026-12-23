import yaml
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(sandbox, monkeypatch):
    cfg_path = sandbox["tmp"] / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(sandbox["cfg"].raw))
    monkeypatch.setenv("VOLENGINE_CONFIG", str(cfg_path))
    monkeypatch.setenv("VOLENGINE_API_KEY", "test-key")
    from volengine import api
    api.get_engine.cache_clear()
    yield TestClient(api.app)
    api.get_engine.cache_clear()


def test_health_open(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "SHADOW"


def test_key_required(client):
    assert client.post("/v1/forecast", json={}).status_code == 401
    assert client.get("/v1/model", headers={"X-API-Key": "wrong"}).status_code == 401


def test_forecast_and_model(client):
    h = {"X-API-Key": "test-key"}
    r = client.post("/v1/forecast", json={"asof": "2026-08-14", "portfolio_value": 2_500_000}, headers=h)
    assert r.status_code == 200
    body = r.json()
    assert body["asof"] == "2026-08-14" and body["risk_money"]["var_99"] > 0
    m = client.get("/v1/model", headers=h).json()
    assert "passed" in m["validation"] and m["bundle_hash"]
    assert client.get("/v1/audit/verify", headers=h).json()["bundle"]["ok"] is True


def test_bad_input_rejected(client):
    r = client.post("/v1/forecast", json={"portfolio_value": -5}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 422
