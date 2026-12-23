"""REST API.

    GET  /health                 liveness and the model being served
    GET  /v1/model               manifest summary and status
    POST /v1/forecast            {"asof": "YYYY-MM-DD" | null, "portfolio_value": number | null}
    GET  /v1/monitor             latest monitoring report written by run-daily
    GET  /v1/audit/verify        integrity of bundles and logs

Set VOLENGINE_API_KEY to require an `X-API-Key` header on /v1 routes.
"""
from __future__ import annotations

import json
import os
from datetime import date
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .audit import HashChainLog
from .config import load_config
from .engine import ForecastEngine
from .registry import IntegrityError

app = FastAPI(title="Regime-Aware Volatility & VaR Engine", version=__version__)


@lru_cache(maxsize=1)
def get_engine() -> ForecastEngine:
    return ForecastEngine(load_config())


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("VOLENGINE_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


class ForecastRequest(BaseModel):
    asof: date | None = Field(default=None, description="Close of this trading day; default latest")
    portfolio_value: float | None = Field(default=None, gt=0, description="Long S&P 500 position, any currency")


@app.get("/health")
def health() -> dict:
    eng = get_engine()
    return {"ok": True, "engine_version": __version__, "model_id": eng.model_id, "status": eng.status()}


@app.get("/v1/model", dependencies=[Depends(require_key)])
def model() -> dict:
    eng = get_engine()
    m = eng.manifest
    if eng.integrity_error:
        raise HTTPException(status_code=503, detail=eng.integrity_error)
    return {"model_id": m["model_id"], "status": eng.status(), "owner": m["owner"],
            "bundle_hash": m["bundle_hash"], "created_at": m["created_at"], "data": m["data"],
            "validation": m["validation"], "headline": m["headline"], "integrity_error": eng.integrity_error}


@app.post("/v1/forecast", dependencies=[Depends(require_key)])
def forecast(req: ForecastRequest) -> dict:
    eng = get_engine()
    try:
        return eng.forecast(req.asof.isoformat() if req.asof else None, portfolio_value=req.portfolio_value)
    except IntegrityError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=f"cannot forecast for this date: {exc}") from exc


@app.get("/v1/monitor", dependencies=[Depends(require_key)])
def monitor() -> dict:
    cfg = load_config()
    path = os.path.join(cfg.resolve(cfg["governance"]["logs_dir"]), "monitor_latest.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="no monitoring report yet; run `volengine run-daily`")
    with open(path) as fh:
        return json.load(fh)


@app.get("/v1/audit/verify", dependencies=[Depends(require_key)])
def verify() -> dict:
    eng = get_engine()
    logs = eng.cfg.resolve(eng.cfg["governance"]["logs_dir"])
    out = {name: HashChainLog(os.path.join(logs, name)).verify()
           for name in ("governance.jsonl", "predictions.jsonl", "outcomes.jsonl")}
    try:
        eng.registry.verify(eng.model_id)
        out["bundle"] = {"ok": True, "model_id": eng.model_id}
    except Exception as exc:  # noqa: BLE001
        out["bundle"] = {"ok": False, "error": str(exc)}
    return out
