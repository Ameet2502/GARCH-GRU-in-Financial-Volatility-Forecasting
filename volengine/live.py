"""Keeps a ready-made snapshot for the public page and refreshes it from FRED.

The page never triggers a forecast itself: visitors read one cached snapshot,
so traffic cannot slow the API down, and nothing a visitor sends reaches the
model. A background thread rebuilds it at start-up and then every few hours.

If FRED cannot be reached the page keeps working on the stored data and says
which date it stops at.
"""
from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from .datafeed import update_all
from .engine import ForecastEngine
from .risk import coverage_tests

log = logging.getLogger("volengine.live")
HISTORY_DAYS = 250          # one Basel backtesting window
STALE_AFTER_BDAYS = 5


def _round(values, digits: int = 4) -> list:
    return [None if v is None or not np.isfinite(v) else round(float(v), digits) for v in values]


def build_snapshot(engine: ForecastEngine, today: pd.Timestamp | None = None) -> dict:
    """Latest forecast plus the last 250 completed days, all from the frozen, signed model."""
    forecast = engine.forecast(log=False)
    _, _, f = engine.features()
    pos = np.arange(max(0, len(f) - 1 - HISTORY_DAYS), len(f) - 1)     # days whose outcome is known
    h = engine.forecast_frame(f, pos)
    ret = f["log_return"].to_numpy()[pos + 1]
    rv = f["rv5"].to_numpy()[pos + 1]

    backtest = []
    for prefix, name in (("champion", "Regime-aware GARCH-GRU"), ("challenger", "GARCH(1,1)")):
        if f"{prefix}_var_99" not in h:
            continue
        for level, p in (("95", 0.05), ("99", 0.01)):
            r = coverage_tests(ret < h[f"{prefix}_var_{level}"].to_numpy(), p)
            backtest.append({"model": name, "level": f"{level}%", "breaches": r.breaches, "expected": round(r.expected, 1),
                             "days": r.n_obs, "kupiec_p": round(r.kupiec_p, 3),
                             "conditional_coverage_p": round(r.conditional_coverage_p, 3),
                             "basel_zone": r.basel_zone if level == "99" else None, "passed": bool(r.passed)})

    today = pd.Timestamp(today if today is not None else datetime.now(timezone.utc).date())
    asof = pd.Timestamp(forecast["asof"])
    age = int(np.busday_count(asof.date(), max(today, asof).date()))
    man = engine.manifest
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_version": __version__,
        "data_age_bdays": age,
        "data_stale": age > STALE_AFTER_BDAYS,
        "forecast": {k: forecast[k] for k in ("asof", "status", "served_model", "policy", "fallback_reasons", "sigma_pct",
                                              "risk_pct", "regime", "champion", "challenger", "model_id")},
        "checks": [{"name": c["name"], "status": c["status"], "detail": c["detail"]}
                   for c in forecast["data_quality"]["checks"] + forecast["out_of_domain"]],
        "history": {
            "date": [str(d.date()) for d in f.index[pos + 1]],          # the day the forecast was for
            "return": _round(ret, 3), "realized_vol": _round(rv, 3),
            "champion_sigma": _round(h.get("champion_sigma", pd.Series(np.nan, h.index)), 3),
            "garch_sigma": _round(h["challenger_sigma"], 3),
            "champion_var_99": _round(h.get("champion_var_99", pd.Series(np.nan, h.index)), 3),
            "garch_var_99": _round(h["challenger_var_99"], 3),
            "p_stress": _round(h["p_stress"], 3),
        },
        "backtest": backtest,
        "accuracy": {"test_mse": man["headline"]["test_mse"], "test_period": "2 Jan 2025 to 8 Sep 2026"},
        "model": {"owner": man["owner"], "bundle_hash": man["bundle_hash"], "created_at": man["created_at"],
                  "validation_passed": man["validation"]["passed"]},
    }


class LiveState:
    def __init__(self, get_engine, refresh_hours: float = 6.0, fetch_live: bool = False, update=update_all):
        self._get_engine, self._hours = get_engine, refresh_hours
        self._fetch, self._update = fetch_live, update
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.snapshot: dict | None = None
        self.data_update: dict | None = None
        self.updating = fetch_live          # True until the first download has been tried

    @classmethod
    def from_env(cls, get_engine) -> "LiveState":
        return cls(get_engine, float(os.environ.get("VOLENGINE_REFRESH_HOURS", "6")),
                   os.environ.get("VOLENGINE_LIVE_DATA", "0") == "1")

    def rebuild(self) -> dict:
        with self._lock:
            engine = self._get_engine()
            if engine.integrity_error:       # never publish numbers from a tampered bundle
                self.snapshot = None
                raise RuntimeError(engine.integrity_error)
            self.snapshot = build_snapshot(engine)
            if self.data_update:
                self.snapshot["data_update"] = {k: v["status"] for k, v in self.data_update.items()}
            return self.snapshot

    def refresh(self) -> None:
        """One cycle. The stored data is shown first so the page is up within seconds."""
        try:
            if self.snapshot is None:
                self.rebuild()
            if self._fetch:
                self.data_update = self._update(self._get_engine().cfg)
                self.rebuild()
        except Exception:  # noqa: BLE001 - keep the last good snapshot and try again next cycle
            log.exception("snapshot refresh failed")
        finally:
            self.updating = False

    def _loop(self) -> None:
        while True:
            self.refresh()
            if self._stop.wait(self._hours * 3600):
                return

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="snapshot-refresh", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
