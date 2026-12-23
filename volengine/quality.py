"""Data-quality checks run before every forecast. A FAIL sends the service to
its challenger model; a WARN is logged and shown to the user."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .pit import PLAUSIBLE_RANGES


@dataclass
class Check:
    name: str
    status: str          # PASS | WARN | FAIL
    detail: str


@dataclass
class QualityReport:
    asof: str
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str, fail_level: str = "FAIL") -> None:
        self.checks.append(Check(name, "PASS" if ok else fail_level, detail))

    @property
    def status(self) -> str:
        levels = {c.status for c in self.checks}
        return "FAIL" if "FAIL" in levels else ("WARN" if "WARN" in levels else "PASS")

    def failures(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == "FAIL"]

    def to_dict(self) -> dict:
        return {"asof": self.asof, "status": self.status, "checks": [asdict(c) for c in self.checks]}


def check_inputs(cfg: Config, close: pd.Series, panel: pd.DataFrame,
                 asof: pd.Timestamp) -> QualityReport:
    q = cfg["data"]["quality"]
    rep = QualityReport(asof=str(pd.Timestamp(asof).date()))

    rep.add("prices_present", len(close) > 0 and close.index[-1] == asof,
            f"last price date {close.index[-1].date() if len(close) else None}, as-of {asof.date()}")
    rep.add("prices_sorted_unique", bool(close.index.is_monotonic_increasing and close.index.is_unique),
            "dates increasing and unique")
    rep.add("prices_finite_positive", bool(np.isfinite(close.values).all() and (close.values > 0).all()),
            "closes finite and positive")
    if len(close) >= 2:
        gaps = np.diff(close.index.values).astype("timedelta64[D]").astype(int)
        max_gap = int(gaps[-250:].max()) if len(gaps) else 0
        limit = int(q["max_price_gap_bdays"]) * 7 // 5 + 2
        rep.add("price_calendar_gaps", max_gap <= limit,
                f"largest gap in last year: {max_gap} calendar days (limit {limit})")
        r = 100 * np.log(close.iloc[-1] / close.iloc[-2])
        rep.add("last_return_plausible", abs(r) <= q["max_abs_daily_return_pct"],
                f"last daily return {r:.2f}%", fail_level="WARN")

    cal = close.index
    for series_id, spec in cfg["data"]["macro_series"].items():
        name = "cpi_yoy" if series_id == "CPIAUCSL" else spec["column"]
        if name not in panel.columns or asof not in panel.index:
            rep.add(f"{name}_present", False, "missing from panel")
            continue
        value = panel.at[asof, name]
        obs = panel.at[asof, f"{name}_obs"]
        if pd.isna(value) or pd.isna(obs):
            rep.add(f"{name}_present", False, "no published value available yet")
            continue
        if spec["frequency"] == "monthly":
            age = (asof - pd.Timestamp(obs)).days
            limit = q["max_staleness_bdays"]["monthly"] + int(spec["release_lag_days"])
            rep.add(f"{name}_fresh", age <= limit, f"observation {pd.Timestamp(obs).date()} is {age} days old (limit {limit})")
        else:
            age = int(((cal > pd.Timestamp(obs)) & (cal <= asof)).sum())
            limit = q["max_staleness_bdays"]["daily"]
            rep.add(f"{name}_fresh", age <= limit, f"observation {pd.Timestamp(obs).date()} is {age} trading days old (limit {limit})")
        lo, hi = PLAUSIBLE_RANGES.get(name, (-np.inf, np.inf))
        rep.add(f"{name}_plausible", lo <= value <= hi, f"value {value:.3f}, allowed [{lo}, {hi}]")
    return rep
