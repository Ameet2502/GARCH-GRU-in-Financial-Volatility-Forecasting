"""Point-in-time data loading.

Research code aligned every macro series by its *observation* date. That lets
a model see numbers before they were published: FRED dates May CPI on 1 May,
but the BLS releases it in mid-June. Daily series such as the Fed funds rate
and Moody's BAA spread are also published the next morning.

Here every value carries an *availability* date, and the panel for trading day
t only holds values whose availability date is on or before t. Computing the
panel with data cut at t therefore gives exactly the same row t as computing it
with the full history (tested in tests/test_pit.py).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import Config


def load_prices(cfg: Config, asof: str | pd.Timestamp | None = None) -> pd.Series:
    d = cfg["data"]
    df = pd.read_csv(cfg.resolve(d["prices_csv"]))
    date_col, close_col = d["prices_date_col"], d["prices_close_col"]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df[[date_col, close_col]].dropna().sort_values(date_col)
    df = df.drop_duplicates(subset=date_col, keep="last").set_index(date_col)
    close = df[close_col].astype(float)
    close = close.loc[close.index >= pd.Timestamp(d["history_start"])]
    if asof is not None:
        close = close.loc[close.index <= pd.Timestamp(asof)]
    close.name = "close"
    return close


def _load_fred_csv(path: str, series_id: str) -> pd.Series:
    df = pd.read_csv(path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    s = pd.to_numeric(df.set_index(date_col)[series_id], errors="coerce").dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = series_id
    return s


def availability_dates(obs_dates: pd.DatetimeIndex, spec: dict,
                       calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Date from which each observation may be used."""
    if spec["frequency"] == "monthly":
        return pd.DatetimeIndex(obs_dates).as_unit("ns") + pd.Timedelta(days=int(spec["release_lag_days"]))
    lag = int(spec.get("availability_lag_bdays", 0))
    cal = np.asarray(calendar, dtype="datetime64[ns]")
    obs = np.asarray(obs_dates, dtype="datetime64[ns]")
    if lag == 0:
        pos = np.searchsorted(cal, obs, side="left")
    else:
        pos = np.searchsorted(cal, obs, side="right") + (lag - 1)
    out = np.full(len(obs), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = pos < len(cal)
    out[ok] = cal[pos[ok]]
    # beyond the known calendar: available on the next weekday(s), which the
    # current calendar does not contain yet, so it is excluded from this panel
    out[~ok] = np.datetime64("2262-01-01")
    return pd.DatetimeIndex(out)


def build_macro_panel(cfg: Config, calendar: pd.DatetimeIndex,
                      asof: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Macro values as they were known at the close of each trading day.

    Returns columns <name> and <name>_obs (observation date of the value used),
    plus cpi_yoy and real_fed_funds = fed_funds - cpi_yoy.
    """
    d = cfg["data"]
    calendar = pd.DatetimeIndex(calendar).as_unit("ns")
    if asof is not None:
        calendar = calendar[calendar <= pd.Timestamp(asof)]
    panel = pd.DataFrame(index=calendar)
    left = pd.DataFrame({"t": calendar})
    for series_id, spec in d["macro_series"].items():
        s = _load_fred_csv(os.path.join(cfg.resolve(d["macro_dir"]), f"{series_id}.csv"), series_id)
        name = spec["column"]
        values = s
        if series_id == "CPIAUCSL":
            values = (s.pct_change(12) * 100.0).dropna()
            name = "cpi_yoy"
        avail = pd.DatetimeIndex(availability_dates(values.index, spec, calendar)).as_unit("ns")
        right = pd.DataFrame({"avail": avail, "value": values.to_numpy(),
                              "obs": pd.DatetimeIndex(values.index).as_unit("ns")}).sort_values(["avail", "obs"], kind="stable")
        if asof is not None:
            right = right[right["avail"] <= pd.Timestamp(asof)]
        # several observations can share an availability date (weekend values of a
        # daily series); sorting by (avail, obs) makes the newest one win, every time
        merged = pd.merge_asof(left, right, left_on="t", right_on="avail", direction="backward")
        panel[name] = merged["value"].to_numpy()
        panel[f"{name}_obs"] = pd.DatetimeIndex(merged["obs"]).to_numpy()
    if "fed_funds" in panel and "cpi_yoy" in panel:
        panel["real_fed_funds"] = panel["fed_funds"] - panel["cpi_yoy"]
    return panel


MACRO_FEATURES = ["vix", "credit_spread", "term_spread", "real_fed_funds"]
PLAUSIBLE_RANGES = {
    "vix": (5.0, 150.0),
    "credit_spread": (0.0, 10.0),
    "term_spread": (-6.0, 6.0),
    "fed_funds": (-1.0, 25.0),
    "cpi_yoy": (-5.0, 25.0),
}
