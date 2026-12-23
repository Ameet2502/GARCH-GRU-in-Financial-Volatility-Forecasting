"""
Macro-indicator data pipeline for the Regime & Change-Point-Detection stage.

Loads the 6 FRED series the user supplied (fredgraph.csv format:
`observation_date,<SERIES_ID>`, blank on non-observation days) and merges
them onto a daily trading-day calendar via forward-fill (FRED series that
are naturally monthly, e.g. CPI, or that have their own holiday calendar,
are carried forward to every index-trading day -- standard practice: a
macro release is "known" from its publish date until the next one).

Series and what each is used for:
  DFF          -- Effective Fed Funds Rate (daily)              -> level, and
                   real_fed_funds = DFF - cpi_yoy_inflation
  DGS10        -- 10-Year Treasury constant maturity yield        -> level
  T10Y3M       -- 10Y minus 3M Treasury term spread (already a spread)
  CPIAUCSL     -- CPI, All Urban Consumers (monthly, NSA)         -> yoy % change
  VIXCLS       -- CBOE Volatility Index (daily)                   -> level
  BAMLH0A0HYM2 -- ICE BofA High-Yield credit spread (daily)       -> level

KNOWN DATA LIMITATION (flagged to the user): the BAMLH0A0HYM2 file the user
uploaded only contains observations from 2023-09-11 onward, not back to 2010
as the other 5 series do. Rather than silently dropping the credit-spread
feature or fabricating a synthetic backfill, this loader:
  (a) returns the credit spread column with NaN before 2023-09-11, and
  (b) returns a parallel `has_credit_spread` boolean column (False before
      2023-09-11, True from then on) so downstream code (feature scaling,
      HMM fitting, the multi-task model's macro input block) can make an
      explicit, visible decision about how to handle the gap -- e.g. using
      zero-fill + the indicator flag as a 7th macro feature, or restricting
      credit-spread-dependent analysis to the 2023-09-11+ subperiod -- rather
      than an invisible NaN silently propagating into the model.
This will be resolved properly (either by asking the user for a
longer-history series such as BAA10Y/BAA, or by fetching one, if network
access allows) before the credit spread is used as a primary regime-detection
input; for now it is loaded honestly, gaps and all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


FRED_SERIES = {
    "DFF": "fed_funds",
    "DGS10": "ust10y",
    "T10Y3M": "term_spread",
    "CPIAUCSL": "cpi",
    "VIXCLS": "vix",
    "BAMLH0A0HYM2": "credit_spread",
    "BAA10Y": "credit_spread",   # full-history (1986-) alternative to BAMLH0A0HYM2 (2023-onward only)
}


def _load_one_fred_csv(path: str, series_id: str) -> pd.Series:
    df = pd.read_csv(path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    s = pd.to_numeric(df[series_id], errors="coerce")
    # FRED's fredgraph.csv format keeps a row for every calendar day (or every
    # release-frequency slot) with the VALUE left blank on non-observation
    # days -- it does NOT omit the row. pandas' reindex(method="ffill") only
    # forward-fills labels that are *absent* from the source index; a label
    # that IS present but carries a blank/NaN value passes through as NaN
    # untouched. So we must drop those blank-value rows here (making the
    # day genuinely absent from the source series) for the reindex step in
    # load_macro_frame to correctly forward-fill across it.
    s = s.dropna()
    s.name = FRED_SERIES.get(series_id, series_id)
    return s


def load_macro_frame(paths: dict[str, str], trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """paths: {SERIES_ID: file_path}, e.g.
        {"DFF": ".../c51b6e80-DFF.csv", "DGS10": ".../6f41a934-DGS10.csv", ...}
    trading_days: the target daily index to align everything onto (typically
    the S&P 500 price series' own trading-day index).

    Returns a DataFrame indexed by trading_days with one column per series
    (forward-filled), plus derived columns `cpi_yoy` (12-period pct change on
    the raw monthly CPI print, then forward-filled onto trading_days),
    `real_fed_funds` (= fed_funds - cpi_yoy), and `has_credit_spread`.
    """
    cols = {}
    cpi_yoy_daily = None
    for series_id, path in paths.items():
        s = _load_one_fred_csv(path, series_id)
        name = FRED_SERIES.get(series_id, series_id)
        if series_id == "CPIAUCSL":
            cpi_yoy = s.pct_change(12) * 100.0
            cpi_yoy.name = "cpi_yoy"
            cpi_yoy_daily = cpi_yoy.reindex(trading_days, method="ffill")
            cols[name] = s.reindex(trading_days, method="ffill")
        else:
            cols[name] = s.reindex(trading_days, method="ffill")

    frame = pd.DataFrame(cols, index=trading_days)
    if cpi_yoy_daily is not None:
        frame["cpi_yoy"] = cpi_yoy_daily
    if "fed_funds" in frame and "cpi_yoy" in frame:
        frame["real_fed_funds"] = frame["fed_funds"] - frame["cpi_yoy"]
    if "credit_spread" in frame:
        frame["has_credit_spread"] = frame["credit_spread"].notna()
        # keep raw NaNs before first observation visible (documented above);
        # callers that need a dense feature should zero-fill AND keep the flag
    return frame


@dataclass
class MacroBundle:
    frame: pd.DataFrame
    z_frame: pd.DataFrame  # standardized (z-scored) version, fit-window mean/std only

    def standardize(self, fit_mask: np.ndarray) -> None:
        """Refit the z-score frame's mean/std using only rows where
        fit_mask is True (i.e. the training period), to avoid look-ahead
        leakage of validation/OOS-period macro statistics into scaling."""
        pass  # placeholder retained for API symmetry; see build_macro_bundle


def build_macro_bundle(paths: dict[str, str], trading_days: pd.DatetimeIndex,
                        train_mask: np.ndarray) -> MacroBundle:
    frame = load_macro_frame(paths, trading_days)
    numeric_cols = [c for c in frame.columns if c != "has_credit_spread"]
    train_frame = frame.loc[train_mask, numeric_cols]
    mu = train_frame.mean()
    sd = train_frame.std().replace(0.0, 1.0)
    z = (frame[numeric_cols] - mu) / sd
    z = z.fillna(0.0)  # credit_spread pre-2023-09-11: standardized value 0 = "at training mean"
    if "has_credit_spread" in frame.columns:
        z["has_credit_spread"] = frame["has_credit_spread"].astype(float)
    return MacroBundle(frame=frame, z_frame=z)
