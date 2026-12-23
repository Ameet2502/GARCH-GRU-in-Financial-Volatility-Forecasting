"""
Data loading and preprocessing utilities for the GARCH-GRU replication.

Implements, faithfully to the paper (Wei, Yang, Cui 2025):
  - log-return construction:           r_t = log(p_t / p_{t-1})           (Eq. 29)
  - realized volatility target:        sigma_t = sqrt(mean_{i=0..k-1} (r_{t-i} - mu_k)^2), k=5  (Eq. 30)
  - constant-mean residual:            eps_t = r_t - mu                    (Eq. 1)
  - sliding-window supervised dataset construction (Fig. 2): a window of
    `window` consecutive days of eps_t is one input sequence X, and the
    realized volatility `horizon` days after the window's last day is the
    target y. The dataset of all such (X, y) pairs is what Fig. 2 depicts
    as "Subsample 1 ... Subsample T-m+1".
  - final `test_days` (252) pairs by *target date* are held out as the test
    set; of the remaining pairs, the last 20% (chronologically) are the
    validation set and the rest is the training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


def load_index_close(path: str, date_col: str, close_col: str,
                      start: str = "2010-01-01", end: str = "2019-12-31") -> pd.Series:
    df = pd.read_csv(path)
    if date_col not in df.columns and df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: date_col})
    df[date_col] = pd.to_datetime(df[date_col])
    df = df[[date_col, close_col]].dropna()
    df = df.sort_values(date_col).drop_duplicates(subset=date_col)
    df = df.set_index(date_col)
    s = df[close_col].astype(float)
    s = s.loc[(s.index >= start) & (s.index <= end)]
    return s


def compute_log_returns(close: pd.Series) -> pd.Series:
    """r_t = 100 * log(p_t/p_{t-1}), in PERCENTAGE POINTS -- matching the
    paper's own convention: Table 1 reports S&P 500 mean=0.0406, std=0.9307,
    which are only sensible as percent (a std of 0.93 in decimal log-returns
    would be absurd; 0.93% is the real, well-known S&P 500 daily figure).
    Earlier revisions of this code omitted the x100 scaling -- an error,
    caught during validation -- which made every downstream MSE/MAE ~1e4x
    smaller than the paper's reported figures without changing any model's
    *relative* ranking (MSE scales by the same constant for every model)."""
    r = 100.0 * np.log(close / close.shift(1)).dropna()
    r.name = "return"
    return r


def compute_realized_vol(returns: pd.Series, k: int = 5) -> pd.Series:
    """Backward-looking k-day realized volatility, Eq. 30 (population std)."""
    mu_k = returns.rolling(window=k).mean()
    sq = (returns - mu_k) ** 2
    rv = np.sqrt(sq.rolling(window=k).mean())
    rv.name = "realized_vol"
    return rv.dropna()


@dataclass
class Dataset:
    name: str
    dates: pd.DatetimeIndex          # dates aligned with `returns`/`eps`
    returns: np.ndarray              # r_t
    eps: np.ndarray                  # r_t - mu  (constant-mean residual)
    mu: float
    realized_vol: pd.Series          # sigma_t, indexed by date (Eq. 30)


def build_dataset(path: str, name: str, date_col: str = "Date", close_col: str = "Close",
                   start: str = "2010-01-01", end: str = "2019-12-31",
                   test_days: int = 252) -> Dataset:
    close = load_index_close(path, date_col, close_col, start, end)
    returns = compute_log_returns(close)

    # Estimate constant mean mu from the pre-test portion only (avoid look-ahead).
    mu = float(returns.iloc[:-test_days].mean())
    eps = returns - mu

    rv = compute_realized_vol(returns, k=5)

    return Dataset(name=name, dates=returns.index, returns=returns.values,
                    eps=eps.values, mu=mu, realized_vol=rv)


@dataclass
class Windows:
    X: np.ndarray        # (N, window, n_features)
    y: np.ndarray         # (N,)
    end_dates: np.ndarray  # date of the last day in each window (for bookkeeping)
    target_dates: np.ndarray


def make_windows(ds: Dataset, window: int, horizon: int,
                  extra_feature: np.ndarray | None = None) -> Windows:
    """Slide a `window`-day window of eps_t (optionally with an extra feature
    channel, e.g. a classical-GARCH conditional std, for the pipeline models)
    across the whole series; label each window with the realized volatility
    `horizon` days after the window's last day."""
    dates = ds.dates
    eps = ds.eps
    rv = ds.realized_vol

    # index of each date within the eps/return series
    date_to_idx = {d: i for i, d in enumerate(dates)}

    Xs, ys, end_dates, tgt_dates = [], [], [], []
    n = len(eps)
    for end_i in range(window - 1, n):
        tgt_i = end_i + horizon
        if tgt_i >= n:
            break
        end_date = dates[end_i]
        tgt_date = dates[tgt_i]
        if tgt_date not in rv.index:
            continue
        seq_eps = eps[end_i - window + 1: end_i + 1]
        if extra_feature is not None:
            seq_extra = extra_feature[end_i - window + 1: end_i + 1]
            seq = np.stack([seq_eps, seq_extra], axis=-1)
        else:
            seq = seq_eps[:, None]
        Xs.append(seq)
        ys.append(rv.loc[tgt_date])
        end_dates.append(end_date)
        tgt_dates.append(tgt_date)

    return Windows(X=np.asarray(Xs, dtype=np.float32),
                    y=np.asarray(ys, dtype=np.float32),
                    end_dates=np.asarray(end_dates),
                    target_dates=np.asarray(tgt_dates))


def split_windows(w: Windows, test_days: int = 252, val_frac: float = 0.2):
    n = len(w.y)
    n_test = min(test_days, n // 3)
    n_trainval = n - n_test
    n_val = int(round(n_trainval * val_frac))
    n_train = n_trainval - n_val

    train = Windows(w.X[:n_train], w.y[:n_train], w.end_dates[:n_train], w.target_dates[:n_train])
    val = Windows(w.X[n_train:n_train + n_val], w.y[n_train:n_train + n_val],
                  w.end_dates[n_train:n_train + n_val], w.target_dates[n_train:n_train + n_val])
    test = Windows(w.X[n_train + n_val:], w.y[n_train + n_val:],
                   w.end_dates[n_train + n_val:], w.target_dates[n_train + n_val:])
    return train, val, test


def make_multi_feature_windows(ds: Dataset, window: int, horizon: int,
                                feature_channels: list[np.ndarray]) -> Windows:
    """Like make_windows, but stacks an arbitrary number of extra feature
    channels (each an array aligned 1:1 with ds.dates/ds.eps) alongside eps.
    feature_channels[0] MUST be eps itself (ds.eps) so that models relying on
    "feature 0 drives the GARCH recursion" (HARGARCHGRUCell, GARCHGRUCell,
    etc.) keep working unmodified; callers typically pass
    [ds.eps, garch_std, vix_z, hmm_calm, hmm_neutral, hmm_stress] for the
    6-feature regime-aware model."""
    dates = ds.dates
    rv = ds.realized_vol
    n = len(ds.eps)
    channels = [np.asarray(c, dtype=np.float32) for c in feature_channels]
    for c in channels:
        assert len(c) == n, f"feature channel length {len(c)} != {n}"
    stacked = np.stack(channels, axis=-1)  # (n, n_features)

    Xs, ys, end_dates, tgt_dates = [], [], [], []
    for end_i in range(window - 1, n):
        tgt_i = end_i + horizon
        if tgt_i >= n:
            break
        end_date = dates[end_i]
        tgt_date = dates[tgt_i]
        if tgt_date not in rv.index:
            continue
        seq = stacked[end_i - window + 1: end_i + 1]
        Xs.append(seq)
        ys.append(rv.loc[tgt_date])
        end_dates.append(end_date)
        tgt_dates.append(tgt_date)

    return Windows(X=np.asarray(Xs, dtype=np.float32),
                    y=np.asarray(ys, dtype=np.float32),
                    end_dates=np.asarray(end_dates),
                    target_dates=np.asarray(tgt_dates))


@dataclass
class DualWindows:
    X: np.ndarray             # (N, window, n_scaled_features) -- scaled features for the GRU gates
    E: np.ndarray             # (N, window) -- RAW eps driving the internal HAR/GARCH recursion
    R: np.ndarray             # (N, 3) -- soft regime-probability label at the target date (may be all-NaN if unused)
    y: np.ndarray
    end_dates: np.ndarray
    target_dates: np.ndarray

    def __getitem__(self, mask):
        return DualWindows(self.X[mask], self.E[mask], self.R[mask], self.y[mask],
                            self.end_dates[mask], self.target_dates[mask])


def make_dual_path_windows(ds: Dataset, window: int, horizon: int,
                            scaled_channels: list[np.ndarray], eps_raw_channel: np.ndarray,
                            regime_probs: np.ndarray | None = None) -> DualWindows:
    """Like make_multi_feature_windows, but keeps the SCALED GRU-input
    features (`scaled_channels`, stacked into X) separate from the RAW
    residual (`eps_raw_channel`, into E) that drives the internal HAR-GARCH
    recursion -- matching the reference deck's dual-path
    ([log_return, cond_vol, std_resid] scaled + eps_raw/sigma_raw unscaled)
    design. `regime_probs`, if given, is an (n, 3) array of causal HMM
    regime probabilities aligned to ds.dates; each window's soft regime
    label R is the probability row AT THE TARGET DATE (the model predicts
    the future regime, not just its own input)."""
    dates = ds.dates
    rv = ds.realized_vol
    n = len(ds.eps)
    scaled = np.stack([np.asarray(c, dtype=np.float32) for c in scaled_channels], axis=-1)  # (n, F)
    eps_raw = np.asarray(eps_raw_channel, dtype=np.float32)
    assert len(eps_raw) == n and scaled.shape[0] == n

    Xs, Es, Rs, ys, end_dates, tgt_dates = [], [], [], [], [], []
    for end_i in range(window - 1, n):
        tgt_i = end_i + horizon
        if tgt_i >= n:
            break
        end_date = dates[end_i]
        tgt_date = dates[tgt_i]
        if tgt_date not in rv.index:
            continue
        Xs.append(scaled[end_i - window + 1: end_i + 1])
        Es.append(eps_raw[end_i - window + 1: end_i + 1])
        Rs.append(regime_probs[tgt_i] if regime_probs is not None else np.full(3, np.nan, dtype=np.float32))
        ys.append(rv.loc[tgt_date])
        end_dates.append(end_date)
        tgt_dates.append(tgt_date)

    return DualWindows(X=np.asarray(Xs, dtype=np.float32), E=np.asarray(Es, dtype=np.float32),
                        R=np.asarray(Rs, dtype=np.float32), y=np.asarray(ys, dtype=np.float32),
                        end_dates=np.asarray(end_dates), target_dates=np.asarray(tgt_dates))


def split_dual_windows_by_date(w: DualWindows,
                                train_start: str, train_end: str, val_start: str, val_end: str,
                                oos_start: str, oos_end: str):
    tgt = pd.to_datetime(w.target_dates)
    train_mask = (tgt >= train_start) & (tgt <= train_end)
    val_mask = (tgt >= val_start) & (tgt <= val_end)
    oos_mask = (tgt >= oos_start) & (tgt <= oos_end)
    return w[train_mask], w[val_mask], w[oos_mask]


def split_windows_by_date(w: Windows,
                           train_start: str = "2014-01-01", train_end: str = "2024-06-30",
                           val_start: str = "2024-07-01", val_end: str = "2024-12-31",
                           oos_start: str = "2025-01-01", oos_end: str = "2026-12-31"):
    """Calendar-date split requested for the expanded evaluation protocol:
        Train        : 2014-01-01 .. 2024-06-30
        Validation    : H2 2024 (2024-07-01 .. 2024-12-31)
        Out-of-sample : 2025-01-01 .. 2026-12-31
    Splits are made on `target_dates` (the date being forecast), which is the
    date whose label the model is scored against -- consistent with
    `split_windows`'s test-set convention above -- so a window whose *input*
    dates straddle a boundary is assigned to the split of the day it predicts,
    never letting a training window's target fall in the validation/OOS period
    or vice versa.
    """
    tgt = pd.to_datetime(w.target_dates)
    train_mask = (tgt >= train_start) & (tgt <= train_end)
    val_mask = (tgt >= val_start) & (tgt <= val_end)
    oos_mask = (tgt >= oos_start) & (tgt <= oos_end)

    def _take(mask):
        return Windows(w.X[mask], w.y[mask], w.end_dates[mask], w.target_dates[mask])

    return _take(train_mask), _take(val_mask), _take(oos_mask)
