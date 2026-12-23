"""
Change-point / structural-break detection for the regime-detection stage.

Three independent detectors, as requested:

  1. ICSS  -- Inclan & Tiao (1994) "Iterated Cumulative Sum of Squares".
              Recursively bisects the series wherever the cumulative sum of
              squares departs too far from a straight line, which is the
              classical test for a *variance* (not mean) structural break.
              Implemented from scratch (no package provides it).

  2. `ruptures` package algorithms -- PELT (exact, penalized), Binary
              Segmentation, and a sliding-Window detector, run on the
              squared-return signal (a break in mean-squared-return is a
              break in variance).

  3. Manual heuristic -- flag any day whose rolling-standardized log return
              z_t = (r_t - rolling_mean) / rolling_std satisfies z_t <= -3.0,
              i.e. a large, sudden negative shock (crash-day heuristic).

All three operate on the SAME percentage-point log-return series used
elsewhere in this codebase (see data_utils.compute_log_returns) and return
plain integer *positional* indices into that series (not dates), so callers
align them back to dates via `dates[idx]`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1. ICSS (Inclan & Tiao, 1994)
# ---------------------------------------------------------------------------
ICSS_CRIT_95 = 1.358  # asymptotic 95% critical value of sup|Brownian bridge|


def icss(returns: np.ndarray, min_size: int = 30, crit: float = ICSS_CRIT_95) -> list[int]:
    """Iterated Cumulative Sum of Squares change-point detection.

    For a segment x[start:end], let C_k = cumsum(x_i^2) for i=1..k and
    C_T the segment total. Define D_k = C_k/C_T - k/T (Inclan-Tiao's
    centered cumulative-sum-of-squares statistic). Under the null of
    constant variance, sqrt(T/2)*max_k|D_k| converges to sup|Brownian
    bridge|, whose 95% critical value is ~1.358. If the statistic exceeds
    the critical value, the argmax is flagged as a variance breakpoint and
    the segment is recursively bisected there (binary-segmentation form of
    the original 3-step IT algorithm).
    """
    breaks: list[int] = []

    def _search(start: int, end: int):
        T = end - start
        if T < min_size:
            return
        seg = np.asarray(returns[start:end], dtype=np.float64)
        sq = seg ** 2
        C = np.cumsum(sq)
        CT = C[-1]
        if CT <= 1e-12:
            return
        k = np.arange(1, T + 1)
        Dk = C / CT - k / T
        stat = np.sqrt(T / 2.0) * np.max(np.abs(Dk))
        if stat > crit:
            k_star = int(np.argmax(np.abs(Dk))) + 1  # 1-indexed within segment
            cp = start + k_star
            # guard against a degenerate breakpoint at the very edge, which
            # would otherwise recurse forever on a same-sized sub-segment
            if min_size <= k_star <= T - 1:
                breaks.append(cp)
                _search(start, cp)
                _search(cp, end)

    _search(0, len(returns))
    return sorted(breaks)


# ---------------------------------------------------------------------------
# 2. `ruptures` package algorithms
# ---------------------------------------------------------------------------
def ruptures_change_points(returns: np.ndarray, method: str = "pelt",
                            model: str = "l2", min_size: int = 20,
                            pen: float | None = None,
                            n_bkps: int | None = None,
                            window_width: int = 40) -> list[int]:
    """Wraps ruptures' PELT / Binseg / Window detectors on the squared-return
    signal (a change in mean of eps^2 == a change in variance).

    method: 'pelt' | 'binseg' | 'window'
    Exactly one of `pen` (penalty, PELT/Window) or `n_bkps` (fixed number of
    breakpoints, Binseg/Window) should be given; PELT requires `pen`. If
    neither is given, a BIC-style default penalty `2 * log(T)` is used.
    """
    import ruptures as rpt

    signal = (np.asarray(returns, dtype=np.float64) ** 2).reshape(-1, 1)
    T = len(signal)
    if pen is None and n_bkps is None:
        pen = 2.0 * np.log(T) * np.var(signal)

    if method == "pelt":
        algo = rpt.Pelt(model=model, min_size=min_size).fit(signal)
        bkps = algo.predict(pen=pen)
    elif method == "binseg":
        algo = rpt.Binseg(model=model, min_size=min_size).fit(signal)
        bkps = algo.predict(n_bkps=n_bkps, pen=None if n_bkps else pen)
    elif method == "window":
        algo = rpt.Window(width=window_width, model=model, min_size=min_size).fit(signal)
        bkps = algo.predict(n_bkps=n_bkps, pen=None if n_bkps else pen)
    else:
        raise ValueError(f"unknown method {method!r}")

    # ruptures appends len(signal) as a trailing sentinel breakpoint; drop it
    return [b for b in bkps if b < T]


# ---------------------------------------------------------------------------
# 3. Manual heuristic: rolling-standardized z <= -3.0
# ---------------------------------------------------------------------------
def z_score_shock_flags(returns: np.ndarray, window: int = 20,
                         threshold: float = -3.0) -> np.ndarray:
    """Boolean array, True on day t if the rolling-standardized return
    z_t = (r_t - rolling_mean_{t-window..t-1}) / rolling_std_{t-window..t-1}
    is <= threshold (a large, sudden negative shock). Uses only *past* data
    (shifted rolling window) to avoid look-ahead."""
    r = pd.Series(np.asarray(returns, dtype=np.float64))
    roll_mean = r.rolling(window).mean().shift(1)
    roll_std = r.rolling(window).std(ddof=0).shift(1)
    z = (r - roll_mean) / roll_std.replace(0.0, np.nan)
    flags = (z <= threshold).fillna(False).to_numpy()
    return flags


# ---------------------------------------------------------------------------
# Consolidated report
# ---------------------------------------------------------------------------
@dataclass
class ChangePointReport:
    icss_idx: list[int]
    pelt_idx: list[int]
    binseg_idx: list[int]
    window_idx: list[int]
    zshock_idx: list[int]
    dates: pd.DatetimeIndex = field(default=None)

    def to_frame(self) -> pd.DataFrame:
        """One row per detector-flagged index, tagged by detector, with the
        date attached if `dates` was supplied."""
        rows = []
        for name, idxs in [("icss", self.icss_idx), ("pelt", self.pelt_idx),
                           ("binseg", self.binseg_idx), ("window", self.window_idx),
                           ("zshock", self.zshock_idx)]:
            for i in idxs:
                rows.append({"method": name, "index": i,
                             "date": self.dates[i] if self.dates is not None else None})
        return pd.DataFrame(rows)


def detect_all(returns: np.ndarray, dates: pd.DatetimeIndex | None = None) -> ChangePointReport:
    icss_idx = icss(returns)
    pelt_idx = ruptures_change_points(returns, method="pelt")
    binseg_idx = ruptures_change_points(returns, method="binseg", n_bkps=max(len(icss_idx), 5))
    window_idx = ruptures_change_points(returns, method="window", n_bkps=max(len(icss_idx), 5))
    zshock_idx = list(np.flatnonzero(z_score_shock_flags(returns)))
    return ChangePointReport(icss_idx=icss_idx, pelt_idx=pelt_idx, binseg_idx=binseg_idx,
                              window_idx=window_idx, zshock_idx=zshock_idx, dates=dates)
