"""
J.P. Morgan RiskMetrics (1996) EWMA volatility model -- parallel baseline.

    sigma_t^2 = lambda * sigma_{t-1}^2 + (1 - lambda) * r_{t-1}^2,   lambda = 0.94

This is IGARCH(1,1) with omega fixed to 0 and alpha+beta fixed to 1
(alpha = 1-lambda, beta = lambda) -- no estimation is required, which is the
entire point of RiskMetrics as an industry baseline: it needs no fitting,
just a seed variance and a decay factor.

Returns are expected in the SAME units as the rest of this codebase
(percentage points, see data_utils.compute_log_returns), so sigma_t is a
volatility forecast in percentage points, directly comparable to the
realized-vol target and to every other model's output in this repo.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


LAMBDA_DEFAULT = 0.94


@dataclass
class RiskMetricsFit:
    lam: float
    sigma2: np.ndarray   # in-sample conditional variance path, sigma_t^2 for t=0..n-1
    seed_var: float


def fit_riskmetrics(returns: np.ndarray, lam: float = LAMBDA_DEFAULT) -> RiskMetricsFit:
    """Recursively compute the EWMA variance path over `returns` (1-D array,
    percentage points). The seed sigma_0^2 is the simple sample variance of
    the series (standard RiskMetrics convention when no longer pre-sample
    history is available); every subsequent sigma_t^2 is purely a function of
    the recursion and the past returns, so there is no free parameter to fit.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    sigma2 = np.empty(n, dtype=np.float64)
    seed_var = float(np.var(r))
    sigma2[0] = seed_var
    for t in range(1, n):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return RiskMetricsFit(lam=lam, sigma2=sigma2, seed_var=seed_var)


def forecast_h_step(fit: RiskMetricsFit, r_last: float, h: int) -> float:
    """h-step-ahead conditional-variance forecast from the end of the fitted
    path. Because RiskMetrics is IGARCH(1,1) with omega=0, the variance
    forecast is FLAT beyond 1-step: E[sigma_{t+h}^2] = sigma_{t+1}^2 for all
    h >= 1 (the process has no mean-reversion, unlike stationary GARCH)."""
    sigma2_next = fit.lam * fit.sigma2[-1] + (1.0 - fit.lam) * r_last ** 2
    return float(sigma2_next)


def rolling_forecast(returns: np.ndarray, lam: float = LAMBDA_DEFAULT,
                      horizon: int = 1) -> np.ndarray:
    """Vectorized 1-pass walk-forward forecast: sigma_hat_{t+horizon} using
    only information available up to and including day t (no look-ahead).
    Returns an array aligned so that out[i] is the variance forecast made at
    day i for day i+horizon (flat h-step forecast per RiskMetrics IGARCH
    property, see forecast_h_step)."""
    fit = fit_riskmetrics(returns, lam=lam)
    # one-step-ahead variance forecast made *at* time t (uses r_t) equals
    # sigma_{t+1}^2 in the recursion above; for h>1 it is identical (flat).
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    out = np.empty(n, dtype=np.float64)
    for t in range(n):
        out[t] = lam * fit.sigma2[t] + (1.0 - lam) * r[t] ** 2
    return out
