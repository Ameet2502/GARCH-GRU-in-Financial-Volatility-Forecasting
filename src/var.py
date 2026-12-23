"""Value-at-Risk backtesting (paper Sec. 5, Eq. 31-34): non-parametric VaR
from the empirical quantile of standardized historical residuals, combined
with each model's one-day-ahead volatility forecast."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class VarResult:
    model: str
    alpha: float
    n_forecasts: int
    n_violations: int
    violation_ratio: float
    var_series: np.ndarray
    returns: np.ndarray
    dates: np.ndarray
    violations: np.ndarray


def historical_quantile(eps_train: np.ndarray, realized_vol_train: np.ndarray, alpha: float) -> float:
    """q_alpha of the standardized residuals eps_t / sigma_t (Eq.32)."""
    std_resid = eps_train / np.clip(realized_vol_train, 1e-8, None)
    return float(np.quantile(std_resid, alpha))


def compute_var(mu: float, q_alpha: float, sigma_forecast: np.ndarray) -> np.ndarray:
    """Eq.32: VaR_{t+1}^alpha = mu - q_alpha(eps) * sigma_hat_{t+1}."""
    return mu - q_alpha * sigma_forecast


def backtest(model_name: str, mu: float, q_alpha: float, sigma_forecast: np.ndarray,
             actual_returns: np.ndarray, dates: np.ndarray, alpha: float = 0.05) -> VarResult:
    var_series = compute_var(mu, q_alpha, sigma_forecast)
    violations = actual_returns < (-var_series)   # Eq.33
    n_viol = int(violations.sum())
    ratio = n_viol / len(actual_returns)
    return VarResult(model=model_name, alpha=alpha, n_forecasts=len(actual_returns),
                      n_violations=n_viol, violation_ratio=ratio, var_series=var_series,
                      returns=actual_returns, dates=dates, violations=violations)
