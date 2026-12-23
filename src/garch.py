"""
Classical GARCH(1,1) and GJR-GARCH(1,1,1) estimated by Gaussian
quasi-maximum-likelihood (scipy L-BFGS-B), implemented from scratch
(no `arch` package dependency for the core estimator, so the same
recursion can be reused inside the pipeline hybrids).

    r_t = mu + eps_t                                            (Eq. 1)
    GARCH(1,1):     sigma_t^2 = omega + alpha*eps_{t-1}^2 + beta*sigma_{t-1}^2      (Eq. 3/14)
    GJR-GARCH(1,1,1): sigma_t^2 = omega + (alpha + gamma*I[eps_{t-1}<0])*eps_{t-1}^2 + beta*sigma_{t-1}^2
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass


def _garch_variance_path(eps: np.ndarray, omega: float, alpha: float, beta: float,
                          gamma: float = 0.0, gjr: bool = False) -> np.ndarray:
    n = len(eps)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(eps)
    for t in range(1, n):
        shock = eps[t - 1] ** 2
        lev = gamma * shock * (1.0 if (gjr and eps[t - 1] < 0) else 0.0)
        sigma2[t] = omega + alpha * shock + lev + beta * sigma2[t - 1]
        sigma2[t] = max(sigma2[t], 1e-12)
    return sigma2


def _neg_log_lik(params, eps, gjr):
    if gjr:
        omega, alpha, beta, gamma = params
    else:
        omega, alpha, beta = params
        gamma = 0.0
    if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta + 0.5 * max(gamma, 0)) >= 1:
        return 1e10
    sigma2 = _garch_variance_path(eps, omega, alpha, beta, gamma, gjr)
    ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + eps ** 2 / sigma2)
    if not np.isfinite(ll):
        return 1e10
    return -ll


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    gamma: float
    gjr: bool
    sigma2_path: np.ndarray  # in-sample fitted conditional variance

    def forecast_path(self, eps_full: np.ndarray, start_idx: int) -> np.ndarray:
        """Recompute the conditional-variance recursion over the *entire*
        series (using the fitted parameters) and return sigma_t for
        t >= start_idx, i.e. genuine one-step-ahead out-of-sample forecasts
        that only ever use eps up to t-1."""
        sigma2 = _garch_variance_path(eps_full, self.omega, self.alpha, self.beta,
                                       self.gamma, self.gjr)
        return sigma2[start_idx:]

    def unconditional_var(self) -> float:
        persistence = self.alpha + self.beta + 0.5 * self.gamma
        persistence = min(persistence, 0.999)
        return self.omega / max(1.0 - persistence, 1e-6)

    def forecast_h_step(self, sigma2_one_step: np.ndarray, h: int) -> np.ndarray:
        """Closed-form multi-step GARCH variance forecast:
        E[sigma2_{t+h} | F_t] = sigma2_inf + persistence^(h-1) * (sigma2_{t+1} - sigma2_inf)
        given the one-step-ahead forecast sigma2_{t+1} (=sigma2_one_step)."""
        if h <= 1:
            return sigma2_one_step
        persistence = min(self.alpha + self.beta + 0.5 * self.gamma, 0.999)
        sigma2_inf = self.unconditional_var()
        return sigma2_inf + (persistence ** (h - 1)) * (sigma2_one_step - sigma2_inf)


def fit_garch(eps: np.ndarray, gjr: bool = False) -> GarchFit:
    var0 = np.var(eps)
    if gjr:
        x0 = np.array([0.1 * var0, 0.05, 0.85, 0.05])
        bounds = [(1e-8, None), (0.0, 1.0), (0.0, 0.999), (0.0, 1.0)]
    else:
        x0 = np.array([0.1 * var0, 0.05, 0.9])
        bounds = [(1e-8, None), (0.0, 1.0), (0.0, 0.999)]

    res = minimize(_neg_log_lik, x0, args=(eps, gjr), method="L-BFGS-B", bounds=bounds)
    if gjr:
        omega, alpha, beta, gamma = res.x
    else:
        omega, alpha, beta = res.x
        gamma = 0.0
    sigma2_path = _garch_variance_path(eps, omega, alpha, beta, gamma, gjr)
    return GarchFit(omega=omega, alpha=alpha, beta=beta, gamma=gamma, gjr=gjr,
                     sigma2_path=sigma2_path)
