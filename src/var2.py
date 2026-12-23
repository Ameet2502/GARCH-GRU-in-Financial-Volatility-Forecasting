"""
VaR backtesting methodology matching the reference deck (Part 4, slides
30-32): training-only empirical quantile calibration, plus the four
statistical tests and two loss metrics it reports.

    VaR_t = mu_train + q_alpha^train * sigma_hat_t          (slide 30)
    violation_t = 1[ r_t < VaR_t ]

where q_alpha^train is the alpha-quantile (e.g. 5th percentile, a NEGATIVE
number) of standardized TRAINING returns -- (r - mu_train) / sigma_train --
so VaR_t is itself a (typically negative) return-level threshold, and a
violation is the day's actual return falling below it. This differs from
this codebase's original var.py (which mirrors the arXiv paper's own Eq.
31-34 sign convention); var2.py is kept separate so the original paper
replication (run_var_experiment.py) is untouched.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from dataclasses import dataclass


def historical_quantile_train(returns_train: np.ndarray, sigma_train: np.ndarray,
                               mu_train: float, alpha: float) -> float:
    """alpha-quantile of standardized training residuals (r_t - mu)/sigma_t."""
    std_resid = (returns_train - mu_train) / np.clip(sigma_train, 1e-8, None)
    return float(np.quantile(std_resid, alpha))


def var_forecast(mu_train: float, q_alpha_train: float, sigma_hat: np.ndarray) -> np.ndarray:
    """VaR_t = mu_train + q_alpha_train * sigma_hat_t (slide 30)."""
    return mu_train + q_alpha_train * np.asarray(sigma_hat)


@dataclass
class VarBacktestResult:
    model: str
    alpha: float
    n_obs: int
    n_violations: int
    violation_ratio: float
    expected_violations: float
    kupiec_stat: float
    kupiec_pvalue: float
    kupiec_pass: bool
    independence_stat: float
    independence_pvalue: float
    independence_pass: bool
    binomial_pvalue: float
    binomial_pass: bool
    mean_pinball_loss: float
    mean_lopez_loss: float
    violations: np.ndarray


def kupiec_pof_test(violations: np.ndarray, alpha: float):
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.
    H0: true violation rate == alpha. LR ~ chi2(1) under H0."""
    T = len(violations)
    x = int(violations.sum())
    p = alpha
    pihat = x / T if T > 0 else 0.0
    # guard against pihat in {0,1} (log(0))
    eps = 1e-10
    pihat_c = min(max(pihat, eps), 1 - eps)
    p_c = min(max(p, eps), 1 - eps)
    ll_null = (T - x) * np.log(1 - p_c) + x * np.log(p_c)
    ll_alt = (T - x) * np.log(1 - pihat_c) + x * np.log(pihat_c)
    LR = -2.0 * (ll_null - ll_alt)
    LR = max(LR, 0.0)
    pvalue = 1.0 - stats.chi2.cdf(LR, df=1)
    return float(LR), float(pvalue)


def christoffersen_independence_test(violations: np.ndarray):
    """Christoffersen (1998) independence test: are violations clustered
    (first-order Markov dependence) rather than i.i.d.? LR ~ chi2(1)."""
    v = violations.astype(int)
    n00 = n01 = n10 = n11 = 0
    for t in range(1, len(v)):
        prev, cur = v[t - 1], v[t]
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1
    eps = 1e-10
    n0, n1 = n00 + n01, n10 + n11
    pi01 = n01 / n0 if n0 > 0 else eps
    pi11 = n11 / n1 if n1 > 0 else eps
    pi = (n01 + n11) / (n0 + n1) if (n0 + n1) > 0 else eps
    pi01_c, pi11_c, pi_c = (min(max(x, eps), 1 - eps) for x in (pi01, pi11, pi))

    ll_restricted = (n00 + n10) * np.log(1 - pi_c) + (n01 + n11) * np.log(pi_c)
    ll_unrestricted = (n00 * np.log(1 - pi01_c) + n01 * np.log(pi01_c) +
                        n10 * np.log(1 - pi11_c) + n11 * np.log(pi11_c))
    LR = -2.0 * (ll_restricted - ll_unrestricted)
    LR = max(LR, 0.0)
    pvalue = 1.0 - stats.chi2.cdf(LR, df=1)
    return float(LR), float(pvalue)


def pinball_loss(actual_returns: np.ndarray, var_series: np.ndarray, alpha: float) -> float:
    """Quantile (pinball) loss for a quantile forecast at level alpha."""
    diff = actual_returns - var_series
    loss = np.where(diff >= 0, alpha * diff, (alpha - 1) * diff)
    return float(np.mean(loss))


def lopez_loss(actual_returns: np.ndarray, var_series: np.ndarray) -> float:
    """Lopez (1998) loss: 0 on safe days, (r_t - VaR_t)^2 on breach days
    (r_t < VaR_t)."""
    diff = actual_returns - var_series
    loss = np.where(diff < 0, diff ** 2, 0.0)
    return float(np.mean(loss))


def backtest(model_name: str, mu_train: float, q_alpha_train: float, sigma_hat: np.ndarray,
             actual_returns: np.ndarray, alpha: float = 0.05) -> VarBacktestResult:
    var_series = var_forecast(mu_train, q_alpha_train, sigma_hat)
    violations = actual_returns < var_series
    T = len(actual_returns)
    x = int(violations.sum())

    kupiec_stat, kupiec_p = kupiec_pof_test(violations, alpha)
    indep_stat, indep_p = christoffersen_independence_test(violations)
    binom_p = float(stats.binomtest(x, T, alpha, alternative="two-sided").pvalue)

    return VarBacktestResult(
        model=model_name, alpha=alpha, n_obs=T, n_violations=x,
        violation_ratio=x / T if T > 0 else 0.0, expected_violations=alpha * T,
        kupiec_stat=kupiec_stat, kupiec_pvalue=kupiec_p, kupiec_pass=kupiec_p > 0.05,
        independence_stat=indep_stat, independence_pvalue=indep_p, independence_pass=indep_p > 0.05,
        binomial_pvalue=binom_p, binomial_pass=binom_p > 0.05,
        mean_pinball_loss=pinball_loss(actual_returns, var_series, alpha),
        mean_lopez_loss=lopez_loss(actual_returns, var_series),
        violations=violations)
