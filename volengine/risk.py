"""Risk measures and the statistical tests a model-validation team expects.

VaR and ES are produced as RETURN thresholds in percent (negative numbers):
    VaR_a,t  = mu + q_a * sigma_hat_t            q_a = a-quantile of standardized training residuals
    ES_a,t   = mu + es_a * sigma_hat_t           es_a = mean of standardized residuals below q_a
A breach is a realized return below the VaR threshold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from src.var2 import christoffersen_independence_test, kupiec_pof_test


# ------------------------------------------------------------------ calibration
def calibrate_tail(z_train: np.ndarray, var_levels: list[float], es_level: float,
                   z_stress: np.ndarray | None = None) -> dict:
    """Empirical quantiles and ES multipliers of standardized training residuals.

    VaR quantiles come from the whole training sample. Expected Shortfall
    follows the Basel FRTB principle of calibrating to a period of stress: when
    `z_stress` (residuals from the most volatile 250 days of training) is given,
    the 97.5% threshold and ES multiplier are the more conservative of the
    full-sample and stressed estimates. Both are recorded."""
    z = np.asarray(z_train, float)
    out = {"var_q": {str(a): float(np.quantile(z, a)) for a in var_levels}}
    q = float(np.quantile(z, es_level))
    es_full = float(z[z <= q].mean())
    out["es_q_full"], out["es_mult_full"] = q, es_full
    out["es_q"], out["es_mult"] = q, es_full
    if z_stress is not None and len(z_stress) >= 100:
        zs = np.asarray(z_stress, float)
        qs = float(np.quantile(zs, es_level))
        es_s = float(zs[zs <= qs].mean())
        out["es_q_stressed"], out["es_mult_stressed"] = qs, es_s
        out["es_q"], out["es_mult"] = min(q, qs), min(es_full, es_s)
    out["n_train"] = int(len(z))
    return out


def risk_numbers(mu: float, sigma_hat: float, tail: dict, var_levels: list[float]) -> dict:
    d = {f"var_{int(round((1 - a) * 100))}": mu + tail["var_q"][str(a)] * sigma_hat for a in var_levels}
    d["var_975"] = mu + tail["es_q"] * sigma_hat
    d["es_975"] = mu + tail["es_mult"] * sigma_hat
    return d


# ------------------------------------------------------------------ coverage tests
def basel_zone(n_breaches: int, n_obs: int, p: float) -> str:
    """Basel traffic light by cumulative binomial probability:
    green below 95%, yellow below 99.99%, red otherwise (250 obs at 99%:
    green 0-4, yellow 5-9, red 10+)."""
    cdf = stats.binom.cdf(n_breaches, n_obs, p)
    if cdf < 0.95:
        return "GREEN"
    if cdf < 0.9999:
        return "YELLOW"
    return "RED"


@dataclass
class CoverageResult:
    level: float
    n_obs: int
    breaches: int
    expected: float
    rate: float
    kupiec_p: float
    christoffersen_p: float
    conditional_coverage_p: float
    binomial_p: float
    basel_zone: str
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def coverage_tests(breaches: np.ndarray, p: float, significance: float = 0.05) -> CoverageResult:
    b = np.asarray(breaches, bool)
    n, x = len(b), int(b.sum())
    lr_uc, p_uc = kupiec_pof_test(b, p)
    lr_ind, p_ind = christoffersen_independence_test(b)
    p_cc = float(1 - stats.chi2.cdf(lr_uc + lr_ind, df=2))
    p_bin = float(stats.binomtest(x, n, p).pvalue) if n else float("nan")
    passed = min(p_uc, p_ind, p_cc) >= significance
    return CoverageResult(level=1 - p, n_obs=n, breaches=x, expected=n * p, rate=x / n if n else float("nan"),
                          kupiec_p=p_uc, christoffersen_p=p_ind, conditional_coverage_p=p_cc,
                          binomial_p=p_bin, basel_zone=basel_zone(x, n, p), passed=bool(passed))


def es_exceedance_test(returns: np.ndarray, var_t: np.ndarray, es_t: np.ndarray, sigma_t: np.ndarray,
                       n_boot: int = 5000, seed: int = 0) -> dict:
    """McNeil and Frey (2000): on VaR-breach days the standardized exceedance
    (r - ES) / sigma should have mean zero. One-sided bootstrap p-value for the
    alternative that ES understates losses (mean < 0)."""
    r, v, e, s = (np.asarray(a, float) for a in (returns, var_t, es_t, sigma_t))
    hit = r < v
    resid = (r[hit] - e[hit]) / s[hit]
    if len(resid) < 3:
        return {"n_exceedances": int(len(resid)), "mean_resid": float(resid.mean()) if len(resid) else float("nan"),
                "p_value": float("nan"), "passed": True, "note": "too few exceedances to test"}
    rng = np.random.default_rng(seed)
    centred = resid - resid.mean()
    boot = rng.choice(centred, size=(n_boot, len(resid)), replace=True).mean(axis=1)
    p = float((boot <= resid.mean()).mean())
    return {"n_exceedances": int(len(resid)), "mean_resid": float(resid.mean()), "p_value": p,
            "passed": bool(p >= 0.05)}


# ------------------------------------------------------------------ forecast accuracy
def accuracy(pred: np.ndarray, y: np.ndarray) -> dict:
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    err = pred - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    yv, pv = np.clip(y, 1e-8, None) ** 2, np.clip(pred, 1e-8, None) ** 2
    return {"n": int(len(y)), "mse": float((err ** 2).mean()), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "qlike": float(np.mean(yv / pv - np.log(yv / pv) - 1)),
            "smape": float(np.mean(2 * np.abs(err) / (np.abs(pred) + np.abs(y) + 1e-8)) * 100)}


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 4) -> dict:
    """DM test with Newey-West variance (lag covers the 5-day overlap in the
    realized-vol target) and the Harvey-Leybourne-Newbold small-sample fix.
    Negative statistic: model A has lower loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = (dc @ dc) / T
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * (dc[k:] @ dc[:-k]) / T
    if var <= 0:
        return {"statistic": 0.0, "p_value": 1.0, "mean_loss_diff": float(dbar)}
    dm = dbar / np.sqrt(var / T)
    h = 1
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = float(dm * hln)
    p = float(2 * stats.t.sf(abs(stat), df=T - 1))
    return {"statistic": stat, "p_value": p, "mean_loss_diff": float(dbar)}


def psi(values: np.ndarray, edges: list[float], train_props: list[float]) -> float:
    """Population Stability Index of recent values against training bins."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan")
    cur = np.histogram(v, bins=np.asarray(edges))[0] / len(v)
    exp = np.asarray(train_props, float)
    cur, exp = np.clip(cur, 1e-4, None), np.clip(exp, 1e-4, None)
    return float(np.sum((cur - exp) * np.log(cur / exp)))


def fz0_loss(returns: np.ndarray, var_t: np.ndarray, es_t: np.ndarray, level: float = 0.025) -> np.ndarray:
    """Joint score for VaR and ES at one level (Fissler-Ziegel; FZ0 in Patton, Ziegel and Chen 2019).
    Lower is better. Unlike a coverage test it ranks models: it rewards being right, not only cautious."""
    r, v, e = (np.asarray(a, float) for a in (returns, var_t, es_t))
    return -(r <= v).astype(float) * (v - r) / (level * e) + v / e + np.log(-e) - 1


def compare_fz0(returns, a: tuple, b: tuple, level: float = 0.025) -> dict:
    """Is model A better than model B? a and b are (VaR, ES) arrays. Small p: A is better."""
    la, lb = fz0_loss(returns, *a, level), fz0_loss(returns, *b, level)
    stat = diebold_mariano(la, lb, lag=5)["statistic"]
    return {"loss_a": float(la.mean()), "loss_b": float(lb.mean()), "a_better_p": float(stats.norm.cdf(stat)),
            "b_better_p": float(stats.norm.sf(stat))}
