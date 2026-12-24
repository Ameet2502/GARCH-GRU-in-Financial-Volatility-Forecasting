"""Feature pipeline: fit on the training window once, then apply causally.

Every fitted quantity (training mean, GARCH parameters and start variance,
min-max scalers, HMM parameters, drift-monitoring bins) is stored as plain
JSON in the model bundle. Nothing is refitted at serving time, and nothing
uses data after the row it describes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.garch import fit_garch

from .config import Config
from .pit import MACRO_FEATURES

SCALED_INPUTS = ["log_return", "cond_vol", "std_resid"]
HMM_INPUTS = ["rv5"] + MACRO_FEATURES
REGIME_COLS = ["p_calm", "p_neutral", "p_stress"]
REGIME_NAMES = ["Calm", "Neutral", "Stress"]
MONITORED = ["log_return", "cond_vol", "std_resid", "rv5"] + MACRO_FEATURES


def log_returns(close: pd.Series) -> pd.Series:
    r = 100.0 * np.log(close / close.shift(1))
    return r.dropna().rename("log_return")


def realized_vol(returns: pd.Series, k: int) -> pd.Series:
    mu_k = returns.rolling(window=k).mean()
    return np.sqrt(((returns - mu_k) ** 2).rolling(window=k).mean()).rename("rv5")


def garch_path(eps: np.ndarray, omega: float, alpha: float, beta: float, init_var: float,
               gamma: float = 0.0) -> np.ndarray:
    """sigma2[t] = one-step forecast for day t using eps up to t-1.
    Starts from the TRAINING variance (stored), so the path never depends on
    data after the start of the series."""
    n = len(eps)
    s2 = np.empty(n)
    s2[0] = init_var
    for t in range(1, n):
        e2 = eps[t - 1] ** 2
        lev = gamma * e2 if (gamma > 0 and eps[t - 1] < 0) else 0.0
        s2[t] = max(omega + alpha * e2 + lev + beta * s2[t - 1], 1e-12)
    return s2


def garch_next(eps_last: float, s2_last: float, p: dict) -> float:
    lev = p.get("gamma", 0.0) * eps_last ** 2 if eps_last < 0 else 0.0
    return max(p["omega"] + p["alpha"] * eps_last ** 2 + lev + p["beta"] * s2_last, 1e-12)


def ewma_next(returns: np.ndarray, lam: float, seed_var: float) -> np.ndarray:
    """out[t] = EWMA variance forecast for day t+1 made at the close of day t."""
    s2 = seed_var
    out = np.empty(len(returns))
    for t, r in enumerate(returns):
        out[t] = lam * s2 + (1 - lam) * r ** 2
        s2 = out[t]
    return out


# --------------------------------------------------------------------------
# HMM stored as parameters, filtered without hmmlearn at serving time
# --------------------------------------------------------------------------
def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """scipy's version spends most of a forecast on generality this filter never uses."""
    top = a.max(axis=axis, keepdims=True)
    out = np.log(np.exp(a - top).sum(axis=axis, keepdims=True)) + top
    return out.item() if axis is None else out.squeeze(axis)


def hmm_forward_filter(X: np.ndarray, hp: dict) -> np.ndarray:
    """Causal P(state_t | x_1..x_t), columns ordered Calm/Neutral/Stress."""
    Xs = (np.asarray(X, float) - np.asarray(hp["feat_mean"])) / np.asarray(hp["feat_std"])
    means = np.asarray(hp["means"])
    covars = np.asarray(hp["covars"])
    T, D = Xs.shape
    K = means.shape[0]
    logB = np.empty((T, K))
    for k in range(K):
        cov = covars[k]
        diff = Xs - means[k]
        prec = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        maha = np.einsum("ti,ij,tj->t", diff, prec, diff)
        logB[:, k] = -0.5 * (D * np.log(2 * np.pi) + logdet + maha)
    logA = np.log(np.clip(np.asarray(hp["transmat"]), 1e-300, 1.0))
    la = np.log(np.clip(np.asarray(hp["startprob"]), 1e-300, 1.0)) + logB[0]
    la -= _logsumexp(la)
    out = np.empty((T, K))
    out[0] = la
    for t in range(1, T):
        la = _logsumexp(la[:, None] + logA, axis=0) + logB[t]
        la -= _logsumexp(la)
        out[t] = la
    return np.exp(out)[:, np.asarray(hp["order"])]


def fit_hmm_params(X_train: np.ndarray, n_states: int, seed: int = 0, n_restarts: int = 10,
                   min_persistence: float = 0.8) -> dict:
    """EM can stop at a degenerate solution (two states that flip every day).
    Fit from several starts and keep the highest-likelihood fit whose states
    are persistent (every diagonal transition probability >= min_persistence)."""
    from hmmlearn import hmm
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X_train - mu) / sd
    tried = []
    best = None
    for k in range(n_restarts):
        m = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=200,
                            random_state=seed + k, tol=1e-4)
        m.fit(Xs)
        score = float(m.score(Xs))
        persistent = bool(np.diag(m.transmat_).min() >= min_persistence)
        tried.append({"start": seed + k, "loglik": round(score, 2), "persistent": persistent,
                      "min_diag": round(float(np.diag(m.transmat_).min()), 3)})
        if persistent and (best is None or score > best[0]):
            best = (score, m, seed + k)
    if best is None:
        raise RuntimeError(f"no persistent HMM solution in {n_restarts} starts: {tried}")
    score, m, start = best
    return {"startprob": m.startprob_.tolist(), "transmat": m.transmat_.tolist(),
            "means": m.means_.tolist(), "covars": m.covars_.tolist(),
            "order": np.argsort(m.means_[:, 0]).tolist(),
            "feat_mean": mu.tolist(), "feat_std": sd.tolist(), "converged": bool(m.monitor_.converged),
            "loglik": score, "chosen_start": start, "restarts": tried}


# --------------------------------------------------------------------------
@dataclass
class FeatureParams:
    mu: float
    garch: dict            # omega, alpha, beta, init_var
    gjr: dict              # omega, alpha, beta, gamma, init_var
    ewma: dict             # lam, seed_var
    scalers: dict          # name -> [lo, hi]
    hmm: dict
    macro_stats: dict      # name -> [mean, std] on training rows
    psi_bins: dict         # name -> {"edges": [...], "train_props": [...]}
    train_range: list
    macro_range: dict      # name -> [min, max] on training rows

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureParams":
        return cls(**d)


def _base_frame(close: pd.Series, panel: pd.DataFrame, rv_days: int) -> pd.DataFrame:
    r = log_returns(close)
    f = pd.DataFrame({"log_return": r})
    f["rv5"] = realized_vol(r, rv_days)
    for c in MACRO_FEATURES:
        f[c] = panel[c].reindex(f.index)
    # rows before every input exists are dropped (fixed start, so truncation-safe)
    first_ok = f.dropna().index.min()
    return f.loc[f.index >= first_ok]


def fit_feature_params(cfg: Config, close: pd.Series, panel: pd.DataFrame) -> FeatureParams:
    m = cfg["model"]
    t0, t1 = (pd.Timestamp(x) for x in cfg["splits"]["train"])
    f = _base_frame(close, panel, m["realized_vol_days"])
    train = (f.index >= t0) & (f.index <= t1)
    mu = float(f.loc[train, "log_return"].mean())
    eps_train = (f.loc[train, "log_return"] - mu).to_numpy()
    init_var = float(np.var(eps_train))
    g = fit_garch(eps_train, gjr=False)
    gj = fit_garch(eps_train, gjr=True)
    garch = {"omega": float(g.omega), "alpha": float(g.alpha), "beta": float(g.beta), "init_var": init_var}
    gjr = {"omega": float(gj.omega), "alpha": float(gj.alpha), "beta": float(gj.beta),
           "gamma": float(gj.gamma), "init_var": init_var}
    eps = (f["log_return"] - mu).to_numpy()
    cond_vol = np.sqrt(garch_path(eps, garch["omega"], garch["alpha"], garch["beta"], init_var))
    std_resid = eps / np.clip(cond_vol, 1e-8, None)
    raw = {"log_return": f["log_return"].to_numpy(), "cond_vol": cond_vol, "std_resid": std_resid}
    scalers = {k: [float(v[train].min()), float(v[train].max())] for k, v in raw.items()}
    hmm = fit_hmm_params(f.loc[train, HMM_INPUTS].to_numpy(), m["hmm_states"])
    macro_stats = {c: [float(f.loc[train, c].mean()), float(f.loc[train, c].std())] for c in MACRO_FEATURES}
    macro_range = {c: [float(f.loc[train, c].min()), float(f.loc[train, c].max())] for c in MACRO_FEATURES}
    monitored = {**raw, **{c: f[c].to_numpy() for c in ["rv5"] + MACRO_FEATURES}}
    psi_bins = {}
    for name, v in monitored.items():
        tv = v[train]
        edges = np.unique(np.quantile(tv, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        props = np.histogram(tv, bins=edges)[0] / len(tv)
        psi_bins[name] = {"edges": [float(e) for e in edges], "train_props": props.tolist()}
    return FeatureParams(mu=mu, garch=garch, gjr=gjr,
                         ewma={"lam": 0.94, "seed_var": init_var},
                         scalers=scalers, hmm=hmm, macro_stats=macro_stats, psi_bins=psi_bins,
                         train_range=[str(t0.date()), str(t1.date())], macro_range=macro_range)


def compute_features(close: pd.Series, panel: pd.DataFrame, p: FeatureParams,
                     rv_days: int) -> pd.DataFrame:
    """Full causal feature frame. Row t uses only data available at the close of t."""
    f = _base_frame(close, panel, rv_days)
    eps = (f["log_return"] - p.mu).to_numpy()
    g = p.garch
    s2 = garch_path(eps, g["omega"], g["alpha"], g["beta"], g["init_var"])
    f["eps"] = eps
    f["cond_vol"] = np.sqrt(s2)
    f["std_resid"] = eps / np.clip(f["cond_vol"].to_numpy(), 1e-8, None)
    for name in SCALED_INPUTS:
        lo, hi = p.scalers[name]
        span = hi - lo if hi > lo else 1.0
        f[f"{name}_s"] = (f[name] - lo) / span
    probs = hmm_forward_filter(f[HMM_INPUTS].to_numpy(), p.hmm)
    for i, c in enumerate(REGIME_COLS):
        f[c] = probs[:, i]
    # challengers' next-day variance forecasts, made at the close of t
    f["garch_var_next"] = [garch_next(e, v, g) for e, v in zip(eps, s2)]
    gj = p.gjr
    s2_gjr = garch_path(eps, gj["omega"], gj["alpha"], gj["beta"], gj["init_var"], gj["gamma"])
    f["gjr_var_next"] = [garch_next(e, v, gj) for e, v in zip(eps, s2_gjr)]
    f["ewma_var_next"] = ewma_next(f["log_return"].to_numpy(), p.ewma["lam"], p.ewma["seed_var"])
    return f


MODEL_INPUTS = [f"{n}_s" for n in SCALED_INPUTS] + REGIME_COLS
HAR_INPUTS = [f"{n}_s" for n in SCALED_INPUTS]


def windows_at(f: pd.DataFrame, end_positions: np.ndarray, window: int, cols: list[str]):
    """Stack (X, E) windows ending at the given row positions."""
    Xall = f[cols].to_numpy(np.float32)
    Eall = f["eps"].to_numpy(np.float32)
    idx = end_positions[:, None] + np.arange(-window + 1, 1)[None, :]
    return Xall[idx], Eall[idx]
