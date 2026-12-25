"""The pilot model: GJR-GARCH with VIX, plus a small GRU correction. NumPy only.

Three layers, each usable without the one above it:

  backstop    GARCH(1,1) on returns            needs prices only
  challenger  GJR-GARCH with VIX               needs prices and VIX       (official number in SHADOW)
  champion    challenger x GRU correction      needs the same inputs      (must earn its place)

    base[t+1] = w + a e[t]^2 + g e[t]^2 1(e[t]<0) + d VIX[t]^2/252 + b base[t]
    champion variance[t+1] = base[t+1] * exp(c[t]),   c = mean effect of 5 GRUs on the last 22 days

Chosen by the contest in research/model_selection (rules in PROTOCOL.md). Row t of
every array is the forecast for day t+1 and uses nothing after the close of day t.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .numpy_model import _sigmoid, load_weights

INPUTS = ["std_resid", "log_vix2", "log_rv5", "log_rv22", "log_base"]
WINDOW = 22


def recursion(drive: np.ndarray, beta: float, s0: float) -> np.ndarray:
    """s[0] = s0, s[t+1] = drive[t] + beta s[t]; length n + 1."""
    return np.r_[s0, lfilter([1.0], [1.0, -beta], drive, zi=[beta * s0])[0]]


def trailing_mean(z: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.r_[np.zeros(k), z])
    return (c[k:] - c[:-k]) / np.minimum(np.arange(1, len(z) + 1), k)


class GRU:
    """torch.nn.GRU (one layer) and the linear head, from the signed weight file."""

    def __init__(self, path: str):
        w = load_weights(path)
        split = lambda k: np.split(w[k].astype(np.float64), 3)       # reset, update, new
        self.wi, self.wh = split("gru.weight_ih_l0"), split("gru.weight_hh_l0")
        self.bi, self.bh = split("gru.bias_ih_l0"), split("gru.bias_hh_l0")
        self.head = (w["out.weight"].astype(np.float64), w["out.bias"].astype(np.float64))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.zeros((len(x), self.wh[0].shape[0]))
        for t in range(x.shape[1]):
            i = [x[:, t] @ w.T + b for w, b in zip(self.wi, self.bi)]
            r = _sigmoid(i[0] + h @ self.wh[0].T + self.bh[0])
            z = _sigmoid(i[1] + h @ self.wh[1].T + self.bh[1])
            n = np.tanh(i[2] + r * (h @ self.wh[2].T + self.bh[2]))
            h = (1 - z) * n + z * h
        return (h @ self.head[0].T + self.head[1])[:, 0]


def statistical_paths(p: dict, ret: np.ndarray, vix: np.ndarray) -> dict:
    """Variance forecasts for the next day from the two formula models."""
    e = ret - p["mu"]
    x = vix ** 2 / 252.0
    g, b = p["garch11"], p["gjr_vix"]
    garch = recursion(g["omega"] + g["alpha"] * e ** 2, g["beta"], p["init_var"])
    base = recursion(b["omega"] + b["alpha"] * e ** 2 + b["gamma"] * e ** 2 * (e < 0) + b["delta"] * x,
                     b["beta"], p["init_var"])
    return {"e": e, "x": x, "garch": garch, "base": base}


def raw_inputs(paths: dict) -> np.ndarray:
    e, x, s = paths["e"], paths["x"], paths["base"]
    return np.stack([e / np.sqrt(s[:-1]), np.log(x), np.log(trailing_mean(e ** 2, 5) + .01),
                     np.log(trailing_mean(e ** 2, 22) + .01), np.log(s[1:])], axis=1)


class HybridModel:
    def __init__(self, bundle_dir: str, seeds: list[int]):
        with open(os.path.join(bundle_dir, "hybrid.json")) as fh:
            self.p = json.load(fh)
        self.nets = [GRU(os.path.join(bundle_dir, f"correction_seed{s}.pt")) for s in seeds]

    @property
    def mu(self) -> float:
        return self.p["mu"]

    def scaled_inputs(self, paths: dict) -> np.ndarray:
        return (raw_inputs(paths) - np.asarray(self.p["input_mean"])) / np.asarray(self.p["input_std"])

    def forecast(self, f: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
        paths = statistical_paths(self.p, f["log_return"].to_numpy(), f["vix"].to_numpy())
        F = self.scaled_inputs(paths)
        X = F[np.asarray(positions)[:, None] + np.arange(-WINDOW + 1, 1)[None, :]]
        logs = np.stack([net(X) for net in self.nets])
        base = paths["base"][1:][positions]
        sig = np.exp(0.5 * logs) * np.sqrt(base)
        champ = sig.mean(axis=0)
        t = self.p["sigma_scale"]
        return pd.DataFrame({"champion_sigma": champ * t["champion"], "champion_seed_cv": sig.std(axis=0) / champ,
                             "correction": champ / np.sqrt(base), "challenger_sigma": np.sqrt(base) * t["gjr_vix"],
                             "backstop_sigma": np.sqrt(paths["garch"][1:][positions]) * t["garch11"]},
                            index=f.index[positions])

    def domain_checks(self, f: pd.DataFrame, pos: int, correction: float, band: tuple[float, float]) -> list[dict]:
        """Is today unlike anything in training? `vix_*` failures also stop the GJR-VIX formula."""
        out = []
        lo, hi = self.p["vix_range"]
        v = float(f["vix"].iloc[pos])
        ok = 0.8 * lo <= v <= 1.25 * hi
        out.append({"name": "vix_in_training_range", "status": "PASS" if ok else "FAIL",
                    "detail": f"VIX {v:.2f}, allowed [{0.8 * lo:.1f}, {1.25 * hi:.1f}]"})
        F = self.scaled_inputs(statistical_paths(self.p, f["log_return"].to_numpy(), f["vix"].to_numpy()))
        win = F[pos - WINDOW + 1: pos + 1]
        for k, name in enumerate(INPUTS):
            a, b = self.p["input_range"][k]
            z = (win[:, k] - a) / (b - a)
            ok = bool(z.min() >= band[0] and z.max() <= band[1])
            out.append({"name": f"{name}_in_training_range", "status": "PASS" if ok else "FAIL",
                        "detail": f"scaled range in window [{z.min():.2f}, {z.max():.2f}], allowed [{band[0]}, {band[1]}]"})
        a, b = self.p["correction_range"]
        ok = 0.8 * a <= correction <= 1.25 * b
        out.append({"name": "correction_in_training_range", "status": "PASS" if ok else "FAIL",
                    "detail": f"neural correction x{correction:.2f}, allowed [{0.8 * a:.2f}, {1.25 * b:.2f}]"})
        return out
