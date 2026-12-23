"""Serving: one forecast per trading day, with every safeguard applied.

Decision table (status comes from the governance log):
    ACTIVE   -> champion served
    LIMITED  -> the more conservative (lower) VaR of champion and challenger served
    SHADOW   -> challenger served, champion computed and logged
    REVIEW   -> challenger served, champion computed and logged
    BLOCKED / RETIRED -> challenger only
A bundle whose files do not match their registered hashes is not loaded at
all: the service refuses to forecast (HTTP 503) rather than trust any of it.
Any FAIL in the data-quality or out-of-domain checks also sends the request
to the challenger, whatever the status. The challenger is GARCH(1,1), whose
parameters are part of the same signed bundle.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from src.har_cell import HARGarchGRUModel
from src.multitask_model import RegimeAwareMultiTaskGARCHGRU

from . import __version__
from .audit import HashChainLog
from .config import Config
from .features import (HAR_INPUTS, MODEL_INPUTS, REGIME_COLS, REGIME_NAMES, SCALED_INPUTS, FeatureParams,
                       compute_features, windows_at)
from .pit import MACRO_FEATURES, build_macro_panel, load_prices
from .quality import check_inputs
from .registry import IntegrityError, Registry
from .risk import risk_numbers


class ForecastEngine:
    def __init__(self, cfg: Config, model_id: str | None = None, registry: Registry | None = None):
        self.cfg = cfg
        gov = cfg["governance"]
        self.registry = registry or Registry(cfg.resolve(gov["registry_dir"]), cfg.resolve(gov["logs_dir"]))
        self.pred_log = HashChainLog(os.path.join(cfg.resolve(gov["logs_dir"]), "predictions.jsonl"))
        self.model_id = model_id or self.registry.serving_model() or self.registry.latest_model()
        if self.model_id is None:
            raise RuntimeError("no model registered; run `volengine train` first")
        self.integrity_error = None
        try:
            self.manifest = self.registry.verify(self.model_id)
        except IntegrityError as exc:          # a tampered bundle is never loaded
            self.integrity_error = str(exc)
            self.manifest = {"model_id": self.model_id, "bundle_hash": None}
            self.champions, self.hars = [], []
            return
        d = self.registry.bundle_dir(self.model_id)
        with open(os.path.join(d, "feature_params.json")) as fh:
            self.params = FeatureParams.from_dict(json.load(fh))
        with open(os.path.join(d, "tails.json")) as fh:
            self.tails = json.load(fh)
        with open(os.path.join(d, "model_config.json")) as fh:
            self.mcfg = json.load(fh)
        m = self.mcfg["model"]
        self.champions, self.hars = [], []
        for s in self.manifest["seeds"]:
            c = RegimeAwareMultiTaskGARCHGRU(input_size=len(MODEL_INPUTS), hidden_size=m["hidden_size"],
                                             dropout=m["dropout"], num_layers=m["num_layers"])
            c.load_state_dict(torch.load(os.path.join(d, f"champion_seed{s}.pt"), weights_only=True))
            self.champions.append(c.eval())
            h = HARGarchGRUModel(input_size=len(HAR_INPUTS), hidden_size=m["hidden_size"], dropout=m["dropout"])
            h.load_state_dict(torch.load(os.path.join(d, f"har_seed{s}.pt"), weights_only=True))
            self.hars.append(h.eval())

    # ------------------------------------------------------------------ helpers
    def status(self) -> str:
        if self.integrity_error:
            return "BLOCKED"
        return self.registry.status(self.model_id)

    def features(self, asof: str | pd.Timestamp | None = None) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        close = load_prices(self.cfg, asof)
        panel = build_macro_panel(self.cfg, close.index, asof)
        f = compute_features(close, panel, self.params, self.mcfg["model"]["realized_vol_days"])
        return close, panel, f

    def _ood_checks(self, f: pd.DataFrame, pos: int) -> list[dict]:
        s = self.cfg["serving"]
        w = self.mcfg["model"]["window"]
        lo, hi = s["ood_scaled_band"]
        out = []
        win = f.iloc[pos - w + 1: pos + 1]
        for name in SCALED_INPUTS:
            v = win[f"{name}_s"]
            bad = bool(((v < lo) | (v > hi)).any())
            out.append({"name": f"{name}_in_training_range", "status": "FAIL" if bad else "PASS",
                        "detail": f"scaled range in window [{v.min():.2f}, {v.max():.2f}], allowed [{lo}, {hi}]"})
        for c in MACRO_FEATURES:
            mu, sd = self.params.macro_stats[c]
            z = (f[c].iloc[pos] - mu) / (sd if sd > 0 else 1.0)
            bad = abs(z) > s["ood_macro_z"]
            out.append({"name": f"{c}_z", "status": "FAIL" if bad else "PASS",
                        "detail": f"z-score vs training {z:.2f} (limit {s['ood_macro_z']})"})
        return out

    def _champion(self, X: np.ndarray, E: np.ndarray) -> dict:
        xs, es = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(E))
        vols, probs = [], []
        with torch.no_grad():
            for mdl in self.champions:
                v, logits = mdl(xs, es)
                vols.append(v.numpy())
                probs.append(torch.softmax(logits, dim=-1).numpy())
            har = np.stack([h(xs[..., :len(HAR_INPUTS)], es).numpy() for h in self.hars]).mean(axis=0)
        vols = np.stack(vols)
        return {"sigma": vols.mean(axis=0), "seed_sigmas": vols, "regime_head": np.stack(probs).mean(axis=0),
                "har_sigma": har}

    # ------------------------------------------------------------------ batch
    def forecast_frame(self, f: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
        """Champion and challenger numbers for many as-of rows (no decisions)."""
        w = self.mcfg["model"]["window"]
        X, E = windows_at(f, positions, w, MODEL_INPUTS)
        out = pd.DataFrame(index=f.index[positions])
        mu = self.params.mu
        levels = self.mcfg["risk"]["var_levels"]
        if self.champions:
            ch = self._champion(X, E)
            out["champion_sigma"] = ch["sigma"]
            out["champion_seed_cv"] = ch["seed_sigmas"].std(axis=0) / np.clip(ch["sigma"], 1e-8, None)
            out["har_sigma"] = ch["har_sigma"]
            for k, v in risk_numbers(mu, ch["sigma"], self.tails["champion"], levels).items():
                out[f"champion_{k}"] = v
        g = np.sqrt(f["garch_var_next"].to_numpy()[positions])
        out["challenger_sigma"] = g
        for k, v in risk_numbers(mu, g, self.tails["garch11"], levels).items():
            out[f"challenger_{k}"] = v
        for c in REGIME_COLS:
            out[c] = f[c].to_numpy()[positions]
        return out

    # ------------------------------------------------------------------ single forecast
    def forecast(self, asof: str | pd.Timestamp | None = None, portfolio_value: float | None = None,
                 log: bool = True) -> dict:
        if self.integrity_error:
            raise IntegrityError(f"refusing to forecast: {self.integrity_error}")
        close, panel, f = self.features(asof)
        asof_ts = close.index[-1]
        quality = check_inputs(self.cfg, close, panel, asof_ts)
        pos = len(f) - 1
        if f.index[pos] != asof_ts:
            quality.add("features_current", False, f"feature frame ends {f.index[pos].date()}")
        ood = self._ood_checks(f, pos)
        status = self.status()
        row = self.forecast_frame(f, np.array([pos])).iloc[0]

        reasons = [f"data: {x}" for x in quality.failures()]
        reasons += [f"out of domain: {o['name']} ({o['detail']})" for o in ood if o["status"] == "FAIL"]
        cv = float(row.get("champion_seed_cv", np.nan))
        if np.isfinite(cv) and cv > self.cfg["serving"]["seed_disagreement_cv"]:
            reasons.append(f"ensemble disagreement: spread/mean {cv:.2f}")

        champion_ok = bool(self.champions) and not reasons
        if status == "ACTIVE" and champion_ok:
            served, policy = "champion", "ACTIVE: champion"
        elif status == "LIMITED" and champion_ok:
            served = "champion" if row["champion_var_99"] <= row["challenger_var_99"] else "challenger"
            policy = "LIMITED: more conservative of champion and challenger"
        else:
            served = "challenger"
            policy = f"{status}: challenger served" + ("" if champion_ok else " (champion failed checks)")

        pick = (lambda k: float(row[f"{served}_{k}"]))
        levels = self.mcfg["risk"]["var_levels"]
        risk_keys = [f"var_{int(round((1 - a) * 100))}" for a in levels] + ["es_975"]
        result = {
            "asof": str(asof_ts.date()),
            "target": "next trading day",
            "model_id": self.model_id,
            "bundle_hash": self.manifest.get("bundle_hash"),
            "engine_version": __version__,
            "status": status,
            "served_model": "regime_aware_multitask_ensemble" if served == "champion" else "garch11_challenger",
            "policy": policy,
            "fallback_reasons": reasons,
            "sigma_pct": pick("sigma"),
            "risk_pct": {k: pick(k) for k in risk_keys},
            "regime": {n: float(row[c]) for n, c in zip(REGIME_NAMES, REGIME_COLS)},
            "champion": ({"sigma_pct": float(row["champion_sigma"]), "seed_cv": cv,
                          "var_95_pct": float(row["champion_var_95"]), "var_99_pct": float(row["champion_var_99"])}
                         if self.champions else None),
            "challenger": {"sigma_pct": float(row["challenger_sigma"]),
                           "var_95_pct": float(row["challenger_var_95"]),
                           "var_99_pct": float(row["challenger_var_99"])},
            "data_quality": quality.to_dict(),
            "out_of_domain": ood,
        }
        if portfolio_value:
            result["risk_money"] = {k: round(-v / 100.0 * portfolio_value, 2) for k, v in result["risk_pct"].items()}
            result["portfolio_value"] = portfolio_value
        if log:
            rec = self.pred_log.append("prediction", result)
            result["log_seq"], result["log_hash"] = rec["seq"], rec["hash"]
        return result
