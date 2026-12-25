"""Serving: one forecast per trading day, with every safeguard applied.

Decision table (status comes from the governance log):
    ACTIVE   -> champion served
    LIMITED  -> the more conservative (lower) VaR of champion and challenger served
    SHADOW   -> challenger served, champion computed and logged
    REVIEW   -> challenger served, champion computed and logged
    BLOCKED / RETIRED -> challenger only
For the pilot bundle (kind hybrid_v2) the champion is GJR-GARCH with VIX times a
neural correction and the challenger is the formula without the correction. If the
VIX itself is missing, stale or out of range, both are unsafe and the backstop,
GARCH(1,1) on prices alone, is served in every status.

A bundle whose files do not match their registered hashes is not loaded at
all: the service refuses to forecast (HTTP 503) rather than trust any of it.
Any FAIL in the data-quality or out-of-domain checks also sends the request
to the challenger, whatever the status. In the first bundle (regime_v1) the
challenger is GARCH(1,1). All parameters are part of the same signed bundle.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import __version__
from .audit import HashChainLog
from .config import Config
from .features import (HAR_INPUTS, MODEL_INPUTS, REGIME_COLS, REGIME_NAMES, SCALED_INPUTS, FeatureParams,
                       compute_features, windows_at)
from .hybrid import HybridModel
from .numpy_model import HARModel, RegimeModel
from .pit import MACRO_FEATURES, build_macro_panel, load_prices
from .quality import check_inputs
from .registry import IntegrityError, Registry
from .risk import risk_numbers

SERVED_NAMES = {
    "regime_v1": {"champion": "regime_aware_multitask_ensemble", "challenger": "garch11_challenger"},
    "hybrid_v2": {"champion": "gjr_vix_neural", "challenger": "gjr_vix", "backstop": "garch11"},
}
TAIL_KEYS = {"regime_v1": {"champion": "champion", "challenger": "garch11"},
             "hybrid_v2": {"champion": "champion", "challenger": "gjr_vix", "backstop": "garch11"}}
# the pilot model reads prices and VIX; problems in the other series only affect the regime display
UNUSED_BY_HYBRID = ("credit_spread", "term_spread", "fed_funds", "cpi_yoy")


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
            self.champions, self.hars, self.hybrid, self.kind = [], [], None, None
            return
        d = self.registry.bundle_dir(self.model_id)
        with open(os.path.join(d, "feature_params.json")) as fh:
            self.params = FeatureParams.from_dict(json.load(fh))
        with open(os.path.join(d, "tails.json")) as fh:
            self.tails = json.load(fh)
        with open(os.path.join(d, "model_config.json")) as fh:
            self.mcfg = json.load(fh)
        seeds = self.manifest["seeds"]
        self.kind = self.manifest.get("kind", "regime_v1")
        self.hybrid = None
        if self.kind == "hybrid_v2":
            self.hybrid, self.champions, self.hars = HybridModel(d, seeds), [], []
            return
        self.champions = [RegimeModel(os.path.join(d, f"champion_seed{s}.pt")) for s in seeds]
        self.hars = [HARModel(os.path.join(d, f"har_seed{s}.pt")) for s in seeds]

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
        if self.hybrid:
            corr = float(self.hybrid.forecast(f, np.array([pos]))["correction"].iloc[0])
            return self.hybrid.domain_checks(f, pos, corr, tuple(s["ood_scaled_band"]))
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
        vols, probs = [], []
        for mdl in self.champions:
            v, p = mdl(X, E)
            vols.append(v)
            probs.append(p)
        har = np.stack([h(X[..., :len(HAR_INPUTS)], E) for h in self.hars]).mean(axis=0)
        vols = np.stack(vols)
        return {"sigma": vols.mean(axis=0), "seed_sigmas": vols, "regime_head": np.stack(probs).mean(axis=0),
                "har_sigma": har}

    # ------------------------------------------------------------------ batch
    def forecast_frame(self, f: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
        """Champion and challenger numbers for many as-of rows (no decisions)."""
        if self.hybrid:
            out = self.hybrid.forecast(f, positions)
            for who, tail in TAIL_KEYS[self.kind].items():
                for k, v in risk_numbers(self.hybrid.mu, out[f"{who}_sigma"].to_numpy(), self.tails[tail],
                                         self.mcfg["risk"]["var_levels"]).items():
                    out[f"{who}_{k}"] = v
            for c in REGIME_COLS:
                out[c] = f[c].to_numpy()[positions]
            return out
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

    @staticmethod
    def _numbers(row, who: str) -> dict:
        return {f"{k}_pct": float(row[f"{who}_{k}"]) for k in ("sigma", "var_95", "var_99", "var_975", "es_975")}

    # ------------------------------------------------------------------ decision
    def reasons(self, quality, ood: list[dict], cv: float) -> tuple[list[str], bool]:
        """Why the champion may not be served, and whether the VIX can be trusted."""
        fails = [c for c in quality.checks if c.status == "FAIL"]
        if self.hybrid:
            fails = [c for c in fails if not c.name.startswith(UNUSED_BY_HYBRID)]
        bad = [o for o in ood if o["status"] == "FAIL"]
        vix_ok = not any(n.startswith("vix_") for n in [c.name for c in fails] + [o["name"] for o in bad])
        out = [f"data: {c.name}: {c.detail}" for c in fails]
        out += [f"out of domain: {o['name']} ({o['detail']})" for o in bad]
        if np.isfinite(cv) and cv > self.cfg["serving"]["seed_disagreement_cv"]:
            out.append(f"ensemble disagreement: spread/mean {cv:.2f}")
        return out, vix_ok

    def choose(self, status: str, row, champion_ok: bool, vix_ok: bool) -> tuple[str, str]:
        if self.hybrid and not vix_ok:
            return "backstop", f"{status}: VIX unusable, GARCH(1,1) on prices served"
        if status == "ACTIVE" and champion_ok:
            return "champion", "ACTIVE: champion"
        if status == "LIMITED" and champion_ok:
            served = "champion" if row["champion_var_99"] <= row["challenger_var_99"] else "challenger"
            return served, "LIMITED: more conservative of champion and challenger"
        return "challenger", f"{status}: challenger served" + ("" if champion_ok else " (champion failed checks)")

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

        cv = float(row.get("champion_seed_cv", np.nan))
        reasons, vix_ok = self.reasons(quality, ood, cv)
        champion_ok = bool(self.champions or self.hybrid) and not reasons
        served, policy = self.choose(status, row, champion_ok, vix_ok)

        pick = (lambda k: float(row[f"{served}_{k}"]))
        levels = self.mcfg["risk"]["var_levels"]
        risk_keys = [f"var_{int(round((1 - a) * 100))}" for a in levels] + ["var_975", "es_975"]
        result = {
            "asof": str(asof_ts.date()),
            "target": "next trading day",
            "model_id": self.model_id,
            "bundle_hash": self.manifest.get("bundle_hash"),
            "engine_version": __version__,
            "status": status,
            "served_model": SERVED_NAMES[self.kind][served],
            "policy": policy,
            "fallback_reasons": reasons,
            "sigma_pct": pick("sigma"),
            "risk_pct": {k: pick(k) for k in risk_keys},
            "regime": {n: float(row[c]) for n, c in zip(REGIME_NAMES, REGIME_COLS)},
            "champion": self._numbers(row, "champion") | {"seed_cv": cv} if self.champions or self.hybrid else None,
            "challenger": self._numbers(row, "challenger"),
            "data_quality": quality.to_dict(),
            "out_of_domain": ood,
        }
        if self.hybrid:
            result["backstop"] = self._numbers(row, "backstop")
            result["neural_correction"] = float(row["correction"])
        if portfolio_value:
            result["risk_money"] = {k: round(-v / 100.0 * portfolio_value, 2) for k, v in result["risk_pct"].items()}
            result["portfolio_value"] = portfolio_value
        if log:
            rec = self.pred_log.append("prediction", result)
            result["log_seq"], result["log_hash"] = rec["seq"], rec["hash"]
        return result
