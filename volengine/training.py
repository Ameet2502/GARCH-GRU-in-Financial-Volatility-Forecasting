"""Reproducible training of a full model bundle.

Champion  : Regime-Aware Multi-Task HAR-GARCH-GRU, 5-seed ensemble (mean).
Benchmark : HAR-GARCH-GRU, 5-seed ensemble.
Challenger: GARCH(1,1) (deterministic fallback), plus GJR-GARCH and EWMA.

Model choice and early stopping use the validation period only. The test
period is evaluated once, after everything is frozen, for the validation
report.
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import random
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.har_cell import HARGarchGRUModel
from src.multitask_model import RegimeAwareMultiTaskGARCHGRU, multitask_loss

from . import __version__
from .audit import file_sha256
from .config import PROJECT_ROOT, Config
from .features import (HAR_INPUTS, MODEL_INPUTS, REGIME_COLS, compute_features,
                       fit_feature_params, windows_at)
from .pit import build_macro_panel, load_prices
from .registry import Registry
from .risk import accuracy, calibrate_tail, coverage_tests, diebold_mariano, es_exceedance_test

torch.set_num_threads(max(1, os.cpu_count() or 1))


def set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def code_version() -> str:
    h = hashlib.sha256()
    for pattern in ("src/*.py", "volengine/*.py"):
        for p in sorted(glob.glob(os.path.join(PROJECT_ROOT, pattern))):
            h.update(os.path.basename(p).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


# ------------------------------------------------------------------ datasets
def build_dataset(cfg: Config, f: pd.DataFrame) -> dict:
    """Windows ending at day t, labelled with the 5-day realized vol of day t+h.
    Splits are by TARGET date."""
    m = cfg["model"]
    w, h = m["window"], m["horizon"]
    n = len(f)
    ends = np.arange(w - 1, n - h)
    tgt = ends + h
    dates_t = f.index[tgt]
    out = {"ends": ends, "targets": tgt, "target_dates": dates_t, "end_dates": f.index[ends]}
    out["X6"], out["E"] = windows_at(f, ends, w, MODEL_INPUTS)
    out["X3"], _ = windows_at(f, ends, w, HAR_INPUTS)
    out["y"] = f["rv5"].to_numpy(np.float32)[tgt]
    out["R"] = f[REGIME_COLS].to_numpy(np.float32)[tgt]
    out["ret_next"] = f["log_return"].to_numpy()[tgt]
    for name in ("garch", "gjr", "ewma"):
        out[f"{name}_sigma"] = np.sqrt(f[f"{name}_var_next"].to_numpy()[ends])
    for split, (a, b) in cfg["splits"].items():
        out[f"mask_{split}"] = np.asarray((dates_t >= pd.Timestamp(a)) & (dates_t <= pd.Timestamp(b)))
    return out


def _subset(ds: dict, mask: np.ndarray, keys: list[str]) -> list[torch.Tensor]:
    return [torch.from_numpy(np.ascontiguousarray(ds[k][mask])) for k in keys]


def train_champion_seed(cfg: Config, ds: dict, seed: int) -> nn.Module:
    m = cfg["model"]
    g = set_seed(seed)
    model = RegimeAwareMultiTaskGARCHGRU(input_size=len(MODEL_INPUTS), hidden_size=m["hidden_size"],
                                         dropout=m["dropout"], num_layers=m["num_layers"])
    Xtr, Etr, Rtr, ytr = _subset(ds, ds["mask_train"], ["X6", "E", "R", "y"])
    Xv, Ev, Rv, yv = _subset(ds, ds["mask_validation"], ["X6", "E", "R", "y"])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, Etr, Rtr, ytr),
                                         batch_size=m["batch_size"], shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    best, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(m["max_epochs"]):
        model.train()
        for xb, eb, rb, yb in loader:
            opt.zero_grad()
            vol, logits = model(xb, eb)
            loss, _ = multitask_loss(vol, yb, logits, rb, lambda_aux=m["lambda_aux"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vol, logits = model(Xv, Ev)
            _, parts = multitask_loss(vol, yv, logits, Rv, lambda_aux=m["lambda_aux"])
        if parts["mse"] < best - 1e-7:
            best, best_state, bad = parts["mse"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= m["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def train_har_seed(cfg: Config, ds: dict, seed: int) -> nn.Module:
    m = cfg["model"]
    g = set_seed(seed)
    model = HARGarchGRUModel(input_size=len(HAR_INPUTS), hidden_size=m["hidden_size"], dropout=m["dropout"])
    Xtr, Etr, ytr = _subset(ds, ds["mask_train"], ["X3", "E", "y"])
    Xv, Ev, yv = _subset(ds, ds["mask_validation"], ["X3", "E", "y"])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, Etr, ytr),
                                         batch_size=m["batch_size"], shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    mse = nn.MSELoss()
    best, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(m["max_epochs"]):
        model.train()
        for xb, eb, yb in loader:
            opt.zero_grad()
            loss = mse(model(xb, eb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = mse(model(Xv, Ev), yv).item()
        if v < best - 1e-7:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= m["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def predict_champion(models: list[nn.Module], X: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (ensemble mean vol, per-seed vols [S, N], mean regime probs [N, 3])."""
    xs, es = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(E))
    vols, probs = [], []
    with torch.no_grad():
        for mdl in models:
            v, logits = mdl(xs, es)
            vols.append(v.numpy())
            probs.append(torch.softmax(logits, dim=-1).numpy())
    vols = np.stack(vols)
    return vols.mean(axis=0), vols, np.stack(probs).mean(axis=0)


def predict_har(models: list[nn.Module], X: np.ndarray, E: np.ndarray) -> np.ndarray:
    xs, es = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(E))
    with torch.no_grad():
        return np.stack([mdl(xs, es).numpy() for mdl in models]).mean(axis=0)


# ------------------------------------------------------------------ evaluation
def evaluate(cfg: Config, ds: dict, sigmas: dict, mu: float) -> dict:
    """Accuracy on validation and test, tail calibration on train, and the
    VaR/ES backtests on test."""
    risk = cfg["risk"]
    out = {"accuracy": {}, "tails": {}, "backtest_test": {}, "diebold_mariano_test": {}}
    # stress window for ES: the most volatile 250 consecutive training days
    tr_idx = np.where(ds["mask_train"])[0]
    roll = pd.Series(ds["y"][tr_idx]).rolling(250).mean()
    end = int(roll.idxmax())
    stress_idx = tr_idx[end - 249:end + 1]
    out["stress_window"] = [str(ds["target_dates"][stress_idx[0]].date()),
                            str(ds["target_dates"][stress_idx[-1]].date())]
    for name, sig in sigmas.items():
        z_train = (ds["ret_next"][ds["mask_train"]] - mu) / np.clip(sig[ds["mask_train"]], 1e-8, None)
        z_stress = (ds["ret_next"][stress_idx] - mu) / np.clip(sig[stress_idx], 1e-8, None)
        tail = calibrate_tail(z_train, risk["var_levels"], risk["es_level"], z_stress=z_stress)
        out["tails"][name] = tail
        out["accuracy"][name] = {s: accuracy(sig[ds[f"mask_{s}"]], ds["y"][ds[f"mask_{s}"]])
                                 for s in ("train", "validation", "test")}
        mt = ds["mask_test"]
        r = ds["ret_next"][mt]
        bt = {}
        for a in risk["var_levels"]:
            var_t = mu + tail["var_q"][str(a)] * sig[mt]
            bt[f"var_{int(round((1 - a) * 100))}"] = coverage_tests(r < var_t, a).to_dict()
        var975 = mu + tail["es_q"] * sig[mt]
        es_t = mu + tail["es_mult"] * sig[mt]
        bt["es_975"] = es_exceedance_test(r, var975, es_t, sig[mt])
        bt["es_975_full_sample_only"] = es_exceedance_test(       # disclosed: the unstressed variant
            r, mu + tail["es_q_full"] * sig[mt], mu + tail["es_mult_full"] * sig[mt], sig[mt])
        out["backtest_test"][name] = bt
    mt = ds["mask_test"]
    y = ds["y"][mt]
    for name in sigmas:
        if name != "garch11":
            out["diebold_mariano_test"][f"{name}_vs_garch11"] = diebold_mariano(
                (sigmas[name][mt] - y) ** 2, (sigmas["garch11"][mt] - y) ** 2)
    return out


def validation_verdict(ev: dict) -> dict:
    """Pass rules for the champion on the untouched test period."""
    champ = ev["backtest_test"]["champion"]
    acc = ev["accuracy"]
    reasons = []
    for lvl in ("var_95", "var_99"):
        if not champ[lvl]["passed"]:
            reasons.append(f"{lvl} coverage tests failed")
        if champ[lvl]["basel_zone"] == "RED":
            reasons.append(f"{lvl} in the Basel red zone")
    if not champ["es_975"]["passed"]:
        reasons.append("ES 97.5% exceedance test failed")
    if acc["champion"]["test"]["mse"] > acc["garch11"]["test"]["mse"]:
        reasons.append("champion test MSE worse than GARCH(1,1)")
    return {"passed": not reasons, "reasons": reasons}


# ------------------------------------------------------------------ main entry
def train_bundle(cfg: Config, owner: str, model_id: str | None = None, log=print) -> dict:
    t0 = datetime.now(timezone.utc)
    close = load_prices(cfg)
    panel = build_macro_panel(cfg, close.index)
    log(f"data: {len(close)} prices {close.index[0].date()} to {close.index[-1].date()}")
    params = fit_feature_params(cfg, close, panel)
    f = compute_features(close, panel, params, cfg["model"]["realized_vol_days"])
    ds = build_dataset(cfg, f)
    log(f"windows: train {ds['mask_train'].sum()}, validation {ds['mask_validation'].sum()}, "
        f"test {ds['mask_test'].sum()}")

    seeds = cfg["model"]["seeds"]
    champs, hars = [], []
    for s in seeds:
        champs.append(train_champion_seed(cfg, ds, s))
        log(f"  champion seed {s} trained")
    for s in seeds:
        hars.append(train_har_seed(cfg, ds, s))
        log(f"  HAR benchmark seed {s} trained")

    champ_sig, champ_seeds, _ = predict_champion(champs, ds["X6"], ds["E"])
    sigmas = {"champion": champ_sig, "har_benchmark": predict_har(hars, ds["X3"], ds["E"]),
              "garch11": ds["garch_sigma"], "gjr_garch": ds["gjr_sigma"], "ewma": ds["ewma_sigma"]}
    for k, s in enumerate(seeds):
        sigmas[f"champion_seed{s}"] = champ_seeds[k]
    ev = evaluate(cfg, ds, sigmas, params.mu)
    verdict = validation_verdict(ev)
    log(f"validation verdict: {'PASS' if verdict['passed'] else 'FAIL'} {verdict['reasons']}")

    model_id = model_id or f"vol-{t0.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory() as stage:
        with open(os.path.join(stage, "feature_params.json"), "w") as fh:
            json.dump(params.to_dict(), fh, indent=1)
        for s, mdl in zip(seeds, champs):
            torch.save(mdl.state_dict(), os.path.join(stage, f"champion_seed{s}.pt"))
        for s, mdl in zip(seeds, hars):
            torch.save(mdl.state_dict(), os.path.join(stage, f"har_seed{s}.pt"))
        with open(os.path.join(stage, "tails.json"), "w") as fh:
            json.dump(ev["tails"], fh, indent=1)
        with open(os.path.join(stage, "evaluation.json"), "w") as fh:
            json.dump({k: v for k, v in ev.items() if k != "tails"}, fh, indent=1)
        with open(os.path.join(stage, "model_config.json"), "w") as fh:
            json.dump({"model": cfg["model"], "risk": cfg["risk"], "splits": cfg["splits"]}, fh, indent=1)
        data_files = [cfg.resolve(cfg["data"]["prices_csv"])] + [
            os.path.join(cfg.resolve(cfg["data"]["macro_dir"]), f"{sid}.csv") for sid in cfg["data"]["macro_series"]]
        meta = {
            "engine_version": __version__, "code_version": code_version(), "config_fingerprint": cfg.fingerprint(),
            "data": {"files": {os.path.basename(p): file_sha256(p) for p in data_files},
                     "first_date": str(close.index[0].date()), "last_date": str(close.index[-1].date()),
                     "n_prices": int(len(close))},
            "seeds": seeds, "validation": verdict,
            "headline": {"test_mse": {k: ev["accuracy"][k]["test"]["mse"]
                                      for k in ("champion", "har_benchmark", "garch11", "gjr_garch", "ewma")},
                         "test_var95_breach_rate": ev["backtest_test"]["champion"]["var_95"]["rate"],
                         "test_var99_breach_rate": ev["backtest_test"]["champion"]["var_99"]["rate"]},
            "training_seconds": round((datetime.now(timezone.utc) - t0).total_seconds(), 1),
        }
        reg = Registry(cfg.resolve(cfg["governance"]["registry_dir"]), cfg.resolve(cfg["governance"]["logs_dir"]))
        manifest = reg.register(model_id, stage, owner, meta)
    log(f"registered {model_id} as SHADOW, bundle hash {manifest['bundle_hash'][:12]}")
    return manifest
