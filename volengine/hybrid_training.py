"""Trains the pilot bundle with exactly the recipe that was tested in the contest.

The fitting functions are imported from research/model_selection, not copied, so
the production model cannot drift from the one whose results are reported.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import torch

from . import __version__
from .audit import code_version, file_sha256
from .config import Config
from .features import compute_features, fit_feature_params
from .hybrid import INPUTS, WINDOW, raw_inputs, statistical_paths
from .pit import build_macro_panel, load_prices
from .registry import Registry
from .risk import calibrate_tail

RESEARCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "model_selection")
REPORTED = ("selection", "confirmation", "reused_test")


def contest_verdict(res: dict, model: str) -> dict:
    """The gates of PROTOCOL.md, applied to every reported period (not only the one used to choose).
    The ES test is not a gate there; its results are reported beside the verdict."""
    reasons = []
    for period in REPORTED:
        m = res["periods"][period][model]
        if m["kup99"] < 0.05 or m["kup975"] < 0.05:
            reasons.append(f"{period}: coverage test failed")
        if m["max99_250"] > 12 or m["max975_250"] > 30:
            reasons.append(f"{period}: above the desk-level limits")
        if m["FZ0"] >= res["periods"][period]["garch"]["FZ0"]:
            reasons.append(f"{period}: no better than GARCH(1,1)")
    return {"passed": not reasons, "reasons": reasons}


def train_hybrid_bundle(cfg: Config, owner: str, model_id: str | None = None, log=print) -> dict:
    sys.path.insert(0, RESEARCH)
    from contest import fit
    from neural import train

    t0 = datetime.now(timezone.utc)
    close = load_prices(cfg)
    panel = build_macro_panel(cfg, close.index)
    regimes = fit_feature_params(cfg, close, panel)          # the regime display and drift bins only
    f = compute_features(close, panel, regimes, cfg["model"]["realized_vol_days"])
    ret, vix = f["log_return"].to_numpy(), f["vix"].to_numpy()
    mu = float(ret.mean())
    e, x = ret - mu, vix ** 2 / 252.0
    h0 = float(np.mean(e[:250] ** 2))
    sg = lambda v: float(1 / (1 + np.exp(-v)))
    a, b = fit("garch", e, x, None), fit("gjr_vix", e, x, None)
    p = {"mu": mu, "init_var": h0,
         "garch11": {"omega": float(np.exp(a[0])), "alpha": sg(a[1]) * (1 - sg(a[2])), "beta": sg(a[2])},
         "gjr_vix": {"omega": float(np.exp(b[0])), "alpha": float(np.exp(b[1])), "gamma": float(np.exp(b[2])),
                     "beta": sg(b[3]), "delta": float(np.exp(b[4]))}}
    paths = statistical_paths(p, ret, vix)
    F = raw_inputs(paths)
    m, sd = F.mean(0), F.std(0)
    Z = (F - m) / sd
    ends = np.arange(WINDOW - 1, len(e) - 1)
    X = torch.from_numpy(np.stack([Z[j - WINDOW + 1: j + 1] for j in ends]).astype(np.float32))
    base = torch.tensor(np.log(paths["base"][ends + 1]), dtype=torch.float32)
    y = torch.tensor(e[ends + 1], dtype=torch.float32)
    seeds = cfg["model"]["seeds"]
    nets = [train(X, base, y, s) for s in seeds]
    log(f"trained on {len(y)} days, {f.index[0].date()} to {f.index[-1].date()}")
    with torch.no_grad():
        champ = np.stack([torch.exp(0.5 * (base + n(X))).numpy() for n in nets]).mean(0)
    corr = champ / np.sqrt(paths["base"][ends + 1])
    resid = {"champion": e[ends + 1] / champ, "gjr_vix": e[25:] / np.sqrt(paths["base"][25:-1]),
             "garch11": e[25:] / np.sqrt(paths["garch"][25:-1])}
    scale = {k: float(z.std()) for k, z in resid.items()}
    tails = {k: calibrate_tail(z / scale[k], cfg["risk"]["var_levels"], cfg["risk"]["es_level"]) for k, z in resid.items()}
    p |= {"inputs": INPUTS, "input_mean": m.tolist(), "input_std": sd.tolist(),
          "input_range": [[float(z.min()), float(z.max())] for z in Z.T],
          "correction_range": [float(corr.min()), float(corr.max())],
          "vix_range": [float(vix.min()), float(vix.max())], "sigma_scale": scale}

    with open(os.path.join(RESEARCH, "results.json")) as fh:
        res = json.load(fh)
    verdict = contest_verdict(res, "gru_hybrid")
    official = contest_verdict(res, "gjr_vix")
    log(f"contest gates: champion {verdict}, official formula {official}")
    model_id = model_id or f"vol-{t0:%Y%m%d}-v2"
    with tempfile.TemporaryDirectory() as stage:
        for name, obj in (("hybrid.json", p), ("tails.json", tails), ("feature_params.json", regimes.to_dict()),
                          ("evaluation.json", res), ("model_config.json", {"model": cfg["model"], "risk": cfg["risk"]})):
            with open(os.path.join(stage, name), "w") as fh:
                json.dump(obj, fh, indent=1)
        shutil.copy(os.path.join(RESEARCH, "PROTOCOL.md"), stage)
        for s, n in zip(seeds, nets):
            torch.save({k: v.detach().clone() for k, v in n.state_dict().items()}, os.path.join(stage, f"correction_seed{s}.pt"))
        files = [cfg.resolve(cfg["data"]["prices_csv"])] + [
            os.path.join(cfg.resolve(cfg["data"]["macro_dir"]), f"{sid}.csv") for sid in cfg["data"]["macro_series"]]
        meta = {"kind": "hybrid_v2", "engine_version": __version__, "code_version": code_version(),
                "config_fingerprint": cfg.fingerprint(), "seeds": seeds,
                "data": {"files": {os.path.basename(q): file_sha256(q) for q in files},
                         "first_date": str(f.index[0].date()), "last_date": str(f.index[-1].date()), "n_prices": len(close)},
                "validation": verdict, "official_model_validation": official,
                "headline": {"scores": {q: {k: round(v["FZ0"], 4) for k, v in res["periods"][q].items()} for q in REPORTED}},
                "training_seconds": round((datetime.now(timezone.utc) - t0).total_seconds(), 1)}
        reg = Registry(cfg.resolve(cfg["governance"]["registry_dir"]), cfg.resolve(cfg["governance"]["logs_dir"]))
        man = reg.register(model_id, stage, owner, meta)
    log(f"registered {model_id} as SHADOW, bundle hash {man['bundle_hash'][:12]}")
    return man
