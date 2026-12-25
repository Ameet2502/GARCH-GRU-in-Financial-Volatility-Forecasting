"""Scores the contest and applies the decision rule in PROTOCOL.md."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.var2 import christoffersen_independence_test, kupiec_pof_test  # noqa: E402
from volengine.risk import diebold_mariano, es_exceedance_test  # noqa: E402

COLS = ["sigma", "v95", "v99", "v975", "es975"]
ORDER = ["hs500", "ewma", "vix_only", "garch", "gjr", "gjr_vix", "har_vix", "combo_gjr_vix_mean", "combo_all_mean", "gru_hybrid", "gru_pure"]
PERIODS = {"selection": ("2014-01-01", "2022-12-31"), "confirmation": ("2023-01-01", "2024-12-31"),
           "reused_test": ("2025-01-01", "2026-09-08"), "long_check": ("1994-01-01", "2013-12-31")}


def fz0(r, v, e, a=0.025):
    return -(r <= v).astype(float) * (v - r) / (a * e) + v / e + np.log(-e) - 1


def pin(r, v, a=0.01):
    return (a - (r < v).astype(float)) * (r - v)


def table(res, a, b, models=None):
    rows, loss = [], {}
    idx = None
    for m in models or ORDER:
        d = res[m].loc[a:b]
        idx = d.index if idx is None else idx.intersection(d.index)
    for m in models or ORDER:
        d = res[m].loc[idx]
        r = d.r.to_numpy()
        h99, h975 = r < d.v99.to_numpy(), r < d.v975.to_numpy()
        L = fz0(r, d.v975.to_numpy(), d.es975.to_numpy())
        loss[m] = L
        roll = lambda h: int(pd.Series(h.astype(int)).rolling(250).sum().max()) if len(h) >= 250 else int(h.sum())
        rows.append({"model": m, "n": len(d), "FZ0": L.mean(), "pin1%": pin(r, d.v99.to_numpy()).mean() * 100,
                     "QLIKE": (np.log(d.sigma**2) + (r / d.sigma) ** 2).mean(),
                     "b95%": (r < d.v95).mean() * 100, "b97.5%": h975.mean() * 100, "b99%": h99.mean() * 100,
                     "kup99": kupiec_pof_test(h99, .01)[1], "kup975": kupiec_pof_test(h975, .025)[1],
                     "ind99": christoffersen_independence_test(h99)[1], "max99_250": roll(h99), "max975_250": roll(h975),
                     "ES_p": es_exceedance_test(r, d.v975, d.es975, d.sigma)["p_value"], "avgES": d.es975.mean()})
    return pd.DataFrame(rows).set_index("model"), loss


def combine(parts):
    idx = parts[0].index
    for p in parts[1:]:
        idx = idx.intersection(p.index)
    d = sum(p.loc[idx, COLS] for p in parts) / len(parts)
    d["r"] = parts[0].loc[idx, "r"]
    return d


def decide(t, loss):
    ok = t[(t.kup99 >= .05) & (t.kup975 >= .05) & (t.max99_250 <= 12) & (t.max975_250 <= 30)]
    if ok.empty:
        return None, None, ok
    best = ok.FZ0.idxmin()
    for m in ORDER:
        if m not in ok.index:
            continue
        dm = diebold_mariano(loss[m], loss[best], lag=5) if m != best else {"statistic": 0}
        p = stats.norm.sf(dm["statistic"]) if m != best else 1.0
        if p >= 0.10:
            return best, (m, p), ok


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3f}")
    res = {**pd.read_pickle("/tmp/contest_base.pkl"), **pd.read_pickle("/tmp/contest_nn.pkl")}
    res["combo_gjr_vix_mean"] = combine([res["gjr"], res["vix_only"]])
    res["combo_all_mean"] = combine([res[m] for m in ("garch", "gjr", "vix_only", "gjr_vix", "har_vix")])
    pd.to_pickle(res, "/tmp/contest_all.pkl")
    which = sys.argv[1:] or ["selection"]
    for p in which:
        ms = ["hs500", "ewma", "garch", "gjr"] if p == "long_check" else None
        t, loss = table(res, *PERIODS[p], ms)
        print(f"\n== {p} {PERIODS[p]}\n{t}")
        t.to_csv(Path(__file__).parent / f"{p}.csv", float_format="%.5f")
        if p == "selection":
            best, choice, ok = decide(t, loss)
            print("pass gates:", list(ok.index)); print("best:", best, "| chosen (simplest not significantly worse):", choice)
            for m in ORDER:
                if m != best and best:
                    d = diebold_mariano(loss[m], loss[best], lag=5); print(f"   {m:20s} vs best: DM {d['statistic']:+.2f}  one-sided p {stats.norm.sf(d['statistic']):.3f}")
