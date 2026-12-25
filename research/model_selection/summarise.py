"""Writes results.json (copied into the signed bundle). Numbers come from the saved walk-forward forecasts."""
import json
from pathlib import Path
import pandas as pd
from scipy import stats
from integrity import mcs
from score import ORDER, PERIODS, table
from volengine.risk import diebold_mariano

res = pd.read_pickle("/tmp/contest_all.pkl")
out = {"score": "FZ0 at 2.5% (joint VaR and ES score, lower is better)", "periods": {}, "comparisons": {}, "dates": PERIODS}
for p, (a, b) in PERIODS.items():
    t, loss = table(res, a, b, ["hs500", "ewma", "garch", "gjr"] if p == "long_check" else None)
    out["periods"][p] = json.loads(t.to_json(orient="index"))
    if p == "long_check":
        continue
    c = {}
    for x, y in (("gru_hybrid", "gjr_vix"), ("gru_hybrid", "garch"), ("gjr_vix", "garch"), ("har_vix", "garch")):
        d = diebold_mariano(loss[y], loss[x], lag=5)["statistic"]
        c[f"{x}_better_than_{y}"] = {"gain": float((loss[y] - loss[x]).mean()), "one_sided_p": float(stats.norm.sf(d))}
    out["comparisons"][p] = c
    if p == "selection":
        out["model_confidence_set_p"] = {k: float(v) for k, v in mcs(loss)}
        g = pd.Series(loss["gjr_vix"] - loss["gru_hybrid"], index=res["gru_hybrid"].loc[a:b].index).sort_values()
        out["gain_from_best_5_days"] = float(1 - g.iloc[:-5].sum() / g.sum())
Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["comparisons"], indent=1), out["model_confidence_set_p"], out["gain_from_best_5_days"])
