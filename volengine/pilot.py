"""How the shadow run is going, measured only on days after the model was frozen.

The bundle is locked by hash and every forecast uses past data only, so scoring
the days after its last training date gives the same numbers as having run it live.
Meeting the bar here never activates anything: it only means the owner may ask an
independent validator to look.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import ForecastEngine
from .risk import compare_fz0, coverage_tests

LABELS = {"champion": "GJR-GARCH + VIX + neural correction", "challenger": "GJR-GARCH + VIX", "backstop": "GARCH(1,1)"}


def pilot_status(engine: ForecastEngine, f: pd.DataFrame | None = None) -> dict:
    cfg = engine.cfg["pilot"]
    f = engine.features()[2] if f is None else f
    trained_to = pd.Timestamp(engine.manifest["data"]["last_date"])
    pos = np.where(f.index >= trained_to)[0]
    pos = pos[pos + 1 < len(f)]                     # the target day is after training and its return is known
    out = {"model_id": engine.model_id, "status": engine.status(), "trained_to": str(trained_to.date()),
           "fresh_days": int(len(pos)), "needed_days": cfg["min_fresh_days"], "models": {}, "missing": []}
    if len(pos) == 0:
        out["missing"] = [f"{cfg['min_fresh_days']} more trading days", "the neural correction must beat the formula clearly",
                          "review and sign-off by a validator who is not the owner"]
        out["ready_for_validator"] = False
        return out
    h, r = engine.forecast_frame(f, pos), f["log_return"].to_numpy()[pos + 1]
    out |= {"first_day": str(f.index[pos[0] + 1].date()), "last_day": str(f.index[pos[-1] + 1].date())}
    bt = {}
    for who, label in LABELS.items():
        c99 = coverage_tests(r < h[f"{who}_var_99"].to_numpy(), .01)
        c975 = coverage_tests(r < h[f"{who}_var_975"].to_numpy(), .025)
        bt[who] = (c99, c975)
        pair = (h[f"{who}_var_975"], h[f"{who}_es_975"])
        out["models"][who] = {"label": label, "score": compare_fz0(r, pair, pair)["loss_a"],
                              "breaches_99": c99.breaches, "expected_99": round(c99.expected, 1),
                              "breaches_975": c975.breaches, "expected_975": round(c975.expected, 1)}
    z = compare_fz0(r, (h["champion_var_975"], h["champion_es_975"]), (h["challenger_var_975"], h["challenger_es_975"]))
    out["correction_better_p"] = z["a_better_p"]
    if len(pos) < cfg["min_fresh_days"]:
        out["missing"].append(f"{cfg['min_fresh_days'] - len(pos)} more trading days")
    c99, c975 = bt["champion"]
    if min(c99.kupiec_p, c975.kupiec_p) < 0.05:
        out["missing"].append("coverage tests must pass")
    if z["a_better_p"] >= cfg["significance"]:
        out["missing"].append(f"the neural correction must beat the formula clearly (p below {cfg['significance']:.2f}, now {z['a_better_p']:.2f})")
    out["missing"].append("review and sign-off by a validator who is not the owner")
    out["ready_for_validator"] = len(out["missing"]) == 1
    return out
