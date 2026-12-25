"""Why the first model's "half the error of GARCH" was misleading. Run from the project folder."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from volengine.config import load_config
from volengine.engine import ForecastEngine

eng = ForecastEngine(load_config(), model_id="vol-20261223-v1")
_, _, f = eng.features("2026-09-08")
pos = np.arange(21, len(f) - 1)
pos = pos[f.index[pos + 1] >= "2025-01-01"]
h = eng.forecast_frame(f, pos)
r, rv = f["log_return"].to_numpy(), f["rv5"].to_numpy()
y, nxt = rv[pos + 1], r[pos + 1] ** 2
g2 = h["challenger_sigma"].to_numpy() ** 2
w4 = np.stack([r[pos - k] for k in range(4)], 1)          # four of tomorrow's five days
# expected 5-day variance once the fifth return is drawn with the GARCH variance
known = np.sqrt((w4 ** 2).sum(1) / 5 + g2 / 5 - (w4.sum(1) ** 2 + g2) / 25)
rows = {"first model (GARCH-GRU)": h["champion_sigma"].to_numpy(), "GARCH(1,1)": np.sqrt(g2),
        "four known days + GARCH (no AI)": known, "today's value, unchanged": rv[pos]}
print(f"{len(pos)} days\n{'model':34s}{'error on old target':>22s}{'QLIKE on next-day risk':>25s}")
for k, s in rows.items():
    print(f"{k:34s}{((s - y) ** 2).mean():22.4f}{(np.log(s ** 2) + nxt / s ** 2).mean():25.4f}")
