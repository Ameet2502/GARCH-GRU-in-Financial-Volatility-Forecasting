"""Checks on the leading model, on the selection period only: future leak, seed luck, single-year luck, Model Confidence Set."""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import neural, contest
from score import fz0, table, PERIODS, ORDER
from scipy import stats
from volengine.risk import diebold_mariano

def seeds(args):
    kind, y, off = args
    orig = neural.train
    neural.train = lambda X, b, Y, s: orig(X, b, Y, s + off)
    try: return off, neural.year((kind, y))[1]
    finally: neural.train = orig

def leak(_):
    """Scramble every return and VIX after 2018-06-29. Forecasts up to 2018-07-02 must not move."""
    a = neural.year(("gru_hybrid", 2018))[1]
    f0 = contest.load; f = f0().copy(); m = f.index > "2018-06-29"
    g = np.random.default_rng(0); f.loc[m, "r"] = g.normal(0, 5, m.sum()); f.loc[m, "vix2"] = g.uniform(.1, 20, m.sum())
    neural.load = lambda: f
    b = neural.year(("gru_hybrid", 2018))[1]; neural.load = f0
    c = ["sigma", "v95", "v99", "v975", "es975"]
    before = np.abs(a.loc[:"2018-07-02", c] - b.loc[:"2018-07-02", c]).to_numpy().max()
    after = np.abs(a.loc["2018-07-03":, c] - b.loc["2018-07-03":, c]).to_numpy().max()
    return before, after

def mcs(L, B=2000, block=10, alpha=.10, seed=0):
    names = list(L); X = np.stack([L[k] for k in names], 1); n = len(X); g = np.random.default_rng(seed)
    st = g.integers(0, n, (B, n // block + 1)); ix = ((st[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]
    bm = np.stack([X[i].mean(0) for i in ix]); m = X.mean(0); keep = list(range(len(names))); out = []
    pmax = 0
    while len(keep) > 1:
        d = m[keep] - m[keep].mean(); db = bm[:, keep] - bm[:, keep].mean(1, keepdims=True)
        se = np.sqrt(((db - d) ** 2).mean(0)); t = d / se; tb = ((db - d) / se).max(1)
        p = (tb >= t.max()).mean(); pmax = max(p, pmax); w = int(np.argmax(t)); out.append((names[keep[w]], pmax)); keep.pop(w)
    out.append((names[keep[0]], 1.0)); return out

if __name__ == "__main__":
    with Pool(2) as p:
        r = p.map_async(leak, [0]).get()[0]
        print("leak check: max change before scramble %.2e, after %.3f" % r)
        parts = p.map(seeds, [("gru_hybrid", y, o) for o in (100, 200, 300) for y in range(2014, 2023)], chunksize=1)
    res = pd.read_pickle("/tmp/contest_all.pkl")
    a, b = PERIODS["selection"]
    t, loss = table(res, a, b); idx = res["gjr_vix"].loc[a:b].index
    for o in (100, 200, 300):
        d = pd.concat([x for k, x in parts if k == o]).loc[a:b]
        l = fz0(d.r.to_numpy(), d.v975.to_numpy(), d.es975.to_numpy()); dm = diebold_mariano(loss["gjr_vix"], l, lag=5)["statistic"]
        print(f"other seeds {o}: FZ0 {l.mean():.4f}  99% breaks {(d.r<d.v99).mean()*100:.2f}%  vs gjr_vix p {stats.norm.sf(dm):.3f}")
    dd = pd.Series(loss["gjr_vix"] - loss["gru_hybrid"], index=res["gru_hybrid"].loc[a:b].index)
    print("gain over gjr_vix by year:", dd.groupby(dd.index.year).mean().round(3).to_dict())
    print("gain without the 5 best days:", round(dd.sort_values().iloc[:-5].mean(), 4), "of", round(dd.mean(), 4))
    print("Model Confidence Set p:", [(k, round(v, 3)) for k, v in mcs(loss)])
