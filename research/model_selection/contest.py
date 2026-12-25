"""Walk-forward contest of one-day VaR/ES models. See PROTOCOL.md. Run: python research/model_selection/contest.py"""
from __future__ import annotations

import sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).parent
WIN, STEP = 2500, 21
A = (0.05, 0.01)
ES = 0.025


def load() -> pd.DataFrame:
    old = pd.read_csv(ROOT / "data/SP500_raw.csv", parse_dates=["Date"]).set_index("Date")["Close"]
    new = pd.read_csv(ROOT / "data/SP500_full.csv", parse_dates=["date"]).set_index("date")["close"]
    c = pd.concat([old[old.index < new.index[0]], new]).loc["1989-06-01":]
    f = pd.DataFrame({"r": 100 * np.log(c / c.shift(1))}).dropna()
    v = pd.read_csv(ROOT / "data/macro/VIXCLS.csv", parse_dates=[0]).set_index("observation_date")["VIXCLS"].dropna()
    f["vix2"] = (v.reindex(f.index).ffill(limit=5) ** 2) / 252          # implied variance per day, percent^2
    return f


# ---------------------------------------------------------------- variance models
# var[t] is the forecast for day t made at the close of t-1; the last element is for the first unseen day.
def rec(drive, beta, s0):
    """s[t] = drive[t-1] + beta*s[t-1], s[0]=s0, length n+1"""
    return np.r_[s0, lfilter([1.0], [1.0, -beta], drive, zi=[beta * s0])[0]]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def v_garch(p, e, x, h0):
    w, a, b = np.exp(p[0]), sigmoid(p[1]), sigmoid(p[2])
    a, b = a * (1 - b) , b
    return rec(w + a * e**2, b, h0)


def v_gjr(p, e, x, h0):
    w, a, g, b = np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), sigmoid(p[3])
    if a + g / 2 + b >= 0.9999:
        return None
    return rec(w + a * e**2 + g * e**2 * (e < 0), b, h0)


def v_gjrx(p, e, x, h0):
    w, a, g, b, d = np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), sigmoid(p[3]), np.exp(p[4])
    if a + g / 2 + b >= 0.9999:
        return None
    return rec(w + a * e**2 + g * e**2 * (e < 0) + d * x, b, h0)


def ma(z, k):
    c = np.cumsum(np.r_[np.zeros(k), z])
    n = np.minimum(np.arange(1, len(z) + 1), k)
    return (c[k:] - c[:-k]) / n


def v_harx(p, e, x, h0):
    c = np.exp(p)
    e2 = e**2
    s = c[0] + c[1] * e2 + c[2] * e2 * (e < 0) + c[3] * ma(e2, 5) + c[4] * ma(e2, 22) + c[5] * x
    return np.r_[h0, s]


def v_vix(p, e, x, h0):
    return np.r_[h0, np.exp(p[0]) + np.exp(p[1]) * x]


SPEC = {
    "garch": (v_garch, [-3.5, -0.0, 2.2]),
    "gjr": (v_gjr, [-3.5, -4.0, -1.8, 2.0]),
    "gjr_vix": (v_gjrx, [-4.0, -4.0, -2.3, 1.0, -2.0]),
    "har_vix": (v_harx, [-4.0, -4.0, -3.0, -3.0, -3.0, -0.7]),
    "vix_only": (v_vix, [-4.0, -0.5]),
}


def tnll(th, fn, e, x, h0):
    s = fn(th[:-1], e, x, h0)
    if s is None:
        return 1e10
    s = s[:-1]
    if not np.isfinite(s).all() or s.min() <= 0:
        return 1e10
    nu = 2.05 + np.exp(th[-1])
    ll = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log((nu - 2) * np.pi) - 0.5 * np.log(s) \
        - (nu + 1) / 2 * np.log1p(e**2 / ((nu - 2) * s))
    v = -ll[5:].mean()
    return v if np.isfinite(v) else 1e10


def fit(name, e, x, start):
    fn, th0 = SPEC[name]
    h0 = float(np.mean(e[:250] ** 2))
    best = None
    for s in ([start] if start is not None else []) + [np.r_[th0, 1.3]]:
        r = minimize(tnll, s, args=(fn, e, x, h0), method="L-BFGS-B", bounds=[(-14, 4.5)] * len(s))
        if best is None or r.fun < best.fun - 1e-7:
            best = r
    return best.x


def tail(z):
    q = {a: np.quantile(z, a) for a in (*A, ES)}
    return q[A[0]], q[A[1]], q[ES], z[z <= q[ES]].mean()


def fz_refine(e, s, z):
    return tail(z)


def run(args):
    """One model over the whole walk-forward."""
    name, first = args
    f = load()
    r, x = f["r"].to_numpy(), f["vix2"].to_numpy()
    need_x = name in ("gjr_vix", "har_vix", "vix_only")
    lo_all = int(np.argmax(np.isfinite(x))) if need_x else 0
    n = len(r)
    start_i = int(np.searchsorted(f.index, pd.Timestamp(first)))
    rows, th = [], None
    for i0 in range(start_i, n, STEP):
        lo = max(lo_all, i0 - WIN)
        if i0 - lo < 750:
            continue
        i1 = min(i0 + STEP, n)
        mu = r[lo:i0].mean()
        e = r[lo:i1] - mu
        xx = x[lo:i1] if need_x else np.zeros(i1 - lo)
        k = i0 - lo
        h0 = float(np.mean(e[:250] ** 2))
        if name == "hs500":
            for i in range(i0, i1):
                h = r[i - 500: i]
                q = tail(h)
                rows.append((i, h.std(), *q))
            continue
        if name == "ewma":
            s = rec(0.06 * e**2, 0.94, h0)
        else:
            th = fit(name, e[:k], xx[:k], th)
            s = SPEC[name][0](th[:-1], e, xx, h0)
        z = e[25:k] / np.sqrt(s[25:k])
        q = tail(z)
        for j in range(k, i1 - lo):
            sg = np.sqrt(s[j])
            rows.append((lo + j, sg * z.std(), *(mu + c * sg for c in q)))
    d = pd.DataFrame(rows, columns=["i", "sigma", "v95", "v99", "v975", "es975"])
    d.index = f.index[d.pop("i")]
    d["r"] = f["r"]
    return name, d


if __name__ == "__main__":
    t = time.time()
    warnings.filterwarnings("ignore")
    jobs = [("hs500", "1994-01-01"), ("ewma", "1994-01-01"), ("garch", "1994-01-01"), ("gjr", "1994-01-01"),
            ("gjr_vix", "2014-01-01"), ("har_vix", "2014-01-01"), ("vix_only", "2014-01-01")]
    with Pool(2) as p:
        res = dict(p.imap_unordered(run, jobs))
    pd.to_pickle(res, "/tmp/contest_base.pkl")
    print("done", round(time.time() - t), "s", {k: len(v) for k, v in res.items()})
