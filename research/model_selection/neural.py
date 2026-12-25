"""The neural candidates, given a fair chance: trained directly on tomorrow's return (Student-t likelihood).

gru_pure    GRU on returns, VIX and recent volatility; outputs tomorrow's volatility
gru_hybrid  GJR-GARCH with VIX times a GRU correction (starts equal to the statistical model)

Refitted every year on all data so far; early stopping on the last 15% of the training days; 5 seeds averaged.
"""
from __future__ import annotations

import sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from contest import SPEC, fit, load, ma, tail

torch.set_num_threads(1)
L = 22


class Net(nn.Module):
    def __init__(self, k, hidden=16):
        super().__init__()
        self.gru = nn.GRU(k, hidden, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.lnu = nn.Parameter(torch.tensor(1.5))

    def forward(self, x):
        return self.out(self.drop(self.gru(x)[0][:, -1]))[:, 0]


def nll(logs2, e, lnu):
    nu = 2.05 + torch.exp(lnu)
    return -(torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu - 2) - 0.5 * logs2
             - (nu + 1) / 2 * torch.log1p(e**2 / ((nu - 2) * torch.exp(logs2)))).mean()


def train(X, base, y, seed):
    torch.manual_seed(seed)
    n = len(y); c = int(n * 0.85)
    net = Net(X.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    g = np.random.default_rng(seed)
    for ep in range(60):
        net.train()
        for b in np.array_split(g.permutation(c), max(1, c // 128)):
            opt.zero_grad()
            loss = nll(base[b] + net(X[b]), y[b], net.lnu); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            v = nll(base[c:] + net(X[c:]), y[c:], net.lnu).item()
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(state); net.eval()
    return net


def year(args):
    kind, y0 = args
    f = load(); r, x = f["r"].to_numpy(), f["vix2"].to_numpy()
    lo = int(np.argmax(np.isfinite(x)))
    i0 = int(np.searchsorted(f.index, pd.Timestamp(f"{y0}-01-01"))); i1 = int(np.searchsorted(f.index, pd.Timestamp(f"{y0+1}-01-01")))
    mu = r[lo:i0].mean(); e = r[lo:i1] - mu; xx = x[lo:i1]; k = i0 - lo
    th = fit("gjr_vix", e[:k], xx[:k], None)
    s = SPEC["gjr_vix"][0](th[:-1], e, xx, float(np.mean(e[:250] ** 2)))      # s[t+1] made at close t
    F = np.stack([e / np.sqrt(s[:-1]), np.log(xx), np.log(ma(e**2, 5) + .01), np.log(ma(e**2, 22) + .01), np.log(s[1:])], 1)
    m, sd = F[:k].mean(0), F[:k].std(0); F = ((F - m) / sd).astype(np.float32)
    ends = np.arange(L - 1, len(e) - 1)                                        # window ends at t, target t+1
    X = torch.from_numpy(np.stack([F[j - L + 1: j + 1] for j in ends]))
    base = np.log(s[ends + 1]) if kind == "gru_hybrid" else np.full(len(ends), np.log(e[:k].var()))
    base, Y = torch.tensor(base, dtype=torch.float32), torch.tensor(e[ends + 1], dtype=torch.float32)
    tr = np.where(ends + 1 < k)[0]; te = np.where(ends + 1 >= k)[0]
    out = 0
    for sdv in range(5):
        net = train(X[tr], base[tr], Y[tr], sdv)
        with torch.no_grad():
            out = out + torch.exp(0.5 * (base + net(X))).numpy() / 5
    z = Y.numpy()[tr] / out[tr]; q = tail(z)
    d = pd.DataFrame({"sigma": out[te] * z.std(), "r": r[lo:][ends[te] + 1]}, index=f.index[lo:][ends[te] + 1])
    for c, n in zip(q, ("v95", "v99", "v975", "es975")):
        d[n] = mu + c * out[te]
    return kind, d


if __name__ == "__main__":
    t = time.time()
    with Pool(2) as p:
        parts = p.map(year, [(k, y) for k in ("gru_pure", "gru_hybrid") for y in range(2014, 2027)], chunksize=1)
    pd.to_pickle({k: pd.concat([d for n, d in parts if n == k]) for k in ("gru_pure", "gru_hybrid")}, "/tmp/contest_nn.pkl")
    print("done", round(time.time() - t))
