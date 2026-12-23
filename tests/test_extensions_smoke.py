"""
Smoke tests for the new (data-independent) modules built for the expanded
scope: RiskMetrics EWMA, HAR-GARCH-GRU cell, change-point detection, HMM
regime detection, and the regime-aware multi-task model. These use
synthetic data so they can run (and be validated) before the S&P 500 price
file arrives; once it does, run_experiment_v2.py wires the same modules to
real data.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from src.riskmetrics import fit_riskmetrics, rolling_forecast, LAMBDA_DEFAULT
from src.har_cell import HARGarchGRUSeq, HARGARCHGRUCell
from src.changepoint import icss, ruptures_change_points, z_score_shock_flags, detect_all
from src.regime_hmm import fit_hmm_regimes, REGIME_NAMES
from src.multitask_model import RegimeAwareMultiTaskGARCHGRU, multitask_loss


def synthetic_returns(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    # regime-switching volatility: calm / stress / calm, so change-point and
    # HMM detectors have genuine structure to find
    vol = np.concatenate([np.full(600, 0.6), np.full(300, 2.5), np.full(600, 0.7)])[:n]
    r = rng.standard_normal(n) * vol
    return r.astype(np.float64)


def test_riskmetrics():
    r = synthetic_returns()
    fit = fit_riskmetrics(r, lam=LAMBDA_DEFAULT)
    assert fit.sigma2.shape == r.shape
    assert np.all(fit.sigma2 > 0)
    fc = rolling_forecast(r, lam=LAMBDA_DEFAULT)
    assert fc.shape == r.shape
    # variance should rise noticeably during the injected high-vol regime
    assert fc[650:900].mean() > 3 * fc[0:500].mean()
    print("riskmetrics OK: calm-vol forecast mean=%.4f stress-vol forecast mean=%.4f"
          % (fc[0:500].mean(), fc[650:900].mean()))


def test_har_cell_shapes_and_grad():
    torch.manual_seed(0)
    B, L, F = 8, 22, 1
    x = torch.randn(B, L, F) * 0.5
    seq = HARGarchGRUSeq(input_size=F, hidden_size=16)
    eps_raw = torch.randn(B, L)
    h, sigma2_path = seq(x, eps_raw)
    assert h.shape == (B, 16)
    assert sigma2_path.shape == (B, L)
    assert torch.all(sigma2_path > 0)
    loss = h.pow(2).mean() + sigma2_path.mean()
    loss.backward()
    n_params = sum(p.numel() for p in seq.parameters())
    n_grad = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in seq.parameters())
    print(f"HAR-GARCH-GRU OK: {n_params} params, {n_grad}/{len(list(seq.parameters()))} tensors got nonzero grad")
    omega, gd, gw, gm, td, tw, tm = seq.cell.garch()
    total_mass = (gd * 1 + gw * 5 + gm * 20 + td * 1 + tw * 5 + tm * 20).item()
    assert total_mass < 0.999
    print(f"HAR persistence mass = {total_mass:.4f} (< 1, stable)")


def test_changepoint():
    r = synthetic_returns()
    icss_idx = icss(r)
    assert len(icss_idx) >= 1, "ICSS should find the injected regime shift(s)"
    pelt_idx = ruptures_change_points(r, method="pelt")
    binseg_idx = ruptures_change_points(r, method="binseg", n_bkps=2)
    flags = z_score_shock_flags(r)
    assert flags.dtype == bool
    report = detect_all(r)
    df = report.to_frame()
    print(f"changepoint OK: icss={icss_idx[:5]} pelt={pelt_idx[:5]} binseg={binseg_idx[:5]} "
          f"zshock_count={flags.sum()} total_flagged_rows={len(df)}")
    # the true breaks are at index 600 and 900; require detectors land within 30 days
    assert any(abs(i - 600) < 30 for i in icss_idx + pelt_idx)


def test_hmm_regimes():
    r = synthetic_returns()
    # feature: rolling realized vol (simple proxy) so states separate by vol level
    import pandas as pd
    feat = pd.Series(r).rolling(10).std().bfill().to_numpy()
    model = fit_hmm_regimes(feat, n_states=3, random_state=0)
    probs = model.forward_filter(feat[:, None])
    assert probs.shape == (len(r), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    labels = probs.argmax(axis=1)
    # the injected high-vol block (600:900) should be dominated by the
    # highest-index (Stress) state more often than the calm blocks are
    stress_frac_high = (labels[650:900] == 2).mean()
    stress_frac_calm = (labels[0:500] == 2).mean()
    print(f"HMM OK: P(label==Stress) during injected shock={stress_frac_high:.2f} "
          f"vs calm period={stress_frac_calm:.2f}; regimes={REGIME_NAMES}")
    assert stress_frac_high > stress_frac_calm


def test_multitask_model():
    torch.manual_seed(0)
    B, L, F = 8, 22, 6
    x = torch.randn(B, L, F) * 0.3
    model = RegimeAwareMultiTaskGARCHGRU(input_size=F, hidden_size=16)
    vol_hat, regime_logits = model(x, torch.randn(B, L))
    assert vol_hat.shape == (B,)
    assert regime_logits.shape == (B, 3)
    assert torch.all(vol_hat >= 0)
    vol_target = torch.rand(B)
    regime_soft = torch.softmax(torch.randn(B, 3), dim=-1)   # soft labels, as the model is trained
    loss, parts = multitask_loss(vol_hat, vol_target, regime_logits, regime_soft, lambda_aux=0.001)
    loss.backward()
    print(f"multitask OK: loss={parts}")
    assert parts["total"] == parts["mse"] + 0.001 * parts["ce"] or abs(
        parts["total"] - (parts["mse"] + 0.001 * parts["ce"])) < 1e-6


if __name__ == "__main__":
    test_riskmetrics()
    test_har_cell_shapes_and_grad()
    test_changepoint()
    test_hmm_regimes()
    test_multitask_model()
    print("\nALL SMOKE TESTS PASSED")
