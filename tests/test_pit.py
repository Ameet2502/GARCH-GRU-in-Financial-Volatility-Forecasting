"""Point-in-time and leakage tests: the core of a production time-series model."""
import numpy as np
import pandas as pd
import pytest

from volengine.features import compute_features, fit_feature_params, hmm_forward_filter
from volengine.pit import build_macro_panel, load_prices


@pytest.fixture(scope="module")
def full(base_cfg):
    close = load_prices(base_cfg)
    panel = build_macro_panel(base_cfg, close.index)
    params = fit_feature_params(base_cfg, close, panel)
    f = compute_features(close, panel, params, 5)
    return close, panel, params, f


def test_cpi_not_used_before_release(full):
    _, panel, _, _ = full
    # May 2024 CPI (observation date 2024-05-01) is released mid-June 2024
    before = panel.loc["2024-06-03":"2024-06-14", "cpi_yoy_obs"]
    after = panel.loc["2024-06-17":"2024-06-28", "cpi_yoy_obs"]
    assert (pd.to_datetime(before) < pd.Timestamp("2024-05-01")).all()
    assert (pd.to_datetime(after) == pd.Timestamp("2024-05-01")).all()


def test_daily_series_lag_one_trading_day(full):
    close, panel, _, _ = full
    cal = close.index
    for name in ("credit_spread", "term_spread", "fed_funds"):
        obs = pd.to_datetime(panel[f"{name}_obs"]).dropna()
        assert (obs.values < obs.index.values).all(), f"{name} uses a same-day value"
    vix_obs = pd.to_datetime(panel["vix_obs"]).dropna()
    assert (vix_obs.values <= vix_obs.index.values).all()
    assert len(cal) > 3000


@pytest.mark.parametrize("cut", ["2015-03-02", "2020-03-16", "2024-06-28", "2025-04-04", "2026-01-15"])
def test_macro_panel_truncation_invariant(base_cfg, full, cut):
    close, panel, _, _ = full
    t = close.index[close.index <= cut][-1]
    cut_panel = build_macro_panel(base_cfg, close.index[close.index <= t], asof=t)
    pd.testing.assert_series_equal(cut_panel.loc[t], panel.loc[t], check_names=False)


@pytest.mark.parametrize("cut", ["2016-08-01", "2020-03-16", "2025-04-07", "2026-09-04"])
def test_features_truncation_invariant(base_cfg, full, cut):
    """Row t computed with data up to t equals row t computed with all data:
    no feature can see the future."""
    close, panel, params, f = full
    t = close.index[close.index <= cut][-1]
    c_cut = close.loc[:t]
    p_cut = build_macro_panel(base_cfg, c_cut.index, asof=t)
    f_cut = compute_features(c_cut, p_cut, params, 5)
    a, b = f_cut.loc[t], f.loc[t]
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-10, atol=1e-12)


def test_fitted_parameters_ignore_test_period(base_cfg, full):
    close, panel, params, _ = full
    shocked = close.copy()
    test_start = pd.Timestamp(base_cfg["splits"]["test"][0])
    shocked.loc[shocked.index >= test_start] *= np.linspace(1, 3, (shocked.index >= test_start).sum())
    p2 = fit_feature_params(base_cfg, shocked, panel)
    assert p2.mu == params.mu and p2.scalers == params.scalers and p2.garch == params.garch


def test_forward_filter_matches_hmmlearn(full):
    from hmmlearn import hmm
    _, _, params, f = full
    hp = params.hmm
    m = hmm.GaussianHMM(n_components=3, covariance_type="diag")
    m.startprob_, m.transmat_ = np.array(hp["startprob"]), np.array(hp["transmat"])
    m.means_ = np.array(hp["means"])
    m.covars_ = np.array([np.diag(c) for c in hp["covars"]])
    X = f[["rv5", "vix", "credit_spread", "term_spread", "real_fed_funds"]].to_numpy()[:300]
    Xs = (X - np.array(hp["feat_mean"])) / np.array(hp["feat_std"])
    _, posteriors = m.score_samples(Xs[:1])                    # one step: filter == smoother
    ours = hmm_forward_filter(X[:1], hp)
    np.testing.assert_allclose(ours[0], posteriors[0][hp["order"]], atol=1e-8)
    # causality: the probability at day 150 does not change when later days are added
    np.testing.assert_allclose(hmm_forward_filter(X[:151], hp)[150], hmm_forward_filter(X, hp)[150], atol=1e-12)
