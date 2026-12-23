import numpy as np
import pytest
from scipy import stats

from volengine.risk import (basel_zone, calibrate_tail, coverage_tests, diebold_mariano,
                            es_exceedance_test, psi, risk_numbers)


def _breaches(n, x, seed=0):
    b = np.zeros(n, bool)
    b[np.random.default_rng(seed).choice(n, x, replace=False)] = True
    return b


@pytest.mark.parametrize("x,expected", [(21, 0.991), (26, 0.285), (25, 0.390), (18, 0.485)])
def test_kupiec_matches_reported_values(x, expected):
    res = coverage_tests(_breaches(421, x), 0.05)
    assert res.kupiec_p == pytest.approx(expected, abs=1e-3)


def test_conditional_coverage_is_sum_of_parts():
    res = coverage_tests(_breaches(500, 30, seed=3), 0.05)
    from src.var2 import christoffersen_independence_test, kupiec_pof_test
    b = _breaches(500, 30, seed=3)
    lr = kupiec_pof_test(b, 0.05)[0] + christoffersen_independence_test(b)[0]
    assert res.conditional_coverage_p == pytest.approx(1 - stats.chi2.cdf(lr, 2))


@pytest.mark.parametrize("x,zone", [(0, "GREEN"), (4, "GREEN"), (5, "YELLOW"), (9, "YELLOW"), (10, "RED")])
def test_basel_traffic_light_250_days(x, zone):
    assert basel_zone(x, 250, 0.01) == zone


def test_christoffersen_flags_clustered_breaches():
    b = np.zeros(400, bool)
    b[100:110] = True                       # ten breaches in a row
    assert coverage_tests(b, 0.025).christoffersen_p < 0.01
    assert not coverage_tests(b, 0.025).passed


def test_es_test_passes_calibrated_and_fails_understated():
    rng = np.random.default_rng(1)
    z = rng.standard_t(5, 20000) / np.sqrt(5 / 3)
    tail = calibrate_tail(z[:10000], [0.05, 0.01], 0.025)
    test = z[10000:]
    sigma = np.ones_like(test)
    var = tail["es_q"] * sigma
    assert es_exceedance_test(test, var, tail["es_mult"] * sigma, sigma)["passed"]
    understated = es_exceedance_test(test, var, 0.6 * tail["es_mult"] * sigma, sigma)
    assert not understated["passed"]


def test_tail_ordering_and_risk_numbers():
    z = np.random.default_rng(2).standard_normal(5000)
    tail = calibrate_tail(z, [0.05, 0.01], 0.025)
    assert tail["var_q"]["0.01"] < tail["var_q"]["0.05"] < 0
    assert tail["es_mult"] < tail["es_q"]
    r = risk_numbers(0.05, 1.2, tail, [0.05, 0.01])
    assert r["var_99"] < r["var_95"] < 0
    assert r["es_975"] <= r["var_975"]


def test_diebold_mariano_direction():
    rng = np.random.default_rng(0)
    base = rng.random(400)
    same = diebold_mariano(base, base.copy())
    assert same["statistic"] == 0.0 and same["p_value"] == 1.0
    better = diebold_mariano(base * 0.5, base)
    assert better["statistic"] < 0 and better["p_value"] < 0.01


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    train = rng.standard_normal(5000)
    edges = np.unique(np.quantile(train, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    props = np.histogram(train, bins=edges)[0] / len(train)
    assert psi(rng.standard_normal(5000), edges, props) < 0.02
    assert psi(rng.standard_normal(5000) + 1.5, edges, props) > 0.25
