"""Accuracy tests: every method is checked against an independent one or an exact identity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optlib import bs
from optlib.heston import HestonParams, price_cos, price_gil_pelaez
from optlib.lattice import crr
from optlib.montecarlo import european_gbm
from optlib.surface import calendar_violations, calibrate, model_ivs, strike_violations

S, R, Q = 100.0, 0.03, 0.01
CASES = [(k, t, v) for k in (70.0, 95.0, 100.0, 120.0) for t in (0.1, 1.0, 3.0) for v in (0.1, 0.3, 0.8)]


@pytest.mark.parametrize("k,t,v", CASES)
def test_put_call_parity(k, t, v):
    c, p = bs.price(S, k, t, R, Q, v, True), bs.price(S, k, t, R, Q, v, False)
    assert c - p == pytest.approx(S * np.exp(-Q * t) - k * np.exp(-R * t), abs=1e-10)


@pytest.mark.parametrize("k,t,v", CASES)
@pytest.mark.parametrize("call", [True, False])
def test_greeks_match_finite_differences(k, t, v, call):
    g = bs.greeks(S, k, t, R, Q, v, call)
    h = 1e-4

    def f(**kw):
        a = {"s": S, "k": k, "t": t, "r": R, "q": Q, "sigma": v} | kw
        return float(bs.price(a["s"], a["k"], a["t"], a["r"], a["q"], a["sigma"], call))

    assert g["delta"] == pytest.approx((f(s=S + h) - f(s=S - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(s=S + 1e-2) - 2 * f() + f(s=S - 1e-2)) / 1e-4, abs=1e-5)
    assert g["vega"] == pytest.approx((f(sigma=v + h) - f(sigma=v - h)) / (2 * h), rel=1e-5, abs=1e-6)
    assert g["rho"] == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h), rel=1e-5, abs=1e-6)
    assert g["theta"] == pytest.approx(-(f(t=t + h) - f(t=t - h)) / (2 * h), rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("k,t,v", CASES)
@pytest.mark.parametrize("call", [True, False])
def test_implied_vol_round_trip(k, t, v, call):
    px = float(bs.price(S, k, t, R, Q, v, call))
    otm = float(bs.price(S, k, t, R, Q, v, k > S * np.exp((R - Q) * t)))
    if otm < 1e-8:
        pytest.skip("time value below solver resolution: no volatility is identifiable")
    assert bs.implied_vol(px, S, k, t, R, Q, call) == pytest.approx(v, abs=1e-6)


def test_implied_vol_outside_bounds_is_nan():
    assert np.isnan(bs.implied_vol(150.0, S, 100.0, 1.0, R, Q, True))
    assert np.isnan(bs.implied_vol(0.0, S, 100.0, 1.0, R, Q, True))


def test_binomial_converges_to_black_scholes_at_first_order():
    exact = float(bs.price(S, 105.0, 1.0, R, Q, 0.25, True))
    errs = [abs(crr(S, 105.0, 1.0, R, Q, 0.25, n) - exact) for n in (100, 400, 1600)]
    assert errs[-1] < 2e-3
    # CRR error oscillates but shrinks roughly like 1/n: 16x more steps, error well over 5x smaller
    assert errs[0] / errs[-1] > 5


def test_american_put_is_worth_at_least_european_and_call_without_dividends_equal():
    eu = crr(S, 110.0, 1.0, 0.05, 0.0, 0.3, 800, call=False)
    am = crr(S, 110.0, 1.0, 0.05, 0.0, 0.3, 800, call=False, american=True)
    assert am > eu + 0.1
    assert crr(S, 110.0, 1.0, 0.05, 0.0, 0.3, 800, True, True) == pytest.approx(
        crr(S, 110.0, 1.0, 0.05, 0.0, 0.3, 800, True, False), abs=1e-10)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("anti,ctrl", [(False, False), (True, False), (True, True)])
def test_monte_carlo_within_its_confidence_interval(call, anti, ctrl):
    exact = float(bs.price(S, 100.0, 1.0, R, Q, 0.2, call))
    res = european_gbm(S, 100.0, 1.0, R, Q, 0.2, 200_000, call, anti, ctrl, seed=3)
    assert abs(res.price - exact) < 4 * res.stderr


def test_variance_reduction_reduces_the_standard_error():
    plain = european_gbm(S, 100.0, 1.0, R, Q, 0.2, 100_000, True, False, False)
    both = european_gbm(S, 100.0, 1.0, R, Q, 0.2, 100_000, True, True, True)
    assert both.stderr < 0.5 * plain.stderr


def test_heston_tends_to_black_scholes_when_vol_of_vol_vanishes():
    f, t, df = 100.0, 0.75, np.exp(-0.02 * 0.75)
    ks = np.array([60.0, 85.0, 100.0, 115.0, 150.0])
    p = HestonParams(0.04, 2.0, 0.04, 1e-4, -0.5)
    np.testing.assert_allclose(price_cos(f, ks, t, df, p), bs.black76(f, ks, t, df, 0.2), atol=2e-4)


@pytest.mark.parametrize("t", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("p", [HestonParams(0.04, 1.5, 0.06, 0.6, -0.7), HestonParams(0.09, 0.5, 0.04, 1.0, -0.9),
                               HestonParams(0.02, 4.0, 0.03, 0.3, 0.0)])
def test_heston_cos_matches_numerical_integration(t, p):
    f, df = 100.0, 0.98
    for k in (80.0, 100.0, 120.0):
        assert price_cos(f, k, t, df, p) == pytest.approx(price_gil_pelaez(f, k, t, df, p), abs=2e-4)


def test_heston_put_call_parity_on_the_forward():
    p, f, t, df = HestonParams(0.04, 1.5, 0.06, 0.6, -0.7), 100.0, 1.0, 0.97
    ks = np.array([80.0, 100.0, 125.0])
    np.testing.assert_allclose(price_cos(f, ks, t, df, p, True) - price_cos(f, ks, t, df, p, False),
                               df * (f - ks), atol=1e-10)


def synthetic_quotes(p: HestonParams) -> pd.DataFrame:
    rows = []
    for exp, t in (("A", 0.1), ("B", 0.3), ("C", 0.8)):
        f, df = 100.0 * np.exp(0.02 * t), np.exp(-0.04 * t)
        for k in np.linspace(85, 115, 7) * np.exp(0.02 * t):
            rows.append({"expiry": exp, "t": t, "k": k, "f": f, "df": df, "call": bool(k >= f), "iv": np.nan})
    q = pd.DataFrame(rows)
    q["iv"] = model_ivs(q, p)
    return q


def test_calibration_recovers_parameters_from_its_own_prices():
    true = HestonParams(0.03, 2.5, 0.05, 0.5, -0.6)
    fit = calibrate(synthetic_quotes(true))
    assert fit.rmse < 1e-4
    assert fit.params.rho == pytest.approx(true.rho, abs=0.05)
    assert fit.params.v0 == pytest.approx(true.v0, abs=0.003)


def test_heston_surface_has_no_static_arbitrage_and_a_broken_one_is_caught():
    q = synthetic_quotes(HestonParams(0.03, 2.5, 0.05, 0.5, -0.6))
    sv = strike_violations(q)
    assert sv[["vertical", "butterfly"]].sum().sum() == 0 and calendar_violations(q) == 0
    broken = q.copy()
    broken.loc[(broken["expiry"] == "C"), "iv"] *= 0.5          # later expiry with far less total variance
    assert calendar_violations(broken) > 0
    kinked = q.copy()
    kinked.loc[kinked.index[3], "iv"] += 0.15                     # a spike in the smile -> butterfly arbitrage
    assert strike_violations(kinked)["butterfly"].sum() > 0
