"""Black-Scholes-Merton prices and Greeks, Black-76 on a forward, and a robust implied-volatility solver.

Conventions: continuous rates r (risk-free) and q (dividend yield), maturity t in years, volatility sigma per
sqrt(year). Functions are vectorised over numpy arrays. ``call`` is a bool (or bool array): True = call, False = put.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(s, k, t, r, q, sigma):
    s, k, t, sigma = (np.asarray(a, dtype=float) for a in (s, k, t, sigma))
    vol = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma**2) * t) / vol
    return d1, d1 - vol


def price(s, k, t, r, q, sigma, call=True):
    d1, d2 = _d1d2(s, k, t, r, q, sigma)
    df_q, df_r = np.exp(-q * np.asarray(t)), np.exp(-r * np.asarray(t))
    c = s * df_q * norm.cdf(d1) - k * df_r * norm.cdf(d2)
    p = k * df_r * norm.cdf(-d2) - s * df_q * norm.cdf(-d1)
    return np.where(call, c, p)


def greeks(s, k, t, r, q, sigma, call=True) -> dict[str, np.ndarray]:
    """delta, gamma, vega (per 1.00 of vol), theta (per year), rho (per 1.00 of rate)."""
    d1, d2 = _d1d2(s, k, t, r, q, sigma)
    t = np.asarray(t, dtype=float)
    df_q, df_r = np.exp(-q * t), np.exp(-r * t)
    pdf = norm.pdf(d1)
    gamma = df_q * pdf / (s * sigma * np.sqrt(t))
    vega = s * df_q * pdf * np.sqrt(t)
    delta_c, delta_p = df_q * norm.cdf(d1), df_q * (norm.cdf(d1) - 1.0)
    common = -s * df_q * pdf * sigma / (2 * np.sqrt(t))
    theta_c = common - r * k * df_r * norm.cdf(d2) + q * s * df_q * norm.cdf(d1)
    theta_p = common + r * k * df_r * norm.cdf(-d2) - q * s * df_q * norm.cdf(-d1)
    rho_c, rho_p = k * t * df_r * norm.cdf(d2), -k * t * df_r * norm.cdf(-d2)
    return {"delta": np.where(call, delta_c, delta_p), "gamma": gamma, "vega": vega,
            "theta": np.where(call, theta_c, theta_p), "rho": np.where(call, rho_c, rho_p)}


def black76(f, k, t, df, sigma, call=True):
    """Black-76: option on a forward F with discount factor df = exp(-r t)."""
    return df * price(f, k, t, 0.0, 0.0, sigma, call)


def implied_vol(px, s, k, t, r, q, call=True, lo: float = 1e-4, hi: float = 5.0) -> float:
    """Volatility that reproduces ``px``; NaN if the price is outside the no-arbitrage bounds.

    Brent's method on [lo, hi]: bracketing makes it robust far from the money, where Newton steps on a tiny vega fail.
    An in-the-money option is converted to its out-of-the-money counterpart by put-call parity first: the same
    volatility, but the time value is no longer swamped by the intrinsic value.
    """
    df_q, df_r = np.exp(-q * t), np.exp(-r * t)
    fwd_parity = s * df_q - k * df_r                     # C - P
    if call and fwd_parity > 0:
        px, call = px - fwd_parity, False
    elif not call and fwd_parity < 0:
        px, call = px + fwd_parity, True
    lower = max(s * df_q - k * df_r, 0.0) if call else max(k * df_r - s * df_q, 0.0)
    upper = s * df_q if call else k * df_r
    if not (lower - 1e-12 < px < upper):
        return float("nan")

    def f(v):
        return float(price(s, k, t, r, q, v, call)) - px

    if f(lo) > 0:
        return float("nan")
    if f(hi) < 0:
        return float("nan")
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


def implied_vol_black76(px, f, k, t, df, call=True) -> float:
    return implied_vol(px / df, f, k, t, 0.0, 0.0, call)
