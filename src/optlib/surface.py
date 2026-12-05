"""Static-arbitrage checks on a set of option quotes and the Heston calibration to them.

Quotes are a DataFrame with one row per option: ``expiry`` (label), ``t`` (years), ``k``, ``f`` (forward of that
expiry), ``df`` (discount factor), ``iv`` (market implied volatility, Black-76), ``call`` (bool).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .bs import black76, implied_vol_black76
from .heston import HestonParams, price_cos


# -- arbitrage checks ------------------------------------------------------------------------------
def call_prices(q: pd.DataFrame) -> pd.Series:
    """Undiscounted Black-76 call price per quote (puts converted through parity), as a fraction of the forward."""
    c = black76(q["f"].to_numpy(), q["k"].to_numpy(), q["t"].to_numpy(), 1.0, q["iv"].to_numpy(), True)
    return pd.Series(c / q["f"].to_numpy(), index=q.index)


def strike_violations(q: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """Per expiry: call prices must fall with strike (vertical spreads) and be convex in strike (butterflies).

    Prices are undiscounted calls as a fraction of the forward, and ``tol`` is in those price units:
    a vertical violation is a call that costs more than the next-lower strike's by over ``tol`` (or falls by more
    than the strike gap), a butterfly violation a call that lies above the chord between its two neighbours by over
    ``tol``. Strikes quoted on both sides keep one price (the mean of the two).
    """
    rows = []
    for exp, g in q.assign(c=call_prices(q)).groupby("expiry"):
        g = g.groupby("k", as_index=False).agg(c=("c", "mean"), f=("f", "first"))
        k, c = g["k"].to_numpy() / g["f"].iloc[0], g["c"].to_numpy()
        dk, dc = np.diff(k), np.diff(c)
        vertical = int((dc > tol).sum() + (dc < -dk - tol).sum())
        butterfly = 0
        if len(k) > 2:
            w = (k[2:] - k[1:-1]) / (k[2:] - k[:-2])
            butterfly = int((c[1:-1] - (w * c[:-2] + (1 - w) * c[2:]) > tol).sum())
        rows.append({"expiry": exp, "quotes": len(g), "vertical": vertical, "butterfly": butterfly})
    return pd.DataFrame(rows)


GRID = np.linspace(-0.2, 0.2, 9)


def calendar_violations(q: pd.DataFrame, grid: np.ndarray = GRID, tol: float = 1e-6) -> int:
    """Total implied variance w = iv^2 t must not fall with maturity at fixed log-moneyness ln(K/F).

    Each expiry's w is linearly interpolated on ``grid`` (only inside its own quoted range); a violation is a pair
    of consecutive expiries and a grid point where the later w is lower by more than ``tol``.
    """
    w = {}
    for (_, t), g in q.groupby(["expiry", "t"]):
        g = g.sort_values("k")
        m = np.log(g["k"] / g["f"]).to_numpy()
        inside = (grid >= m.min()) & (grid <= m.max())
        w[t] = np.where(inside, np.interp(grid, m, g["iv"].to_numpy() ** 2 * t), np.nan)
    ts = sorted(w)
    bad = 0
    for a, b in zip(ts[:-1], ts[1:], strict=True):
        d = w[b] - w[a]
        bad += int(np.nansum(d < -tol))
    return bad


# -- calibration -----------------------------------------------------------------------------------
LOWER = np.array([0.0004, 0.05, 0.0004, 0.01, -0.99])
UPPER = np.array([1.0, 20.0, 1.0, 3.0, 0.5])
STARTS = (np.array([0.04, 2.0, 0.04, 0.5, -0.7]), np.array([0.02, 5.0, 0.03, 1.0, -0.5]),
          np.array([0.08, 1.0, 0.06, 0.3, -0.9]))


def model_ivs(q: pd.DataFrame, p: HestonParams) -> np.ndarray:
    out = np.empty(len(q))
    for (_, t, f, df), g in q.groupby(["expiry", "t", "f", "df"], sort=False):
        calls = g["call"].to_numpy()
        px = price_cos(f, g["k"].to_numpy(), t, df, p, call=calls)
        px = np.atleast_1d(px)
        pos = q.index.get_indexer(g.index)
        out[pos] = [implied_vol_black76(v, f, k, t, df, c) for v, k, c in zip(px, g["k"], calls, strict=True)]
    return out


@dataclass(frozen=True)
class Fit:
    params: HestonParams
    rmse: float
    residuals: np.ndarray
    start: int
    nfev: int


def calibrate(q: pd.DataFrame, starts=STARTS) -> Fit:
    """Least squares on IV errors from each start; the lowest RMSE wins. Failed IVs count as a 0.5 error."""
    q = q.reset_index(drop=True)
    target = q["iv"].to_numpy()

    def resid(theta):
        iv = model_ivs(q, HestonParams(*theta))
        return np.where(np.isfinite(iv), iv - target, 0.5)

    best = None
    for i, x0 in enumerate(starts):
        res = least_squares(resid, x0, bounds=(LOWER, UPPER), method="trf", x_scale="jac", max_nfev=300)
        rmse = float(np.sqrt(np.mean(res.fun**2)))
        if best is None or rmse < best.rmse:
            best = Fit(HestonParams(*res.x), rmse, res.fun, i, int(res.nfev))
    return best
