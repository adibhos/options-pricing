"""Heston (1993) stochastic volatility: characteristic function, COS pricing, Gil-Pelaez check, calibration.

    dS = (r - q) S dt + sqrt(v) S dW1,   dv = kappa (theta - v) dt + sigma sqrt(v) dW2,   corr(dW1, dW2) = rho

The characteristic function of x = ln(S_T / F_T) uses the "little trap" form (Albrecher et al. 2007), which stays
continuous in the complex logarithm for long maturities. European options are priced by the COS method (Fang and
Oosterlee 2008): puts by cosine expansion (bounded payoff, so stable), calls by put-call parity on the forward.
:func:`price_gil_pelaez` is an independent numerical-integration pricer used by the tests.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    @property
    def feller(self) -> bool:
        return 2 * self.kappa * self.theta > self.sigma**2


def charfn(u, t: float, p: HestonParams):
    """E[exp(i u ln(S_T / F_T))] under the risk-neutral measure."""
    v0, kappa, theta, sigma, rho = astuple(p)
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta**2 + sigma**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * t)
    c = kappa * theta / sigma**2 * ((beta - d) * t - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    dd = (beta - d) / sigma**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(c + dd * v0)


def _chi_psi(uk, a, c, d):
    """Cosine coefficients of e^y and 1 on [c, d] (Fang and Oosterlee 2008, eqs. 22-23)."""
    s = uk * (d - a), uk * (c - a)
    chi = (np.cos(s[0]) * np.exp(d) - np.cos(s[1]) * np.exp(c)
           + uk * np.sin(s[0]) * np.exp(d) - uk * np.sin(s[1]) * np.exp(c)) / (1.0 + uk**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(uk == 0, d - c, (np.sin(s[0]) - np.sin(s[1])) / np.where(uk == 0, 1.0, uk))
    return chi, psi


def price_cos(f: float, k, t: float, df: float, p: HestonParams, call=True, n: int = 1024, width: float = 10.0):
    """European prices for strikes ``k`` on forward ``f`` with discount factor ``df`` (vectorised over k)."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    x = np.log(f / k)                                       # y = ln(S_T/K) = x + ln(S_T/F)
    vbar = max(p.v0, p.theta)
    mean = (1 - np.exp(-p.kappa * t)) * (p.theta - p.v0) / (2 * p.kappa) - 0.5 * p.theta * t
    half = width * np.sqrt(vbar * t + p.sigma * t)          # generous: tails of v widen the distribution
    a, b = mean - half, mean + half                          # range for ln(S_T/F); shifted by x below
    kk = np.arange(n)
    uk = kk * np.pi / (b - a)
    phi = charfn(uk, t, p)                                   # (n,)
    put = np.empty(len(k))
    for i, (xi, ki) in enumerate(zip(x, k, strict=True)):
        lo, hi = a + xi, b + xi                              # range of y for this strike
        chi, psi = _chi_psi(uk, lo, lo, min(0.0, hi))
        vk = 2.0 / (b - a) * ki * (psi - chi)                # put payoff K (1 - e^y)^+ on y in [lo, 0]
        terms = np.real(phi * np.exp(-1j * uk * a)) * vk     # e^{i uk (x - lo)} = e^{-i uk a}
        terms[0] *= 0.5
        put[i] = df * terms.sum()
    put = np.maximum(put, 0.0)
    out = np.where(call, put + df * (f - k), put)
    return out if out.size > 1 else float(out[0])


def price_gil_pelaez(f: float, k: float, t: float, df: float, p: HestonParams, call: bool = True) -> float:
    """Independent check: C = df (F P1 - K P2) with P_j from Gil-Pelaez inversion (numerical quadrature)."""
    x = np.log(f / k)
    phi_m1 = charfn(-1j, t, p)                               # E[S_T/F] = 1 under the forward measure

    def p2_integrand(u):
        return np.real(np.exp(1j * u * x) * charfn(u, t, p) / (1j * u))

    def p1_integrand(u):
        return np.real(np.exp(1j * u * x) * charfn(u - 1j, t, p) / (1j * u * phi_m1))

    p1 = 0.5 + quad(p1_integrand, 1e-10, 400, limit=500)[0] / np.pi
    p2 = 0.5 + quad(p2_integrand, 1e-10, 400, limit=500)[0] / np.pi
    c = df * (f * p1 - k * p2)
    return float(c if call else c - df * (f - k))
