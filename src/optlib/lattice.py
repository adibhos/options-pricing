"""Cox-Ross-Rubinstein binomial tree for European and American options."""

from __future__ import annotations

import numpy as np


def crr(s: float, k: float, t: float, r: float, q: float, sigma: float, n: int = 500, call: bool = True,
        american: bool = False) -> float:
    """Price by backward induction on an n-step CRR tree (u = exp(sigma sqrt(dt)), d = 1/u)."""
    dt = t / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1): use more steps")
    disc = np.exp(-r * dt)
    j = np.arange(n + 1)
    st = s * u ** (n - j) * d**j
    payoff = np.maximum(st - k, 0.0) if call else np.maximum(k - st, 0.0)
    v = payoff
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            st = s * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            v = np.maximum(v, st - k if call else k - st)
    return float(v[0])
