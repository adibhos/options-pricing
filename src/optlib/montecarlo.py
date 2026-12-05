"""Monte Carlo pricing of European options under geometric Brownian motion, with variance reduction.

Returns the estimate and its standard error, so tests (and users) can check results against their own
confidence interval. Variance reduction:

* **antithetic variates** pair each normal draw z with -z;
* **control variate**: the discounted terminal price, whose expectation is known exactly (s e^{-qt}), with the
  regression-optimal coefficient estimated on the same draws.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MCResult:
    price: float
    stderr: float
    n: int


def european_gbm(s: float, k: float, t: float, r: float, q: float, sigma: float, n: int = 100_000,
                 call: bool = True, antithetic: bool = True, control: bool = True, seed: int = 0) -> MCResult:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2 if antithetic else n)
    st_of = lambda x: s * np.exp((r - q - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * x)  # noqa: E731
    disc = np.exp(-r * t)

    def payoff(st):
        return disc * (np.maximum(st - k, 0.0) if call else np.maximum(k - st, 0.0))

    if antithetic:
        st_a, st_b = st_of(z), st_of(-z)
        y = 0.5 * (payoff(st_a) + payoff(st_b))          # one sample per antithetic pair
        x = 0.5 * disc * (st_a + st_b)
    else:
        st = st_of(z)
        y, x = payoff(st), disc * st
    if control:
        ex = s * np.exp(-q * t)                          # E[e^{-rt} S_T] exactly
        cov = np.cov(y, x)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        y = y - beta * (x - ex)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y))), len(y))
