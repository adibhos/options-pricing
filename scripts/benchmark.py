"""Speed of each pricer on this machine (single process). Writes docs/results/benchmark.csv."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from optlib import bs
from optlib.heston import HestonParams, price_cos, price_gil_pelaez
from optlib.lattice import crr
from optlib.montecarlo import european_gbm


def timed(fn, repeat: int = 3) -> float:
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> int:
    rng = np.random.default_rng(0)
    k = rng.uniform(60, 140, 1_000_000)
    p = HestonParams(0.04, 1.5, 0.06, 0.6, -0.7)
    ks = np.linspace(80, 120, 100)
    rows = [
        ("Black-Scholes, 1,000,000 options (vectorised)", timed(lambda: bs.price(100, k, 1.0, 0.03, 0.01, 0.2)), 1e6),
        ("Implied vol (Brent), 1,000 options", timed(lambda: [bs.implied_vol(10.0, 100, kk, 1.0, 0.03, 0.01)
                                                              for kk in np.linspace(90, 110, 1000)]), 1e3),
        ("CRR tree, 1,000 steps, American put", timed(lambda: crr(100, 100, 1, 0.03, 0.0, 0.2, 1000, False, True)), 1),
        ("Monte Carlo, 1,000,000 paths (antithetic + control)",
         timed(lambda: european_gbm(100, 100, 1, 0.03, 0.01, 0.2, 1_000_000)), 1),
        ("Heston COS, 100 strikes, 1,024 terms", timed(lambda: price_cos(100, ks, 1.0, 0.97, p)), 100),
        ("Heston Gil-Pelaez quadrature, 1 strike", timed(lambda: price_gil_pelaez(100, 100, 1.0, 0.97, p)), 1),
    ]
    out = pd.DataFrame(rows, columns=["task", "seconds", "options"])
    out["microseconds_per_option"] = 1e6 * out["seconds"] / out["options"]
    Path("docs/results").mkdir(parents=True, exist_ok=True)
    out.to_csv("docs/results/benchmark.csv", index=False, float_format="%.6g")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
