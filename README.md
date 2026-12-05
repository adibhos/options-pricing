# options-pricing

An option-pricing library written from scratch (Black–Scholes and Black-76 with Greeks, a robust implied-volatility
solver, binomial trees for American options, Monte Carlo with variance reduction, and the Heston stochastic-volatility
model priced by the COS method), every method tested against an independent one, then used to calibrate Heston to a
real SPY option chain under a plan written before the data was fetched.

**Paper:** [`docs/paper.pdf`](docs/paper.pdf) ([markdown](docs/paper.md)) · **Results:** [`docs/results.md`](docs/results.md) ·
**Plan:** [`docs/calibration_plan.md`](docs/calibration_plan.md)

![Smiles](docs/results/smiles.png)

## Headline results (SPY, 2026-12-04 close)

- **Heston fits 1,526 out-of-the-money quotes across 17 expiries with an implied-vol RMSE of 0.89 volatility
  points**, inside the plan's fixed bar of 2. The 14-day expiry is the exception (RMSE 2.06): its deep put skew is
  steeper than Heston can produce, and 22 of the 25 quotes missed by more than 2 points are there.
- **The parameters are a fit, not economics:** vol-of-vol hits its upper bound (3.0) and mean reversion is very fast
  (kappa 16.7) as the optimiser bends the model to reach the short-dated skew. The Feller condition fails.
- **The pre-registered forward estimate failed, and why is the lesson.** Regressing C − P on strike gave discount
  factors above 1 for every expiry, because SPY options are American. The fix (T-bill discounting, forward from the
  strikes nearest spot) is logged in the plan, and the failed estimates are still reported.
- **Mid prices break convexity in one strike triple in five at a 1e-6 tolerance, but at half a typical bid-ask
  spread only 8 of 1,492 remain:** noise, not tradable arbitrage. No calendar violations.

## The library (`src/optlib`)

| Module | What it does | Checked against |
|---|---|---|
| `bs.py` | Black–Scholes / Black-76 prices, all five Greeks, implied vol (Brent, solved on the out-of-the-money side) | parity; finite differences; round trips |
| `lattice.py` | Cox–Ross–Rubinstein tree, European and American | Black–Scholes convergence; American ≥ European |
| `montecarlo.py` | GBM Monte Carlo with antithetic paths and a control variate, with standard errors | Black–Scholes within 4 s.e.; variance reduction halves s.e. |
| `heston.py` | Heston characteristic function (the stable "little trap" form), COS pricing, Gil-Pelaez quadrature | each other; Black–Scholes as vol-of-vol → 0; parity |
| `surface.py` | static-arbitrage checks (vertical, butterfly, calendar), Heston calibration on IV errors | recovers its own parameters; catches planted arbitrage |

199 accuracy tests pass (4 skipped where no volatility is identifiable), in CI on every push.

| Speed (one process) | |
|---|---|
| Black–Scholes, vectorised | 0.36 µs per option |
| Heston COS, 1,024 terms | 0.24 ms per strike |
| Implied vol (Brent) | 5.5 ms per option: the calibration's bottleneck |

## Run it

```
pip install -e ".[dev,data]"
pytest                                   # accuracy tests
python scripts/calibrate_spy.py          # fetch today's SPY chain, calibrate, write docs/results/
python scripts/calibrate_spy.py --snapshot data/spy_chain_20261204.csv   # re-run on a saved snapshot
python scripts/benchmark.py
pip install -e ".[paper]" && python scripts/build_paper.py
```

Python 3.11+. Option chains come from Yahoo through `yfinance` and the T-bill rate from FRED; no API keys. Raw chains
stay in the git-ignored `data/`; only derived implied volatilities are committed.

## Limits

One snapshot of one underlying; out-of-the-money American options priced as European; delayed, unsynchronised Yahoo
quotes; no comparison with SVI, SABR or jump models. The full list is in [`docs/results.md`](docs/results.md#what-was-not-checked).

MIT licence.
