# Results: Heston calibrated to one SPY option-chain snapshot

Plan: [`calibration_plan.md`](calibration_plan.md) (committed before any option data was fetched; one logged change,
below). Every number here is from `docs/results/` (`calibration_summary.json`, `fit_by_expiry.csv`,
`quotes_fitted.csv`, `forwards.csv`, `arbitrage_strike.csv`, `benchmark.csv`), produced by
`scripts/calibrate_spy.py` and `scripts/benchmark.py`. Snapshot: SPY close on 2026-12-04 (spot 728.08), downloaded
from Yahoo through `yfinance`; the raw chain stays in the git-ignored `data/`.

## Verdict

**The fit is acceptable under the plan's bar: IV RMSE 0.89 volatility points across 1,526 quotes and 17 expiries,
below the fixed threshold of 2.** The errors are concentrated where Heston is known to struggle: the 14-day expiry
has an RMSE of 2.06 points, and 22 of the 25 quotes missed by more than 2 points are in it, all deep out-of-the-money
puts, where the market's skew is steeper than the model can produce (−8.6 points at the worst strike). Without that
expiry the RMSE is 0.68 points.

**The parameters fit the surface but should not be read as economics.** The vol-of-vol sits on its upper bound
(sigma = 3.0) and mean reversion is very fast (kappa = 16.7): the optimiser is bending the model to reproduce the
short-dated skew. The Feller condition fails by a wide margin (2·kappa·theta = 1.45 against sigma² = 9.0).

| Parameter | Fitted | Meaning |
|---|---|---|
| v0 | 0.0482 (vol 22.0%) | current variance |
| kappa | 16.7 | speed of mean reversion |
| theta | 0.0433 (vol 20.8%) | long-run variance |
| sigma | 3.00 (**on the bound**) | volatility of variance |
| rho | −0.734 | spot–variance correlation |

Best of three fixed starts: start 3 (index 2), 13 function evaluations; the calibration took 2,819 s (47 minutes)
on a machine also running other studies.

![Smiles](results/smiles.png)

## Fit by expiry

| Expiry | Days | Quotes | RMSE (vol pts) | Mean error |
|---|---|---|---|---|
| 2026-12-18 | 14 | 134 | **2.06** | −1.00 |
| 2026-12-24 | 20 | 100 | 1.00 | −0.03 |
| 2026-12-31 | 27 | 218 | 1.11 | +0.67 |
| 2027-01-08 | 35 | 73 | 0.89 | +0.31 |
| 2027-01-15 | 42 | 53 | 0.76 | +0.43 |
| 2027-01-29 | 56 | 161 | 0.45 | +0.05 |
| 2027-02-19 | 77 | 60 | 0.26 | +0.04 |
| 2027-02-26 | 84 | 120 | 0.21 | −0.12 |
| 2027-03-19 | 105 | 65 | 0.32 | −0.21 |
| 2027-03-31 | 117 | 94 | 0.30 | −0.12 |
| 2027-04-16 | 133 | 58 | 0.34 | −0.14 |
| 2027-04-30 | 147 | 79 | 0.32 | −0.11 |
| 2027-05-28 | 175 | 11 | 0.50 | −0.34 |
| 2027-06-17 | 195 | 75 | 0.50 | −0.09 |
| 2027-06-30 | 208 | 94 | 0.48 | +0.00 |
| 2027-09-17 | 287 | 75 | 0.75 | +0.04 |
| 2027-09-30 | 300 | 56 | 0.75 | +0.18 |

Error = model IV − market IV. The fit is best from about 2 to 7 months and worsens at both ends: too little skew at
the short end, slightly too flat a smile at the long end (the 300-day panel above).

## Filters (counts as the plan requires)

| Step | Quotes left |
|---|---|
| Raw quotes, 18 expiries from 14 to 365 days | 6,101 |
| Out of the money (puts below the forward, calls above) | 3,474 |
| \|ln K/F\| ≤ 0.25 | 2,478 |
| bid > 0 and ask > bid | 2,400 |
| relative spread ≤ 0.25 | 2,213 |
| open interest ≥ 100 | **1,526** (747 calls, 779 puts) |
| implied vol not solvable | 0 dropped |

One expiry (2027-01-22) lost every quote to the filters, so 17 of 18 were calibrated.

## Forwards and discounting (the logged change)

The plan estimated each expiry's discount factor D and forward F by regressing C − P on K. On this snapshot the
regression gave **D above 1 for all 18 expiries** (implied rates from −1.1% to −38% a year, `forwards.csv`), so every
expiry would have been dropped. SPY options are American: early-exercise value grows with moneyness and tilts C − P
against K. The change, logged in the plan before any fit was run: D from the 3-month T-bill rate (DTB3 on
2026-12-03, 4.22%, used as 4.13% continuous) and F from parity at the three strikes nearest spot. The three per-strike
forwards agree to within $0.45 for every expiry, and F rises smoothly with maturity (727.3 at 14 days to 747.6 at
300), consistent with the T-bill rate net of SPY's dividend yield.

## Static-arbitrage checks on the market quotes

| Tolerance (fraction of the forward) | Vertical | Butterfly | Calendar |
|---|---|---|---|
| **1e-6 (plan)** | 1 | **294** of 1,492 strike triples | 0 |
| 1e-5 | 1 | 190 | 0 |
| 1e-4 (about half the median bid-ask spread) | 1 | 8 | 0 |

At the plan's tolerance, one in five strike triples of mid prices is not convex. Almost all of those disappear at a
tolerance of half a typical bid-ask spread (median spread 2.2e-4 of the forward): they are noise in mid prices, not
arbitrage that could be traded at bid and ask. No calendar violation was found on the 9-point log-moneyness grid.

**A bug found while reading this result.** The first version of the butterfly check applied its tolerance to
differences of slopes rather than to prices, so the tolerance had almost no effect (296 violations at 1e-6, still
292 at 1e-3). It was changed to compare each call price with the chord between its two neighbours, in price units,
and re-run on the same quotes (`--arbitrage-only`). The calibration does not use this check, so the fit is unaffected.

## Speed (`benchmark.csv`, one process, machine busy with another study)

| Task | Time |
|---|---|
| Black–Scholes, 1,000,000 options, vectorised | 0.36 s (0.36 µs per option) |
| Implied vol (Brent), 1,000 options | 5.45 s (5.5 ms per option) |
| CRR tree, 1,000 steps, American put | 0.093 s |
| Monte Carlo, 1,000,000 paths (antithetic + control variate) | 0.057 s |
| Heston COS, 100 strikes, 1,024 terms | 0.024 s (0.24 ms per strike) |
| Heston Gil-Pelaez quadrature, 1 strike | 0.015 s |

Implied-vol inversion, one Brent solve per quote in Python, is the bottleneck: about 8 s for the 1,526 quotes, so
the calibration spends most of its time inverting prices rather than pricing. A vectorised inversion (or a loss in
price space weighted by vega) would make it many times faster; it was not done because the plan fixed the loss.

## Accuracy tests (`tests/test_accuracy.py`, 199 pass, 4 skipped)

Each method is checked against an independent method or an exact identity: put–call parity; Greeks against finite
differences; implied-vol round trips; CRR converging to Black–Scholes at first order; American put ≥ European and
American call = European without dividends; Monte Carlo within 4 standard errors with and without variance reduction;
Heston → Black–Scholes as vol-of-vol → 0; COS against Gil-Pelaez numerical integration (3 parameter sets × 3 maturities × 3 strikes, within 2e-4); Heston
put–call parity; calibration recovering its own parameters from synthetic quotes; arbitrage checks catching a planted
butterfly and a planted calendar violation. The 4 skips are implied-vol round trips where the out-of-the-money price
is below 1e-8, so no volatility is identifiable.

## What was not checked

- **American exercise in the fit.** Out-of-the-money options are priced as European. Their early-exercise premium is
  small but not zero, largest for the longest-dated puts; it was not estimated (a CRR tree per quote would do it).
- **The dividend.** The forward absorbs dividends through parity, but SPY goes ex-dividend in mid-December, between
  some expiries; a discrete dividend is not modelled separately.
- **The rate convention.** DTB3 is a discount-basis rate; it was used as a simple annual yield and converted to a
  continuous rate. The bond-equivalent yield is a little higher, which would move every forward by a few cents.
- **One snapshot.** One day, one underlying. Parameter stability over time (the usual test of a calibration) was not
  examined, and with sigma on its bound the parameters are likely unstable.
- **Mid prices.** The fit treats mids as exact; a bid-ask-weighted loss might fit differently.
- **Quote timing.** Yahoo quotes are delayed and not synchronised with the spot close; how stale each quote was was
  not checked.
- **Other models.** No comparison with SVI, SABR or a jump model (Bates), which would be the natural next step for the
  short-dated skew.
- **Literature numbers.** No result from Heston (1993) or Fang and Oosterlee (2008) is quoted or compared, because
  neither paper was read for this project.
