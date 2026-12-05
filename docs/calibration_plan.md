# Calibration plan (written before any option data was fetched)

Committed on 2026-12-05 before the SPY option-chain snapshot was downloaded. Any later change is logged at the
bottom with its reason; every result below is reported, whatever it shows.

## What is calibrated

The Heston (1993) stochastic-volatility model, five parameters (v0, kappa, theta, sigma, rho), to **one snapshot**
of SPY listed options taken from Yahoo through `yfinance` on the day the script runs. This is a demonstration of a
calibration pipeline and its diagnostics, not a study of option-market behaviour: one day, one underlying.

## Data and filters (fixed now)

- Expiries from 14 to 365 calendar days. Out-of-the-money options only (puts below the forward, calls above), since
  they are the liquid side; strikes with |ln(K/F)| <= 0.25.
- A quote is kept if bid > 0, ask > bid, the relative spread (ask − bid) / mid <= 0.25, and open interest >= 100.
  Price = mid.
- **Forward and discounting per expiry from put–call parity**, not from an assumed dividend yield: for each expiry,
  regress C − P on K over the near-the-money strikes where both have valid quotes: C − P = D·F − D·K gives the discount
  factor D and the forward F. Expiries where this fit fails (fewer than 5 strike pairs, D outside [0.9, 1.0]) are
  dropped and counted.
- Implied volatilities from the Black-76 formula on the forward, with the robust solver in `optlib.bs`.

## Fit

- Loss: sum over quotes of (model IV − market IV)², with model prices by the COS method converted to IV; equal weights.
- Optimiser: `scipy.optimize.least_squares` (trust-region reflective) within bounds v0, theta in [0.0004, 1],
  kappa in [0.05, 20], sigma in [0.01, 3], rho in [−0.99, 0.5], from three fixed starting points; the best fit is kept.
- The Feller condition (2·kappa·theta > sigma²) is **not** imposed; whether it holds is reported.

## Reported, whatever it shows

- Number of quotes and expiries kept, and how many each filter removed.
- Fitted parameters, IV RMSE overall and by expiry, the largest errors, a smile chart per expiry (market vs model).
- Static-arbitrage checks on the market quotes (`optlib.surface`): call prices decreasing and convex in strike within
  each expiry, total implied variance non-decreasing in maturity at fixed log-moneyness; the number of violations,
  with the tolerance stated.
- Whether a fit is "acceptable" is judged by one fixed bar: IV RMSE below 2 volatility points. Heston is known to fit
  short-dated smiles poorly; if errors are concentrated there, that is reported, not tuned away.

## Changes

(none yet)
