# Pricing and calibration from scratch: a tested option library and a Heston fit to the SPY surface

*Adib · December 2026 · code and data pipeline: [github.com/adibhos/options-pricing](https://github.com/adibhos/options-pricing)*

## Summary

This project builds an option-pricing library from first principles and tests every method against an
independent method or an exact identity, then uses it to calibrate the Heston stochastic-volatility model to one
real SPY option chain (close of 2026-12-04, 1,526 quotes after filters, 17 expiries from 14 to 300 days). The
calibration followed a plan committed before any option data was downloaded ([`calibration_plan.md`](calibration_plan.md)),
with one logged change.

- **Fit:** implied-volatility RMSE of **0.89 volatility points**, inside the plan's fixed bar of 2. Without the
  14-day expiry it is 0.68; that expiry alone has an RMSE of 2.06 and 22 of the 25 quotes missed by more than 2
  points, all deep out-of-the-money puts.
- **Parameters:** v0 = 0.048, kappa = 16.7, theta = 0.043, sigma = 3.0 (on its upper bound), rho = −0.73. The
  model reaches for the short-dated skew with extreme vol-of-vol and fast mean reversion; the Feller condition
  fails. These are fitting parameters, not estimates of how variance behaves.
- **The plan's forward estimate failed on American options.** Regressing C − P on strike gave discount factors
  above 1 for every expiry. The logged replacement discounts at the T-bill rate and takes the forward from the
  strikes nearest spot.
- **Market quotes:** at half a typical bid-ask spread, 8 of 1,492 strike triples of mid prices break convexity;
  no calendar-spread violations. The plan's much tighter tolerance counts 294, almost all mid-price noise.

## 1. The library

The code is in `src/optlib`, about 360 lines, with numpy and scipy only.

**Black–Scholes and Black-76** (`bs.py`). Closed-form prices on spot with a continuous dividend yield, and on the
forward with a discount factor; delta, gamma, vega, theta and rho in closed form. Implied volatility is found by
Brent's method on [1e-4, 5]. For in-the-money options the price is first converted to the out-of-the-money option
of the same strike through put–call parity, because an in-the-money price is mostly intrinsic value and the
remaining time value can be smaller than the solver's resolution.

**Binomial trees** (`lattice.py`). The Cox–Ross–Rubinstein tree, European or American (early exercise checked at
every node), vectorised one time step at a time.

**Monte Carlo** (`montecarlo.py`). Geometric Brownian motion with exact terminal sampling, antithetic pairs, and
the discounted terminal price as a control variate (its expectation is known exactly). Every price is returned with
its standard error.

**Heston** (`heston.py`). Variance follows a square-root process correlated with the spot. The characteristic
function is written in the form that keeps the complex logarithm on its principal branch at long maturities
(the "little trap" form). Prices come from the **COS method**: the density is expanded in a cosine series on a
truncated range set by the first cumulants (here 1,024 terms on a range of ten standard deviations), and the
payoff coefficients are known in closed form, so a whole strip of strikes costs one vector operation. As an
independent check, the same prices are computed by **Gil-Pelaez inversion**, a numerical integral of the
characteristic function, which shares nothing with COS except the characteristic function itself.

**Surface tools** (`surface.py`). Static-arbitrage checks on quotes, and the calibration described in §3.

## 2. How the library is tested

There are 199 tests in `tests/test_accuracy.py` (plus 4 skipped), run in CI on every push. Each compares a method
with something it cannot share an error with.

| Check | Cases | Tolerance |
|---|---|---|
| Put–call parity, Black–Scholes | 36 (4 strikes × 3 maturities × 3 vols) | 1e-10 |
| Greeks against central finite differences | 72 | 1e-6 to 1e-4 |
| Implied-vol round trips (price to vol to same vol) | 72, 4 skipped | 1e-6 |
| CRR to Black–Scholes; error shrinks ~1/n | 100, 400, 1,600 steps | 2e-3 at 1,600 |
| American put > European; American call = European with no dividend | 1 | 1e-10 |
| Monte Carlo inside 4 standard errors (plain, antithetic, both) | 6 | 4 s.e. |
| Variance reduction at least halves the standard error | 1 | — |
| Heston to Black–Scholes as vol-of-vol to 0 | 5 strikes | 2e-4 |
| Heston COS = Gil-Pelaez integration | 3 parameter sets × 3 maturities × 3 strikes | 2e-4 |
| Heston put–call parity on the forward | 3 strikes | 1e-10 |
| Calibration recovers its own parameters from synthetic quotes | 21 quotes, 3 expiries | RMSE < 1e-4 |
| Arbitrage checks pass a Heston surface and catch planted violations | 3 | — |

The skipped cases are deep in- or out-of-the-money options whose out-of-the-money price is below 1e-8: no
volatility can be recovered from them, which is a property of the data, not a solver failure. Two issues were found
by these tests while the library was written: 512 COS terms were not enough for a two-year, high-vol-of-vol case
(the default is now 1,024), and the implied-vol solver failed on deep in-the-money options (fixed by the parity
conversion above).

## 3. The calibration and what was fixed in advance

The plan fixed, before the data existed: expiries from 14 to 365 days; out-of-the-money options only, within
|ln K/F| ≤ 0.25; quotes with a positive bid, a relative spread of at most 25% and open interest of at least 100; mid
prices; Black-76 implied volatilities; the loss (sum of squared IV errors, equal weights); the optimiser
(trust-region least squares within fixed bounds from three fixed starting points); and the one bar for an
acceptable fit, an IV RMSE below 2 volatility points. Each model IV comes from a COS price inverted by the same
solver as the market IV, so both sides of each error are computed the same way.

**The logged change.** The plan estimated each expiry's discount factor and forward from put–call parity, by
regressing C − P on K across strikes within 10% of spot. On the snapshot this gave discount factors **above 1 for
all 18 expiries**, implied interest rates from −1.1% to −38% a year. The cause is that SPY options are American:
early exercise has value for deep in-the-money puts and for in-the-money calls before an ex-dividend date, and that
value grows with moneyness, which tilts the C − P line. Before any fit was run, the method was changed: the discount
factor comes from the 3-month T-bill rate (4.22% on 2026-12-03, used as 4.13% continuous) and the forward from
parity at the three strikes nearest spot, where early-exercise value is smallest. The three per-strike estimates
agree to within $0.45 for every expiry, and the forward rises smoothly from 727.3 (14 days) to 747.6 (300 days), as
the T-bill rate net of SPY's dividend yield implies. The failed regression estimates are still reported for every
expiry.

The filters left 1,526 quotes (747 calls, 779 puts); one expiry (2027-01-22) had only one quote with open interest of 100 or more, and none survived all filters.

## 4. Results

| Parameter | v0 | kappa | theta | sigma | rho |
|---|---|---|---|---|---|
| Fitted | 0.0482 | 16.7 | 0.0433 | 3.00 (bound) | −0.734 |

**IV RMSE 0.89 volatility points: acceptable under the plan.** The best of the three starts needed 13 function
evaluations; the whole calibration took 47 minutes, most of it inverting 1,526 model prices to implied
volatilities at every step (5.5 ms per Brent solve against 0.24 ms per COS price).

![Smiles](results/smiles.png)

*Market implied volatilities (dots) and the Heston fit (line) for six of the 17 expiries.*

The fit is best from about two to seven months (RMSE 0.21–0.50 points) and worse at both ends. At 14 days the
market's put skew is steeper than the model's: the worst quote, a put struck at 570 (ln K/F ≈ −0.24), has a market
IV of 55.4% against the model's 46.9%. At 300 days the model's smile is slightly too flat. This is the known
limitation of a pure diffusion model: in Heston, short-dated skew can only come from the correlation and
vol-of-vol acting over a short time, so the optimiser drives vol-of-vol to its bound and mean reversion very high to
create it. The resulting parameters fit the surface but would not be credible as a description of variance
dynamics (2·kappa·theta = 1.45 against sigma² = 9.0, so the Feller condition fails and the variance process touches
zero). A jump in the spot (the Bates model) is the standard fix for the short end.

**Arbitrage in the market quotes.** With call prices measured as a fraction of the forward:

| Tolerance | Vertical | Butterfly (of 1,492 triples) | Calendar |
|---|---|---|---|
| 1e-6 (plan) | 1 | 294 | 0 |
| 1e-5 | 1 | 190 | 0 |
| 1e-4 (≈ half the median spread) | 1 | 8 | 0 |

The mid-price surface is noisy at the scale of a cent, but nearly all of that noise is inside the bid-ask spread.
The butterfly check was itself corrected after the calibration ran: its tolerance had been applied to differences
of slopes rather than to prices, which made the tolerance meaningless (still 292 violations at 1e-3). The
correction is logged in the plan; the fit does not use this check.

## 5. Speed

| Task (one process, machine busy with another study) | Time |
|---|---|
| Black–Scholes, 1,000,000 options, vectorised | 0.36 s |
| Implied vol by Brent, 1,000 options | 5.45 s |
| CRR, 1,000 steps, American put | 0.093 s |
| Monte Carlo, 1,000,000 paths with both variance reductions | 0.057 s |
| Heston COS, 100 strikes | 0.024 s |
| Heston Gil-Pelaez, 1 strike | 0.015 s |

COS is about 60 times faster per strike than numerical integration here, which is why it is used inside the
optimiser. The implied-vol solver, written for robustness rather than speed, is the bottleneck.

## 6. What was not checked

- **American exercise inside the fit.** Out-of-the-money options are priced as European; their small
  early-exercise premium was not estimated.
- **Discrete dividends.** SPY goes ex-dividend in mid-December, between some expiries; the forward absorbs this
  through parity, but no dividend is modelled explicitly.
- **The rate convention.** DTB3 is quoted on a discount basis and was used as a simple yield, which understates the
  rate slightly.
- **One snapshot.** Parameter stability from day to day, the usual test of a calibration, was not examined; with
  sigma on its bound it is likely poor.
- **Quote quality.** Yahoo quotes are delayed and not synchronised with the closing spot; mid prices are treated as
  exact.
- **Other models.** No comparison with SVI, SABR or Bates.
- **Literature.** No number from Heston (1993) or Fang and Oosterlee (2008) is quoted or compared: neither paper was
  read for this project; the methods were implemented from their standard textbook statements and verified by the
  tests above.

## Reproducing

`pip install -e ".[dev,data]"`, then `pytest`, `python scripts/calibrate_spy.py --snapshot <saved chain>` and
`python scripts/benchmark.py`. The raw chain is not committed; every derived number is in `docs/results/`.
