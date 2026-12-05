"""Fetch one SPY option-chain snapshot and calibrate Heston to it, as fixed in docs/calibration_plan.md.

Writes the raw snapshot to data/ (git-ignored) and the results to docs/results/.
Usage:  python scripts/calibrate_spy.py [--snapshot data/spy_chain_YYYYMMDD.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from optlib.bs import implied_vol_black76
from optlib.surface import calendar_violations, calibrate, model_ivs, strike_violations

OUT = Path("docs/results")
DATA = Path("data")
RATE: tuple[float, str] = (0.0, "")


def fetch() -> tuple[pd.DataFrame, float, pd.Timestamp]:
    import yfinance as yf

    tk = yf.Ticker("SPY")
    hist = tk.history(period="5d")
    spot, val_date = float(hist["Close"].iloc[-1]), hist.index[-1].tz_localize(None).normalize()
    frames = []
    for exp in tk.options:
        days = (pd.Timestamp(exp) - val_date).days
        if not 14 <= days <= 365:
            continue
        ch = tk.option_chain(exp)
        for side, df in (("call", ch.calls), ("put", ch.puts)):
            frames.append(df.assign(expiry=exp, side=side)[["expiry", "side", "strike", "bid", "ask", "lastPrice",
                                                             "openInterest", "volume", "lastTradeDate"]])
    raw = pd.concat(frames, ignore_index=True)
    raw.attrs["spot"], raw.attrs["valuation_date"] = spot, str(val_date.date())
    return raw, spot, val_date


def tbill_rate() -> tuple[float, str]:
    """Latest 3-month T-bill rate (FRED DTB3, discount basis, %), as a continuous rate."""
    import io

    import requests

    df = pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
                                              timeout=60).text), na_values=["."]).dropna()
    return float(np.log1p(df.iloc[-1, 1] / 100.0)), str(df.iloc[-1, 0])


def parity_regression(g: pd.DataFrame, spot: float) -> tuple[float, float, int] | None:
    """Pre-registered method: (F, D, pairs) from C - P = D F - D K over strikes within 10% of spot."""
    both = _pairs(g)
    both = both[(both.index > 0.9 * spot) & (both.index < 1.1 * spot)]
    if len(both) < 5:
        return None
    slope, icpt = np.polyfit(both.index.to_numpy(float), (both["c"] - both["p"]).to_numpy(), 1)
    return float(icpt / -slope), float(-slope), len(both)


def _pairs(g: pd.DataFrame) -> pd.DataFrame:
    ok = (g["bid"] > 0) & (g["ask"] > g["bid"])
    mid = g[ok].assign(mid=lambda d: (d["bid"] + d["ask"]) / 2)
    c = mid[mid["side"] == "call"].set_index("strike")["mid"]
    p = mid[mid["side"] == "put"].set_index("strike")["mid"]
    return pd.concat({"c": c, "p": p}, axis=1).dropna()


def parity_forward(g: pd.DataFrame, spot: float, d: float) -> tuple[float, float] | None:
    """Changed method (calibration_plan.md, Changes): D from the T-bill rate; F = median of K + (C - P) / D over the
    three strikes nearest spot, where American early-exercise value is smallest. Returns (F, spread of the three)."""
    both = _pairs(g)
    if len(both) < 3:
        return None
    near = both.iloc[np.argsort(np.abs(both.index.to_numpy(float) - spot))[:3]]
    fs = near.index.to_numpy(float) + (near["c"] - near["p"]).to_numpy() / d
    return float(np.median(fs)), float(fs.max() - fs.min())


def build_quotes(raw: pd.DataFrame, spot: float, val_date: pd.Timestamp) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    counts = {"raw quotes": len(raw)}
    rows, fwd_rows = [], []
    dropped_expiries = 0
    rate, rate_date = RATE
    for exp, g in raw.groupby("expiry"):
        t = (pd.Timestamp(exp) - val_date).days / 365.0
        reg = parity_regression(g, spot)                  # pre-registered estimate, reported for every expiry
        d = float(np.exp(-rate * t))
        pf = parity_forward(g, spot, d)
        fwd_rows.append({"expiry": exp, "t": t, "regression_D": reg[1] if reg else np.nan,
                         "regression_implied_rate": -np.log(reg[1]) / t if reg else np.nan,
                         "regression_pairs": reg[2] if reg else 0, "tbill_D": d,
                         "forward": pf[0] if pf else np.nan, "forward_spread_3_strikes": pf[1] if pf else np.nan})
        if pf is None:
            dropped_expiries += 1
            continue
        rows.append(g.assign(t=t, f=pf[0], df=d))
    counts["expiries where the pre-registered regression D was in [0.9, 1.0]"] = int(
        sum(0.9 <= r["regression_D"] <= 1.0 for r in fwd_rows))
    counts["T-bill rate used (continuous) and its date"] = f"{rate:.5f} ({rate_date})"
    counts["expiries kept / dropped (no forward)"] = f"{len(rows)} / {dropped_expiries}"
    q = pd.concat(rows, ignore_index=True)
    q["call"] = q["side"] == "call"
    steps = [("out of the money", (q["call"] & (q["strike"] >= q["f"])) | (~q["call"] & (q["strike"] < q["f"]))),
             ("|ln K/F| <= 0.25", np.abs(np.log(q["strike"] / q["f"])) <= 0.25),
             ("bid > 0 and ask > bid", (q["bid"] > 0) & (q["ask"] > q["bid"])),
             ("relative spread <= 0.25", (q["ask"] - q["bid"]) / ((q["ask"] + q["bid"]) / 2) <= 0.25),
             ("open interest >= 100", q["openInterest"].fillna(0) >= 100)]
    for name, mask in steps:
        q = q[mask.loc[q.index]] if len(mask) != len(q) else q[mask]
        counts[f"after: {name}"] = len(q)
    q = q.rename(columns={"strike": "k"}).reset_index(drop=True)
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["iv"] = [implied_vol_black76(m, f, k, t, d, c)
               for m, f, k, t, d, c in zip(q["mid"], q["f"], q["k"], q["t"], q["df"], q["call"], strict=True)]
    counts["IV not solvable (dropped)"] = int(q["iv"].isna().sum())
    q = q.dropna(subset=["iv"]).reset_index(drop=True)
    counts["quotes calibrated"] = len(q)
    counts["expiries calibrated"] = int(q["expiry"].nunique())
    return q[["expiry", "t", "k", "f", "df", "call", "bid", "ask", "mid", "iv", "openInterest"]], counts, \
        pd.DataFrame(fwd_rows)


TOLERANCES = (1e-6, 1e-5, 1e-4)


def arbitrage(q: pd.DataFrame) -> dict:
    """Static-arbitrage counts on the market quotes; the plan's tolerance (1e-6 of the forward) first.

    The larger tolerances are descriptive: the median bid-ask spread is about 2e-4 of the forward.
    """
    out = {}
    for tol in TOLERANCES:
        sv = strike_violations(q, tol)
        if tol == TOLERANCES[0]:
            sv.to_csv(OUT / "arbitrage_strike.csv", index=False)
        out[f"tol {tol:g}"] = {"vertical_violations": int(sv["vertical"].sum()),
                               "butterfly_violations": int(sv["butterfly"].sum()),
                               "calendar_violations": calendar_violations(q, tol=tol),
                               "strike_triples_checked": int((sv["quotes"] - 2).clip(lower=0).sum())}
    out["median_spread_over_forward"] = float(((q["ask"] - q["bid"]) / q["f"]).median())
    return out


def smile_chart(q: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exps = sorted(q["expiry"].unique())
    pick = [exps[i] for i in np.unique(np.linspace(0, len(exps) - 1, 6).round().astype(int))]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True)
    for ax, exp in zip(axes.flat, pick, strict=False):
        g = q[q["expiry"] == exp].sort_values("k")
        m = np.log(g["k"] / g["f"])
        ax.plot(m, g["iv"], "o", ms=3, color="#555555", label="market (mid)")
        ax.plot(m, g["model_iv"], "-", color="#1f4e79", lw=1.4, label="Heston fit")
        ax.set_title(f"{exp}  ({g['t'].iloc[0] * 365:.0f} days)", fontsize=9)
        ax.set_xlabel("ln(K / F)", fontsize=8)
    axes[0, 0].set_ylabel("implied volatility")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("SPY implied volatility smiles and the Heston calibration", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--arbitrage-only", action="store_true", help="recompute the arbitrage checks, skip the fit")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.snapshot is None:
        raw, spot, val_date = fetch()
        args.snapshot = DATA / f"spy_chain_{val_date:%Y%m%d}.csv"
        raw.to_csv(args.snapshot, index=False)
        (DATA / f"{args.snapshot.stem}.meta.json").write_text(json.dumps(raw.attrs))
    global RATE
    RATE = tbill_rate()
    raw = pd.read_csv(args.snapshot)
    meta = json.loads((DATA / f"{args.snapshot.stem}.meta.json").read_text())
    spot, val_date = float(meta["spot"]), pd.Timestamp(meta["valuation_date"])

    q, counts, fwd = build_quotes(raw, spot, val_date)
    fwd.to_csv(OUT / "forwards.csv", index=False, float_format="%.6f")
    arb = arbitrage(q)
    if args.arbitrage_only:                 # recompute the checks only and update the stored summary
        path = OUT / "calibration_summary.json"
        summary = json.loads(path.read_text())
        summary["arbitrage"] = arb
        path.write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps(arb, indent=1))
        return 0

    t0 = time.time()
    fit = calibrate(q)
    secs = time.time() - t0
    q["model_iv"] = model_ivs(q, fit.params)
    q["error_vol_pts"] = 100 * (q["model_iv"] - q["iv"])
    by_exp = q.groupby("expiry").agg(t=("t", "first"), quotes=("k", "size"),
                                     rmse_vol_pts=("error_vol_pts", lambda e: float(np.sqrt(np.mean(e**2)))),
                                     mean_error_vol_pts=("error_vol_pts", "mean")).reset_index()
    by_exp.to_csv(OUT / "fit_by_expiry.csv", index=False, float_format="%.4f")
    # derived implied vols only: bid, ask and open interest (raw Yahoo data) stay in the git-ignored data/
    q[["expiry", "t", "k", "f", "df", "call", "iv", "model_iv", "error_vol_pts"]].to_csv(
        OUT / "quotes_fitted.csv", index=False, float_format="%.6g")
    smile_chart(q, OUT / "smiles.png")

    p = fit.params
    summary = {
        "valuation_date": str(val_date.date()), "spot": spot, "filter_counts": counts,
        "params": {"v0": p.v0, "kappa": p.kappa, "theta": p.theta, "sigma": p.sigma, "rho": p.rho},
        "feller_condition_holds": bool(p.feller),
        "iv_rmse_vol_pts": 100 * float(np.sqrt(np.mean((q["model_iv"] - q["iv"]) ** 2))),
        "acceptable_under_plan": bool(100 * np.sqrt(np.mean((q["model_iv"] - q["iv"]) ** 2)) < 2.0),
        "largest_errors": q.reindex(q["error_vol_pts"].abs().sort_values(ascending=False).index)
                           .head(5)[["expiry", "k", "call", "iv", "model_iv", "error_vol_pts"]]
                           .to_dict(orient="records"),
        "best_start": fit.start, "nfev": fit.nfev, "calibration_seconds": round(secs, 1),
        "arbitrage": arb,
    }
    (OUT / "calibration_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(by_exp.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
