"""Calibrate the gas price model to Henry Hub data and check it against history.

    python -m src.models.calibrate \
        --prices data/processed/henry_hub_daily_1997-01-01_to_2026-12-11.parquet \
        --start 2010-01-01 --test-start 2020-01-01 --out results/price_model

Fits the one-factor and two-factor (with spikes) models and writes, for each,
params_<model>.json, validation_<model>.csv and price_model_<model>.png. The check: simulate
many histories of the same length and see whether the real one looks like a typical
simulated one.

That check is in-sample (the model has seen the history it is judged on), which flatters
it. With --test-start the model is also fitted only on the years before that date and
judged on the years from it, written to validation_<model>_out_of_sample.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.price_model import TRADING_DAYS_PER_YEAR, fit, fit_ar1, seasonal_mean, simulate

# Least history on each side of --test-start. Fitting needs more: on simulated histories with a
# 64-day half-life, the median estimate is 27 days from 2 years of data and 48 from 5. A short
# judging period only makes the check less sensitive.
MIN_FIT_YEARS, MIN_JUDGE_YEARS = 5, 2


def path_stats(prices: pd.Series, params) -> dict:
    """Summary statistics used to compare real and simulated price histories."""
    log_p = np.log(prices)
    r = log_p.diff().dropna()
    x = log_p.to_numpy() - seasonal_mean(prices.index, params)
    phi, _ = fit_ar1(x - x.mean())
    monthly = log_p.groupby(prices.index.month).mean()
    return {
        "daily_vol": r.std(),
        "kurtosis": r.kurt(),
        "share_moves_over_10pct": (r.abs() > 0.10).mean(),
        "half_life_days": np.log(2) / -np.log(phi) if 0 < phi < 1 else np.nan,
        "price_p05": prices.quantile(0.05),
        "price_median": prices.median(),
        "price_p95": prices.quantile(0.95),
        "price_max": prices.max(),
        "jan_minus_apr_log": monthly.get(1, np.nan) - monthly.get(4, np.nan),
    }


def validate(prices: pd.Series, params, n_paths: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Real statistics vs the 5th/50th/95th percentile across simulated histories."""
    x0 = float(np.log(prices.iloc[0]) - seasonal_mean(prices.index[:1], params)[0])
    sims = simulate(params, prices.index, n_paths=n_paths, x0=x0, seed=seed)
    sim_stats = pd.DataFrame([path_stats(sims[c], params) for c in sims.columns])
    real = pd.Series(path_stats(prices, params))
    table = pd.DataFrame({
        "real": real,
        "sim_p05": sim_stats.quantile(0.05),
        "sim_median": sim_stats.median(),
        "sim_p95": sim_stats.quantile(0.95),
    })
    # Where does the real value fall among simulated ones? 0.5 = typical; <0.05 or >0.95 = misfit.
    table["real_percentile"] = [(sim_stats[k] < real[k]).mean() for k in table.index]
    return table


def plot(prices: pd.Series, params, out: Path, name: str = "model", seed: int = 1) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 11))

    # 1. Real history with its seasonal mean.
    ax = axes[0]
    ax.plot(prices.index, prices, lw=0.8, label="Henry Hub spot")
    ax.plot(prices.index, np.exp(seasonal_mean(prices.index, params)), lw=1.2, label="Model seasonal mean")
    ax.set_yscale("log")
    ax.set_title("Henry Hub daily spot price and fitted seasonal mean")
    ax.set_ylabel("$/MMBtu (log scale)")
    ax.legend()

    # 2. Three simulated histories next to the real one.
    ax = axes[1]
    x0 = float(np.log(prices.iloc[0]) - seasonal_mean(prices.index[:1], params)[0])
    sims = simulate(params, prices.index, n_paths=3, x0=x0, seed=seed)
    ax.plot(prices.index, prices, lw=0.8, color="black", label="Real")
    for c in sims.columns:
        ax.plot(sims.index, sims[c], lw=0.6, alpha=0.7, label=f"Simulated {c + 1}")
    ax.set_yscale("log")
    ax.set_title("Real history vs simulated histories (same model, different random draws)")
    ax.set_ylabel("$/MMBtu (log scale)")
    ax.legend(ncol=4, fontsize=8)

    # 3. One-year fan chart from the last real price.
    ax = axes[2]
    future = pd.bdate_range(prices.index[-1], periods=253)
    x_last = float(np.log(prices.iloc[-1]) - seasonal_mean(prices.index[-1:], params)[0])
    fan = simulate(params, future, n_paths=5000, x0=x_last, seed=seed)
    q = fan.quantile([0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T
    ax.fill_between(q.index, q[0.05], q[0.95], alpha=0.2, label="5-95%")
    ax.fill_between(q.index, q[0.25], q[0.75], alpha=0.4, label="25-75%")
    ax.plot(q.index, q[0.5], lw=1.2, label="Median")
    ax.set_title(f"Simulated one-year price distribution from {prices.index[-1]:%Y-%m-%d}")
    ax.set_ylabel("$/MMBtu")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out / f"price_model_{name}.png", dpi=130)
    plt.close(fig)


def _rounded(params, digits: int) -> dict:
    """Parameters for JSON output: numbers rounded (also inside lists), None kept as null."""
    def rnd(v):
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            return [rnd(e) for e in v]
        return round(float(v), digits)
    return {k: rnd(v) for k, v in params.to_dict().items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate and validate the gas price model.")
    ap.add_argument("--prices", required=True, help="Processed Henry Hub parquet")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="results/price_model")
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--model", choices=["one", "two", "both"], default="both",
                    help="one = slow factor only, two = slow + spike factor")
    ap.add_argument("--test-start", default=None,
                    help="also fit before this date and validate from it (out of sample)")
    args = ap.parse_args(argv)

    prices = pd.read_parquet(args.prices).iloc[:, 0].loc[args.start:args.end]
    if args.test_start:
        before = int((prices.index < pd.Timestamp(args.test_start)).sum())
        after = len(prices) - before
        need_fit, need_judge = (y * TRADING_DAYS_PER_YEAR for y in (MIN_FIT_YEARS, MIN_JUDGE_YEARS))
        if before < need_fit or after < need_judge:
            ap.error(f"--test-start {args.test_start} leaves {before} trading days to fit on and "
                     f"{after} to judge on; needs at least {need_fit} (about {MIN_FIT_YEARS} years) "
                     f"and {need_judge} (about {MIN_JUDGE_YEARS} years)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Calibrated on {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} ({len(prices)} days)")

    names = {"one": ["one_factor"], "two": ["two_factor"], "both": ["one_factor", "two_factor"]}[args.model]
    for name in names:
        params = fit(prices, spikes=(name == "two_factor"))
        (out / f"params_{name}.json").write_text(json.dumps(_rounded(params, 6), indent=2) + "\n")
        table = validate(prices, params, n_paths=args.paths)
        table.to_csv(out / f"validation_{name}.csv")
        plot(prices, params, out, name)
        print(f"\n=== {name} ===")
        print(json.dumps(_rounded(params, 4), indent=2))
        print(table.round(4).to_string())

        if args.test_start:
            train = prices.loc[prices.index < pd.Timestamp(args.test_start)]
            test = prices.loc[args.test_start:]
            oos = validate(test, fit(train, spikes=(name == "two_factor")), n_paths=args.paths)
            oos.to_csv(out / f"validation_{name}_out_of_sample.csv")
            print(f"\n--- {name}, fitted {train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d}, "
                  f"judged on {test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d} ---")
            print(oos.round(4).to_string())


if __name__ == "__main__":
    main()
