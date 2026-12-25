import numpy as np
import pandas as pd

from src.models.calibrate import main, path_stats, validate
from src.models.price_model import PriceModelParams, fit, simulate

TRUE = PriceModelParams(mu=np.log(3.0), a1=0.06, b1=0.02, a2=0.03, b2=-0.01,
                        kappa=0.025, sigma=0.03, jump_prob=0.01, jump_mean=0.15, jump_sd=0.10)


def test_path_stats_basic_values():

    idx = pd.bdate_range("2020-01-01", periods=500)
    prices = pd.Series(np.exp(np.random.default_rng(0).normal(1, 0.1, 500)), index=idx)
    stats = path_stats(prices, TRUE)

    assert stats["price_p05"] < stats["price_median"] < stats["price_p95"] <= stats["price_max"]
    assert 0 <= stats["share_moves_over_10pct"] <= 1


def test_data_generated_by_the_model_looks_typical_in_validation():

    idx = pd.bdate_range("2000-01-03", periods=252 * 15)
    prices = simulate(TRUE, idx, n_paths=1, seed=21)[0]
    table = validate(prices, fit(prices), n_paths=200, seed=1)

    # A correctly specified model should not put the real history in the extreme tails.
    assert set(table.columns) >= {"real", "sim_p05", "sim_median", "sim_p95", "real_percentile"}
    assert table["real_percentile"].between(0.01, 0.99).all()


def test_main_writes_in_sample_and_out_of_sample_results(tmp_path):

    idx = pd.bdate_range("2000-01-03", periods=252 * 12)
    prices = simulate(TRUE, idx, n_paths=1, seed=4)[0].rename("henry_hub_usd_mmbtu")
    prices.to_frame().to_parquet(tmp_path / "prices.parquet")

    main(["--prices", str(tmp_path / "prices.parquet"), "--start", "2000-01-01",
          "--test-start", "2008-01-01", "--out", str(tmp_path / "out"), "--paths", "50",
          "--model", "one"])

    out = tmp_path / "out"
    assert {"params_one_factor.json", "validation_one_factor.csv", "price_model_one_factor.png",
            "validation_one_factor_out_of_sample.csv"} <= {f.name for f in out.iterdir()}
    oos = pd.read_csv(out / "validation_one_factor_out_of_sample.csv", index_col=0)
    assert oos["real_percentile"].between(0, 1).all()
