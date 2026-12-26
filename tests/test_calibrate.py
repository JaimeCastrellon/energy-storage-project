import numpy as np
import pandas as pd
import pytest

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


def test_january_april_gap_comes_from_prices_not_the_fitted_curve():

    idx = pd.bdate_range("2015-01-01", "2018-12-31")
    level = np.where(idx.month == 1, 4.0, np.where(idx.month == 4, 2.5, 3.0))
    prices = pd.Series(level, index=idx) * np.where(np.arange(len(idx)) % 2, 1.01, 0.99)
    other_curve = PriceModelParams(**{**TRUE.__dict__, "a1": 0.3, "b2": 0.2})

    gap = path_stats(prices, TRUE)["jan_minus_apr_log"]

    assert abs(gap - np.log(4.0 / 2.5)) < 0.002
    assert np.isclose(path_stats(prices, other_curve)["jan_minus_apr_log"], gap, rtol=0, atol=1e-12)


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


@pytest.mark.parametrize("test_start", ["1999-01-01", "2000-02-01", "2003-01-01", "2005-06-01", "2030-01-01"])
def test_main_rejects_a_test_date_without_enough_data_on_both_sides(tmp_path, capsys, test_start):

    idx = pd.bdate_range("2000-01-03", periods=252 * 6)     # ends in October 2005
    prices = simulate(TRUE, idx, n_paths=1, seed=4)[0].rename("henry_hub_usd_mmbtu")
    prices.to_frame().to_parquet(tmp_path / "prices.parquet")

    with pytest.raises(SystemExit):
        main(["--prices", str(tmp_path / "prices.parquet"), "--start", "2000-01-01",
              "--test-start", test_start, "--out", str(tmp_path / "out"), "--paths", "20",
              "--model", "one"])

    assert "--test-start" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()      # stopped before fitting or writing anything
