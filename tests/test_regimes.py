import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.models.price_model import (
    MAX_SHOCK_SDS,
    PriceModelParams,
    _fat_tailed,
    fit,
    regime_probabilities,
    seasonal_mean,
    simulate,
)
from src.models.regimes import MIN_SIGMA_SHARE, fit_regimes, forward_backward, stationary_distribution

P2 = np.array([[0.98, 0.02], [0.05, 0.95]])     # calm lasts ~50 days, turbulent ~20
SIG2 = np.array([0.02, 0.07])


def markov_shocks(P, sigmas, n, seed):
    rng = np.random.default_rng(seed)
    states = np.empty(n, dtype=int)
    s = 0
    for t in range(n):
        s = rng.choice(len(P), p=P[s])
        states[t] = s
    return rng.normal(0, np.asarray(sigmas)[states]), states


def test_stationary_distribution_is_unchanged_by_one_step():

    pi = stationary_distribution(P2)

    assert np.allclose(pi @ P2, pi) and np.isclose(pi.sum(), 1)
    assert np.allclose(pi, [0.05 / 0.07, 0.02 / 0.07])


def density(x, sd, df):
    return stats.norm.pdf(x, 0, sd) if df is None else stats.t.pdf(x, df, 0, sd * np.sqrt((df - 2) / df))


@pytest.mark.parametrize("df", [None, 5.0])
def test_forward_backward_matches_brute_force_over_all_state_paths(df):

    resid = np.array([0.01, -0.09, 0.05, 0.002])
    start = np.array([0.6, 0.4])
    probs, moves, loglik = forward_backward(resid, SIG2, P2, start, df=df)

    total, true_probs, true_moves = 0.0, np.zeros((4, 2)), np.zeros((2, 2))
    for path in itertools.product(range(2), repeat=len(resid)):
        p = start[path[0]] * density(resid[0], SIG2[path[0]], df)
        for t in range(1, len(resid)):
            p *= P2[path[t - 1], path[t]] * density(resid[t], SIG2[path[t]], df)
        total += p
        for t, state in enumerate(path):
            true_probs[t, state] += p
        for i, j in zip(path, path[1:]):
            true_moves[i, j] += p

    assert np.isclose(loglik, np.log(total))
    assert np.allclose(probs, true_probs / total)     # each day's state, given all the days
    assert np.allclose(moves, true_moves / total)     # expected number of i -> j moves


def test_fit_regimes_recovers_volatilities_durations_and_states():

    resid, states = markov_shocks(P2, SIG2, 8000, seed=0)
    est = fit_regimes(resid, k=2)

    assert np.allclose(est["sigmas"], SIG2, rtol=0.05)
    durations = 1 / (1 - np.diag(est["P"]))
    assert np.allclose(durations, [50, 20], rtol=0.30)
    assert (est["probs"].argmax(axis=1) == states).mean() > 0.9
    assert np.allclose(est["probs"].sum(axis=1), 1)


# Fitting something the data doesn't have creeps along without settling, so stop it early.
@pytest.mark.filterwarnings("ignore:Regime fit did not converge")
def test_more_regimes_than_the_data_has_does_not_improve_bic():

    resid, _ = markov_shocks(P2, SIG2, 3000, seed=1)
    bic = {k: fit_regimes(resid, k=k, max_iter=100, n_starts=1)["bic"] for k in (1, 2, 3)}

    assert bic[2] < bic[1] - 100       # the real second regime is clearly worth it
    assert bic[3] > bic[2] + 10        # an extra, non-existent one is penalised


@pytest.mark.filterwarnings("ignore:Regime fit did not converge")
def test_fit_regimes_recovers_fat_tails_and_finds_none_in_normal_shocks():

    normal, states = markov_shocks(P2, SIG2, 5000, seed=0)
    t5 = np.random.default_rng(1).standard_t(5, 5000) * np.sqrt(3 / 5)      # sd 1
    fat = fit_regimes(t5 * SIG2[states], k=2, n_starts=1, fat_tails=True)
    thin = fit_regimes(normal, k=2, max_iter=300, n_starts=1, fat_tails=True)

    assert 4 < fat["df"] < 6.5 and thin["df"] > 25
    assert np.allclose(fat["sigmas"], SIG2, rtol=0.08)      # sds, not the t's scale
    assert np.allclose(1 / (1 - np.diag(fat["P"])), [50, 20], rtol=0.30)


def test_fat_tails_replace_a_spurious_extra_regime():

    _, states = markov_shocks(P2, SIG2, 4000, seed=0)
    resid = np.random.default_rng(1).standard_t(4, 4000) * np.sqrt(2 / 4) * SIG2[states]
    normal2, normal3 = (fit_regimes(resid, k=k, n_starts=1)["bic"] for k in (2, 3))

    assert normal3 < normal2                # normal shocks: a third regime that isn't there
    assert fit_regimes(resid, k=2, n_starts=1, fat_tails=True)["bic"] < normal3


@pytest.mark.parametrize("bad", [[], [0.01, np.nan, 0.02], [0.01, np.inf, 0.02], [0.03] * 50])
def test_fit_regimes_rejects_missing_or_constant_shocks(bad):

    with pytest.raises(ValueError, match="shocks"):
        fit_regimes(bad, k=2)


@pytest.mark.parametrize("fat_tails", [False, True])
def test_repeated_stale_shocks_do_not_collapse_a_regime(fat_tails):

    resid = np.random.default_rng(0).normal(0, 0.03, 500)
    resid[np.arange(500) % 5 < 3] = 0.0             # 60% of days unchanged
    est = fit_regimes(resid, k=3, n_starts=1, fat_tails=fat_tails)

    assert est["sigmas"].min() >= MIN_SIGMA_SHARE * resid.std() - 1e-12
    assert np.isfinite(est["loglik"]) and np.isfinite(est["probs"]).all()


def test_fit_regimes_warns_only_when_it_runs_out_of_iterations():

    resid, _ = markov_shocks(P2, SIG2, 1000, seed=0)

    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit_regimes(resid, k=2, n_starts=1, max_iter=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit_regimes(resid, k=2, n_starts=1)


BASE = dict(mu=np.log(3.0), a1=0.06, b1=0.02, a2=0.03, b2=-0.01, kappa=0.025,
            jump_prob=0.0, jump_mean=0.0, jump_sd=0.0)
REGIMES = PriceModelParams(**BASE, sigma=0.04, regime_sigmas=(0.02, 0.045, 0.11),
                           regime_transition=((0.985, 0.014, 0.001),
                                              (0.04, 0.95, 0.01),
                                              (0.02, 0.13, 0.85)))
DATES = pd.bdate_range("2000-01-03", periods=252 * 20)


def daily_shocks(prices, params):
    """The slow factor's shocks eps_t = x_t - phi x_t-1, one row per day after the first."""
    x = np.log(prices).sub(seasonal_mean(prices.index, params), axis=0)
    return x.iloc[1:].to_numpy() - params.phi * x.iloc[:-1].to_numpy()


def test_simulated_shocks_have_the_long_run_regime_volatility():

    paths = simulate(REGIMES, DATES[:2000], n_paths=200, seed=5)
    shocks = daily_shocks(paths, REGIMES)
    long_run_sd = np.sqrt(REGIMES.regime_shares @ np.array(REGIMES.regime_sigmas) ** 2)

    assert abs(shocks.std() - long_run_sd) / long_run_sd < 0.03
    assert pd.Series(shocks.ravel()).kurt() > 3     # a mix of regimes has fat tails


def test_first_shock_follows_one_transition_from_the_starting_regime():

    P, variances = np.array(REGIMES.regime_transition), np.array(REGIMES.regime_sigmas) ** 2
    for k in range(3):
        paths = simulate(REGIMES, DATES[:2], n_paths=200_000, seed=2, regime0=np.eye(3)[k])
        # regime0 is today's regime; tomorrow's shock comes from tomorrow's regime.
        expected = np.sqrt(P[k] @ variances)
        assert abs(daily_shocks(paths, REGIMES)[0].std() - expected) / expected < 0.015


def test_fit_with_regimes_recovers_the_regime_model():

    prices = simulate(REGIMES, DATES, n_paths=1, seed=3)[0]
    est = fit(prices, regimes=3)

    assert np.allclose(est.regime_sigmas, REGIMES.regime_sigmas, rtol=0.15)
    assert abs(est.half_life_days - REGIMES.half_life_days) / REGIMES.half_life_days < 0.25
    assert est.jump_prob == 0
    long_run_sd = np.sqrt(est.regime_shares @ np.array(est.regime_sigmas) ** 2)
    assert np.isclose(est.sigma, long_run_sd)
    assert np.allclose(est.regime_shares, REGIMES.regime_shares, atol=0.08)


def test_regime_probabilities_find_the_turbulent_stretch():

    idx = pd.bdate_range("2015-01-01", periods=1500)
    rng = np.random.default_rng(8)
    sd = np.where((np.arange(1500) >= 600) & (np.arange(1500) < 700), 0.11, 0.02)
    x = np.zeros(1500)
    for t in range(1, 1500):
        x[t] = REGIMES.phi * x[t - 1] + rng.normal(0, sd[t])
    prices = pd.Series(np.exp(seasonal_mean(idx, REGIMES) + x), index=idx)
    probs = regime_probabilities(prices, REGIMES)

    assert probs.iloc[620:690, 2].mean() > 0.8      # crisis inside the volatile stretch
    assert probs.iloc[100:500, 2].mean() < 0.05     # and not in the calm years
    assert np.allclose(probs.sum(axis=1), 1)


def test_regime_summary_reports_durations_shares_and_annual_volatility():

    two = PriceModelParams(**BASE, sigma=0.04, regime_sigmas=tuple(SIG2), regime_transition=tuple(map(tuple, P2)))
    d = two.to_dict()

    assert np.allclose(d["regime_durations_days"], [50, 20])
    assert np.allclose(d["regime_shares"], [5 / 7, 2 / 7])
    assert np.allclose(d["regime_annual_vols"], SIG2 * np.sqrt(252))


def shocked_prices(shock_day, n=300):
    """Quiet prices with one 40% move, on a known day, that then reverts at the model's speed."""
    idx = pd.bdate_range("2015-01-01", periods=n)
    shocks = np.random.default_rng(4).normal(0, 0.01, n)
    shocks[shock_day] = 0.40
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = REGIMES.phi * x[t - 1] + shocks[t]
    return pd.Series(np.exp(seasonal_mean(idx, REGIMES) + x), index=idx)


def test_regime_probabilities_put_a_shock_on_the_day_it_happened():

    probs = regime_probabilities(shocked_prices(150), REGIMES)

    assert probs[2].idxmax() == probs.index[150] and probs.iloc[150, 2] > 0.99


def test_regime_probabilities_handle_missing_and_unsorted_prices():

    prices = shocked_prices(150)
    gappy = prices.copy()
    gappy.iloc[40] = np.nan

    assert regime_probabilities(gappy, REGIMES).index.equals(prices.index.delete(40))
    pd.testing.assert_frame_equal(regime_probabilities(prices.iloc[::-1], REGIMES),
                                  regime_probabilities(prices, REGIMES))


FAT = PriceModelParams(**{**REGIMES.__dict__, "regime_df": 5.0})


def test_fat_tailed_simulation_keeps_the_volatility_but_has_more_extreme_moves():

    normal, fat = (daily_shocks(simulate(p, DATES[:2], n_paths=400_000, seed=2, regime0=[1, 0, 0]), p)[0]
                   for p in (REGIMES, FAT))

    assert abs(fat.std() / normal.std() - 1) < 0.02
    assert (np.abs(fat) > 0.10).mean() > 1.5 * (np.abs(normal) > 0.10).mean()
    assert np.abs(fat).max() <= MAX_SHOCK_SDS * 0.11 + 1e-9
    assert (np.sign(fat) == np.sign(normal)).all()          # same draws, only the size changes


def test_simulated_shock_is_capped_however_extreme_the_draw():

    capped = _fat_tailed(np.array([-30.0, -1.0, 0.0, 1.0, 30.0]), df=3.0)

    assert np.allclose(capped[[0, 4]], [-MAX_SHOCK_SDS, MAX_SHOCK_SDS])
    assert np.isclose(capped[1], -capped[3]) and capped[2] == 0


def test_fit_with_fat_tails_recovers_the_model_and_uses_it_for_probabilities():

    prices = simulate(FAT, DATES, n_paths=1, seed=3)[0]
    est = fit(prices, regimes=3, fat_tails=True)

    assert 3.5 < est.regime_df < 7.5
    assert np.allclose(est.regime_sigmas, FAT.regime_sigmas, rtol=0.20)
    assert est.to_dict()["regime_df"] == est.regime_df
    normal = PriceModelParams(**{**est.__dict__, "regime_df": None})
    assert not np.allclose(regime_probabilities(prices, est), regime_probabilities(prices, normal), atol=0.05)


def test_fat_tails_without_regimes_is_an_error():

    with pytest.raises(ValueError, match="regimes"):
        fit(simulate(REGIMES, DATES[:600], n_paths=1, seed=3)[0], fat_tails=True)
