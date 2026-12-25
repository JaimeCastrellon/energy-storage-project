import numpy as np
import pandas as pd
import pytest

from src.models.price_model import (
    PriceModelParams,
    fit,
    fit_ar1,
    fit_jump_mixture,
    is_winter,
    seasonal_mean,
    simulate,
    split_jumps,
    split_spikes,
)

TRUE = PriceModelParams(mu=np.log(3.0), a1=0.06, b1=0.02, a2=0.03, b2=-0.01,
                        kappa=0.025, sigma=0.03, jump_prob=0.01, jump_mean=0.15, jump_sd=0.10)
DATES = pd.bdate_range("2000-01-03", periods=252 * 40)


def test_seasonal_mean_repeats_every_year_and_has_expected_shape():

    params = PriceModelParams(mu=1.0, a1=0.1, b1=0.0, a2=0.0, b2=0.0,
                              kappa=0.02, sigma=0.0, jump_prob=0.0, jump_mean=0.0, jump_sd=0.0)
    f = seasonal_mean(pd.to_datetime(["2021-01-01", "2022-01-01", "2021-07-02"]), params)

    assert np.isclose(f[0], 1.1) and np.isclose(f[1], 1.1)  # same day each year, cos peak
    assert np.isclose(f[2], 0.9, atol=1e-3)                  # half a year later, trough


def test_ar1_recovers_phi_and_residuals():

    rng = np.random.default_rng(0)
    x = np.zeros(20_000)
    for t in range(1, len(x)):
        x[t] = 0.95 * x[t - 1] + rng.normal()
    phi, resid = fit_ar1(x)

    assert abs(phi - 0.95) < 0.005
    assert np.isclose(resid.std(), 1.0, atol=0.02)


def test_split_jumps_finds_planted_outliers():

    rng = np.random.default_rng(1)
    resid = rng.normal(0, 1, 5000)
    planted = rng.choice(5000, 25, replace=False)
    resid[planted] += 10
    jumps = split_jumps(resid, threshold=4)

    assert jumps[planted].all()
    assert jumps.sum() <= 30  # very few false positives


def test_simulate_is_reproducible_and_positive():

    a = simulate(TRUE, DATES[:300], n_paths=5, seed=42)
    b = simulate(TRUE, DATES[:300], n_paths=5, seed=42)

    assert a.shape == (300, 5) and (a > 0).all().all()
    pd.testing.assert_frame_equal(a, b)


def test_simulate_mean_reverts_to_seasonal_mean():

    no_jumps = PriceModelParams(**{**TRUE.__dict__, "jump_prob": 0.0})
    paths = simulate(no_jumps, DATES[:600], n_paths=2000, x0=1.0, seed=3)  # start far above
    deviation = np.log(paths).sub(seasonal_mean(DATES[:600], no_jumps), axis=0).mean(axis=1)

    assert np.isclose(deviation.iloc[0], 1.0)
    # after one half-life the average deviation has roughly halved
    hl = int(round(no_jumps.half_life_days))
    assert 0.4 < deviation.iloc[hl] < 0.6
    assert abs(deviation.iloc[-1]) < 0.05


def test_fit_recovers_known_parameters_from_simulated_prices():

    prices = simulate(TRUE, DATES, n_paths=1, seed=7)[0]
    est = fit(prices)

    assert abs(est.mu - TRUE.mu) < 0.05
    # ~180 independent observations at this half-life: seasonal se ~0.015, allow 3 se
    assert abs(est.a1 - TRUE.a1) < 0.045 and abs(est.a2 - TRUE.a2) < 0.045
    assert abs(est.half_life_days - TRUE.half_life_days) / TRUE.half_life_days < 0.25
    assert abs(est.sigma - TRUE.sigma) / TRUE.sigma < 0.05
    assert abs(est.jump_prob - TRUE.jump_prob) / TRUE.jump_prob < 0.35
    assert abs(est.jump_mean - TRUE.jump_mean) < 0.05


def test_fit_rejects_non_positive_prices():

    idx = pd.bdate_range("2020-01-01", periods=500)
    with pytest.raises(ValueError, match="positive"):
        fit(pd.Series(np.r_[np.ones(499), 0.0], index=idx))


def test_jump_mixture_recovers_small_and_large_jumps():

    rng = np.random.default_rng(5)
    n = 50_000
    resid = rng.normal(0, 0.03, n)
    is_jump = rng.random(n) < 0.02
    resid[is_jump] += rng.normal(0.10, 0.08, is_jump.sum())  # many jumps are small
    mix = fit_jump_mixture(resid)

    assert abs(mix["p"] - 0.02) < 0.004
    assert abs(mix["m"] - 0.10) < 0.015
    assert abs(mix["sigma"] - 0.03) < 0.001


def test_fitted_level_is_not_lifted_by_upward_jumps():

    est = fit(simulate(TRUE, DATES, n_paths=1, seed=11)[0])

    # without the correction mu would be ~ TRUE.mu + p*m/(1-phi) = TRUE.mu + 0.06
    assert abs(est.mu - TRUE.mu) < 0.03


SPIKY = PriceModelParams(mu=np.log(3.0), a1=0.06, b1=0.02, a2=0.03, b2=-0.01, kappa=0.025,
                         sigma=0.03, jump_prob=0.005, jump_mean=0.0, jump_sd=0.10,
                         spike_prob=0.012, spike_floor=0.15, spike_mean=0.35, spike_kappa=0.5,
                         spike_prob_off=0.012)


def test_split_spikes_takes_needles_and_leaves_level_shifts():

    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.02, 400)
    x[100:104] += [1.0, 0.5, 0.25, 0.12]      # needle: up then fast decay
    x[250:] += 0.6                             # permanent level shift
    y, floor = split_spikes(x)

    assert (y[100:104] > 0).all() and np.isclose(y[100], 1.0, atol=0.06)
    assert (y[250:262] == 0).all()             # the shift is not a spike
    assert floor.shape == x.shape and 0 < floor.min() and floor.max() < 0.2


def test_split_spikes_adapts_its_threshold_to_quiet_and_noisy_years():

    rng = np.random.default_rng(6)
    x = np.r_[rng.normal(0, 0.02, 1500), rng.normal(0, 0.06, 1500)]   # noise triples
    x[700:703] += [0.18, 0.09, 0.045]        # small needle in the quiet years (9 sds)
    x[2200:2203] += [0.60, 0.30, 0.15]       # big needle in the noisy years (10 sds)
    y, floor = split_spikes(x)

    assert y[700] > 0 and y[2200] > 0          # both needles found
    assert floor[2200] > 2 * floor[700]       # the threshold rose with the noise
    false = (y > 0) & ~np.isin(np.arange(len(x)), np.r_[700:703, 2200:2203])
    assert false.sum() <= 5                   # noisy years aren't read as spikes


def test_spikes_add_large_upward_moves_and_positive_skew():

    no_spikes = np.log(simulate(TRUE, DATES[:5000], n_paths=1, seed=2)[0]).diff().dropna()
    spiky = np.log(simulate(SPIKY, DATES[:5000], n_paths=1, seed=2)[0]).diff().dropna()

    assert TRUE.spike_prob == 0
    assert spiky.max() > no_spikes.max() + 0.3   # needles jump far more than normal moves
    assert spiky.skew() > 1                      # moves are lopsided upward


def test_same_seed_gives_same_shocks_so_models_differ_only_by_spikes():

    no_spikes = PriceModelParams(**{**SPIKY.__dict__, "spike_prob": 0.0, "spike_prob_off": 0.0})
    plain = np.log(simulate(no_spikes, DATES[:3000], n_paths=50, seed=9))
    spiky = np.log(simulate(SPIKY, DATES[:3000], n_paths=50, seed=9))
    extra = (spiky - plain).to_numpy()           # should be the spike factor Y alone

    # Y either just decays (K = 0) or takes a new spike of at least the floor.
    k = extra[1:] - SPIKY.phi_spike * extra[:-1]
    new = k > 1e-9
    assert np.allclose(k[~new], 0, atol=1e-9)
    assert (k[new] >= SPIKY.spike_floor - 1e-9).all()
    assert abs(new.mean() - SPIKY.spike_prob) < 0.002


def test_fit_with_spikes_recovers_spike_and_slow_factor():

    est = fit(simulate(SPIKY, DATES, n_paths=1, seed=1)[0], spikes=True)
    true_hl = np.log(2) / SPIKY.spike_kappa

    assert abs(est.half_life_days - SPIKY.half_life_days) / SPIKY.half_life_days < 0.15
    assert abs(est.to_dict()["spike_half_life_days"] - true_hl) / true_hl < 0.25
    assert abs(est.spike_prob - SPIKY.spike_prob) / SPIKY.spike_prob < 0.30
    true_size = SPIKY.spike_floor + SPIKY.spike_mean
    assert abs((est.spike_floor + est.spike_mean) - true_size) / true_size < 0.25
    assert abs(est.mu - SPIKY.mu) < 0.04


WINTRY = PriceModelParams(**{**SPIKY.__dict__, "spike_prob": 0.025, "spike_prob_off": 0.002})


def test_simulated_spikes_follow_the_winter_and_off_season_rates():

    calm = PriceModelParams(**{**WINTRY.__dict__, "spike_prob": 0.0, "spike_prob_off": 0.0})
    extra = (np.log(simulate(WINTRY, DATES, n_paths=20, seed=3))
             - np.log(simulate(calm, DATES, n_paths=20, seed=3))).to_numpy()
    new = (extra[1:] - WINTRY.phi_spike * extra[:-1]) > 1e-9
    winter = is_winter(DATES[1:])

    assert abs(new[winter].mean() - 0.025) < 0.002
    assert abs(new[~winter].mean() - 0.002) < 0.0005


def test_fit_recovers_winter_and_off_season_spike_rates():

    est = fit(simulate(WINTRY, DATES, n_paths=1, seed=1)[0], spikes=True)

    assert abs(est.spike_prob - 0.025) / 0.025 < 0.30
    assert est.spike_prob_off < 0.25 * est.spike_prob
    assert abs(est.to_dict()["spikes_per_year"] - WINTRY.to_dict()["spikes_per_year"]) < 1.5


def test_fitted_seasonal_mean_is_not_lifted_by_winter_spikes():

    jan, jul = pd.to_datetime(["2021-01-15", "2021-07-15"])

    def winter_gap(p):
        return seasonal_mean([jan], p)[0] - seasonal_mean([jul], p)[0]

    # One history is too noisy (sd ~0.03), so average the error over several. Left in the
    # seasonal fit, winter spikes widen the Jan-Jul gap by ~0.04 on average (~0.01 without).
    errors = [winter_gap(fit(simulate(WINTRY, DATES, n_paths=1, seed=s)[0], spikes=True))
              - winter_gap(WINTRY) for s in range(16)]
    assert abs(np.mean(errors)) < 0.017


def test_one_factor_fit_on_spiky_data_badly_understates_half_life():

    prices = simulate(SPIKY, DATES, n_paths=1, seed=1)[0]
    one = fit(prices)
    two = fit(prices, spikes=True)

    # Without a spike factor, the whole price must revert as fast as the needles do.
    assert one.half_life_days < 0.5 * SPIKY.half_life_days
    assert abs(two.half_life_days - SPIKY.half_life_days) / SPIKY.half_life_days < 0.15


def test_spike_half_life_is_reported_only_when_the_model_has_spikes():

    assert TRUE.to_dict()["spike_half_life_days"] is None
    assert np.isclose(SPIKY.to_dict()["spike_half_life_days"], np.log(2) / 0.5)
