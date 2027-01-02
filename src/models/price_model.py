"""Seasonal mean-reverting jump model for daily natural gas prices.

Model (one step = one trading day):

    log S_t = f(t) + X_t + Y_t
    f(t)    = mu + a1 cos(2 pi u) + b1 sin(2 pi u) + a2 cos(4 pi u) + b2 sin(4 pi u)
    X_t+1   = phi X_t + sigma eps_t + J_t        (eps ~ N(0, 1))
    sigma   = sigma_k in volatility regime k        (regimes, optional)
    Y_t+1   = phi_s Y_t + K_t                    (spike factor, optional)

- f(t) is the seasonal mean of the log price; u is the fraction of the calendar year.
- X_t is the deviation from it. phi = exp(-kappa) < 1 pulls X back toward 0 (mean
  reversion): this is the exact daily discretisation of an Ornstein-Uhlenbeck process.
- J_t is a jump: with probability `jump_prob` per day, a N(jump_mean, jump_sd) shock that
  then decays at the same rate as any other deviation.
- Y_t is the spike factor: zero most days; with probability `spike_prob` in winter
  (Nov-Mar) and `spike_prob_off` the rest of the year, it jumps UP by
  K_t = spike_floor + Exponential(spike_mean), then decays fast (phi_s = exp(-spike_kappa),
  a half-life of days rather than weeks). This reproduces needle-like price spikes
  (Uri 2021, Jan 2026) that one slow factor can't. Spikes are cold-weather events (46 of 47
  Henry Hub spike jumps since 2010 fell in Nov-Mar), hence the separate winter rate.
  With both spike probabilities 0 the model is the one-factor model above.
- Volatility regimes (optional): the shock size sigma depends on a hidden Markov state
  (e.g. calm / normal / crisis) that switches with probabilities `regime_transition`.
  Gas volatility clusters: since 2010 the market has spent stretches of months at ~2% daily
  vol and others at ~4%, with bursts of days above 10%. One constant sigma averages these,
  and a jump component then mistakes the turbulent days for "jumps". With regimes, jumps
  are switched off and the crisis state carries the large moves. With `fat_tails` the shocks
  within a regime are Student-t (`regime_df` degrees of freedom) instead of normal.

Calibration:
1. Fit f(t) by least squares on log prices.
2. Regress X_t+1 on X_t to get phi (so kappa and the half-life).
3. Split the regression residuals into ordinary shocks and jumps with an EM mixture;
   sigma comes from the ordinary shocks, the jump parameters from the rest.
With spikes: after step 1, short-lived excursions far above the local (rolling-median)
level are separated into Y and their frequency, size and decay are fitted; step 1 is
then repeated without them, and steps 2-3 run on what remains (X).
With regimes: step 3 instead fits K volatility regimes to the residuals (see regimes.py).
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr, stdtrit

from src.models.regimes import fit_regimes, forward_backward, stationary_distribution

TRADING_DAYS_PER_YEAR = 252
MAX_SHOCK_SDS = 10.0  # cap on simulated fat-tailed shocks, in sds of the day's regime
SPIKE_THRESHOLD = 4.0  # robust sds above the local median that mark a spike day
WINTER_MONTHS = (11, 12, 1, 2, 3)  # heating season: spike_prob applies, else spike_prob_off


@dataclass
class PriceModelParams:
    mu: float
    a1: float
    b1: float
    a2: float
    b2: float
    kappa: float          # mean-reversion speed per trading day
    sigma: float          # daily sd of ordinary shocks to log price
    jump_prob: float      # probability of a jump on a given day
    jump_mean: float      # mean jump size in log price
    jump_sd: float        # sd of jump size
    spike_prob: float = 0.0     # probability a spike starts on a given winter day
    spike_floor: float = 0.0    # minimum spike size (log price): the detection threshold
    spike_mean: float = 0.0     # mean size above the floor (exponential)
    spike_kappa: float = 1.0    # spike decay speed per trading day
    spike_prob_off: float = 0.0  # probability a spike starts on a given Apr-Oct day
    regime_sigmas: tuple = ()    # daily shock sd in each volatility regime, calm to crisis
    regime_transition: tuple = ()  # rows: today's regime, columns: tomorrow's (probabilities)
    regime_df: float | None = None  # Student-t degrees of freedom of the shocks (None = normal)

    @property
    def has_spikes(self) -> bool:
        return self.spike_prob > 0 or self.spike_prob_off > 0

    @property
    def n_regimes(self) -> int:
        return len(self.regime_sigmas)

    @property
    def regime_shares(self) -> np.ndarray:
        """Long-run share of days spent in each regime."""
        return stationary_distribution(np.array(self.regime_transition))

    def spike_prob_on(self, dates) -> np.ndarray:
        """Spike probability on each date (winter or off-season rate)."""
        return np.where(is_winter(dates), self.spike_prob, self.spike_prob_off)

    @property
    def phi_spike(self) -> float:
        return float(np.exp(-self.spike_kappa))

    @property
    def phi(self) -> float:
        return float(np.exp(-self.kappa))

    @property
    def half_life_days(self) -> float:
        return float(np.log(2) / self.kappa)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["half_life_days"] = self.half_life_days
        d["annual_vol"] = self.sigma * np.sqrt(TRADING_DAYS_PER_YEAR)
        d["regime_sigmas"] = list(self.regime_sigmas)
        d["regime_transition"] = [list(row) for row in self.regime_transition]
        if self.n_regimes:
            P = np.array(self.regime_transition)
            d["regime_annual_vols"] = list(np.array(self.regime_sigmas) * np.sqrt(TRADING_DAYS_PER_YEAR))
            d["regime_durations_days"] = list(1 / (1 - np.diag(P)))
            d["regime_shares"] = list(self.regime_shares)
        d["jumps_per_year"] = self.jump_prob * TRADING_DAYS_PER_YEAR
        winter_share = len(WINTER_MONTHS) / 12
        d["spikes_per_year"] = TRADING_DAYS_PER_YEAR * (
            winter_share * self.spike_prob + (1 - winter_share) * self.spike_prob_off)
        d["spike_half_life_days"] = float(np.log(2) / self.spike_kappa) if self.has_spikes else None
        return d


def is_winter(dates) -> np.ndarray:
    return pd.DatetimeIndex(dates).month.isin(WINTER_MONTHS)


def _year_fraction(dates) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    days_in_year = np.where(dates.is_leap_year, 366.0, 365.0)
    return (dates.day_of_year.to_numpy() - 1) / days_in_year


def _seasonal_design(dates) -> np.ndarray:
    u = _year_fraction(dates)
    w = 2 * np.pi * u
    return np.column_stack([np.ones_like(u), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])


def seasonal_mean(dates, params: PriceModelParams) -> np.ndarray:
    """f(t): the seasonal mean of log price on each date."""
    coef = np.array([params.mu, params.a1, params.b1, params.a2, params.b2])
    return _seasonal_design(dates) @ coef


def fit_seasonal(log_prices: pd.Series) -> np.ndarray:
    """Least-squares coefficients [mu, a1, b1, a2, b2] of the seasonal mean."""
    coef, *_ = np.linalg.lstsq(_seasonal_design(log_prices.index), log_prices.to_numpy(), rcond=None)
    return coef


def fit_ar1(x: np.ndarray) -> tuple[float, np.ndarray]:
    """phi from regressing x[t+1] on x[t] (no intercept: x is already de-meaned), plus residuals."""
    prev, nxt = x[:-1], x[1:]
    phi = float(prev @ nxt / (prev @ prev))
    return phi, nxt - phi * prev


def split_jumps(resid: np.ndarray, threshold: float = 4.0, max_iter: int = 50) -> np.ndarray:
    """Boolean mask of jump days: residuals beyond `threshold` x the sd of non-jump residuals.

    Iterates because the jumps themselves inflate the sd estimate.
    """
    jumps = np.zeros(len(resid), dtype=bool)
    for _ in range(max_iter):
        sd = resid[~jumps].std()
        new = np.abs(resid - resid[~jumps].mean()) > threshold * sd
        if (new == jumps).all():
            break
        jumps = new
    return jumps


def fit_jump_mixture(resid: np.ndarray, threshold: float = 4.0, max_iter: int = 500,
                     tol: float = 1e-10) -> dict:
    """Fit resid = c + sigma*eps + J as a two-component normal mixture with EM.

    Normal days:  N(c, sigma^2)                with probability 1 - p
    Jump days:    N(c + m, sigma^2 + s^2)      with probability p

    A hard threshold misses small jumps and overstates the average jump; EM instead gives
    each day a probability of being a jump. The threshold split only provides a start.
    """
    jumps = split_jumps(resid, threshold)
    if jumps.sum() < 2:
        return {"c": float(resid.mean()), "sigma": float(resid.std()), "p": 0.0, "m": 0.0, "s": 0.0}
    c, sigma = resid[~jumps].mean(), resid[~jumps].std()
    p = jumps.mean()
    m, s = resid[jumps].mean() - c, max(resid[jumps].std(), sigma)

    def normal_pdf(x, mean, sd):
        return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

    prev_ll = -np.inf
    for _ in range(max_iter):
        sd_jump = np.sqrt(sigma**2 + s**2)
        w0 = (1 - p) * normal_pdf(resid, c, sigma)
        w1 = p * normal_pdf(resid, c + m, sd_jump)
        total = w0 + w1
        ll = np.log(total).sum()
        g = w1 / total                       # probability each day is a jump day
        p = g.mean()
        # Means: c from normal days, c + m from jump days.
        c = ((1 - g) @ resid) / (1 - g).sum()
        m = (g @ resid) / g.sum() - c
        sigma = np.sqrt(((1 - g) @ (resid - c) ** 2) / (1 - g).sum())
        var_jump = (g @ (resid - c - m) ** 2) / g.sum()
        s = np.sqrt(max(var_jump - sigma**2, 1e-12))
        if ll - prev_ll < tol:
            break
        prev_ll = ll
    return {"c": float(c), "sigma": float(sigma), "p": float(p), "m": float(m), "s": float(s)}


def split_spikes(x: np.ndarray, window: int = 21, threshold: float = SPIKE_THRESHOLD,
                 max_length: int = 10, scale_window: int = TRADING_DAYS_PER_YEAR
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Separate short-lived upward spikes from a deviation series.

    A day is in a spike when x is more than `threshold` robust sds above the rolling median
    of the surrounding `window` days. Runs longer than `max_length` days are level shifts,
    not spikes, and are left alone. Returns (Y, floor): Y holds the spike part (the excess
    over the local median) on spike days and 0 elsewhere; floor is each day's detection
    threshold in log-price units.

    The robust sd is measured over a rolling `scale_window` (one year by default), not the
    whole sample: day-to-day noise has roughly doubled since 2020, and one sd for all years
    flags ordinary 2020s noise as spikes while missing smaller spikes in quiet years.
    """
    s = pd.Series(x)
    local = s.rolling(window, center=True, min_periods=window // 4).median().to_numpy()
    excess = x - local
    abs_dev = pd.Series(np.abs(excess))
    mad = abs_dev.rolling(scale_window, center=True, min_periods=scale_window // 4).median()
    floor = threshold * 1.4826 * mad.bfill().ffill().to_numpy()
    flagged = excess > floor

    # Once a spike is found, follow its decay until it is back within one robust sd of the
    # local level; otherwise the tail left in X looks like a sudden drop (a fake jump).
    tail = floor / threshold
    y = np.zeros_like(x)
    i = 0
    while i < len(x):
        if flagged[i]:
            j = i
            while j < len(x) and flagged[j]:
                j += 1
            if j - i <= max_length:
                while j < len(x) and j - i < max_length and excess[j] > tail[j] and excess[j] < excess[j - 1]:
                    j += 1
                y[i:j] = excess[i:j]
            i = j
        else:
            i += 1
    return y, floor


def fit_spikes(y: np.ndarray, noise_sd, cutoff_sds: float = 2.0, winter=None) -> dict:
    """Spike-jump frequency, size and decay from a spike series Y.

    Real spikes often ramp up over several days (a cold snap builds) before collapsing,
    so a spike episode can contain several spike jumps:
    1. Decay phi_s: regress Y[t+1] on Y[t] using only falling days inside an episode
       (after the peak), so ramp-up days don't pollute it.
    2. Jumps: K[t] = Y[t] - phi_s * Y[t-1] on spike days. Ordinary noise makes a decaying
       spike wobble, so only K above `cutoff_sds` noise sds counts as a new jump.
       Sizes are cutoff + Exponential(mean excess): exponentials are memoryless, so the
       average excess over the cutoff estimates the mean.
    noise_sd may be one number or one per day; the reported spike_floor is then the
    average cutoff on spike-jump days. `winter` (boolean per day) splits the frequency into
    a winter and an off-season rate; without it both are the overall rate.
    """
    none = {"spike_prob": 0.0, "spike_floor": 0.0, "spike_mean": 0.0, "spike_kappa": 1.0,
            "spike_prob_off": 0.0}
    on = y > 0
    prev = np.r_[0.0, y[:-1]]
    falling = on & (prev > 0) & (y <= prev)
    if falling.sum() < 2:
        return none
    t = np.flatnonzero(falling)
    phi_s = float(prev[t] @ y[t] / (prev[t] @ prev[t]))
    phi_s = min(max(phi_s, 1e-3), 0.99)
    k = np.where(on, y - phi_s * prev, 0.0)
    cutoff = cutoff_sds * np.broadcast_to(noise_sd, y.shape)
    jumps = k > cutoff
    if not jumps.any():
        return none
    winter = np.ones(len(y), bool) if winter is None else np.asarray(winter)
    off = ~winter if (~winter).any() else winter
    return {
        "spike_prob": float(jumps[winter].mean()),
        "spike_prob_off": float(jumps[off].mean()),
        "spike_floor": float(cutoff[jumps].mean()),
        "spike_mean": float((k[jumps] - cutoff[jumps]).mean()),
        "spike_kappa": float(-np.log(phi_s)),
    }


def fit(prices: pd.Series, jump_threshold: float = 4.0, spikes: bool = False,
        regimes: int = 1, fat_tails: bool = False) -> PriceModelParams:
    """Calibrate the model to a daily price series (trading days only, prices > 0).

    spikes=True separates a fast spike factor before fitting the slow factor.
    regimes > 1 fits that many volatility regimes to the slow factor's shocks instead of a
    single sigma plus jumps; fat_tails=True makes the shocks within each regime Student-t.
    """
    if fat_tails and regimes < 2:
        raise ValueError("fat_tails needs regimes > 1")
    prices = prices.dropna().sort_index()
    if (prices <= 0).any():
        raise ValueError("Prices must be positive to take logs")
    log_p = np.log(prices)
    coef = fit_seasonal(log_p)
    x = log_p.to_numpy() - _seasonal_design(log_p.index) @ coef

    spike = {}
    if spikes:
        y, floor = split_spikes(x)
        spike = fit_spikes(y, noise_sd=floor / SPIKE_THRESHOLD, winter=is_winter(log_p.index))
        # Re-fit the seasonal mean without the spikes: they cluster in winter, so left in
        # they lift the January level, and simulation would then add them a second time.
        log_p = log_p - y
        coef = fit_seasonal(log_p)
        x = log_p.to_numpy() - _seasonal_design(log_p.index) @ coef

    phi, resid = fit_ar1(x)
    if not 0 < phi < 1:
        raise ValueError(f"No mean reversion found (phi = {phi:.4f})")

    if regimes > 1:
        reg = fit_regimes(resid, regimes, fat_tails=fat_tails)
        shares = stationary_distribution(reg["P"])
        rms = float(np.sqrt(shares @ reg["sigmas"] ** 2))  # long-run average sd
        mix = {"sigma": rms, "p": 0.0, "m": 0.0, "s": 0.0}
        regime = {"regime_sigmas": tuple(map(float, reg["sigmas"])),
                  "regime_transition": tuple(tuple(map(float, row)) for row in reg["P"]),
                  "regime_df": reg["df"]}
    else:
        mix = fit_jump_mixture(resid, jump_threshold)
        regime = {}

    params = PriceModelParams(
        *map(float, coef),
        kappa=float(-np.log(phi)),
        sigma=mix["sigma"],
        jump_prob=mix["p"],
        jump_mean=mix["m"],
        jump_sd=mix["s"],
        **spike,
        **regime,
    )
    # Upward jumps lift the long-run average log price; the seasonal fit absorbed that lift
    # into mu. Remove it so simulation (which adds them) isn't biased up. Spikes need no
    # such correction: the seasonal mean was fitted with them already taken out.
    params.mu -= mix["p"] * mix["m"] / (1 - phi)
    return params


def factor_paths(prices: pd.Series, params: PriceModelParams) -> pd.DataFrame:
    """Each factor's path through a price history: main (X) and spike (Y).

    The deviation from the seasonal mean is split up again with the model's own parameters,
    using the spike detector.
    """
    prices = prices.dropna().sort_index()
    x = np.log(prices).to_numpy() - seasonal_mean(prices.index, params)
    y = split_spikes(x)[0] if params.has_spikes else np.zeros_like(x)
    return pd.DataFrame({"main": x - y, "spike": y}, index=prices.index)


def regime_probabilities(prices: pd.Series, params: PriceModelParams) -> pd.DataFrame:
    """Probability of each volatility regime on each day of a price history.

    Rebuilds the main factor's daily shocks from the prices (see factor_paths) and runs the
    regime filter. The last row is the regime mix "today", the right starting point for
    simulating forward. Rows are the days with a price, in date order.
    """
    if not params.n_regimes:
        raise ValueError("Model has no volatility regimes")
    paths = factor_paths(prices, params)            # drops missing prices and sorts by date
    x = paths["main"].to_numpy()
    resid = x[1:] - params.phi * x[:-1]
    P = np.array(params.regime_transition)
    probs, _, _ = forward_backward(resid, params.regime_sigmas, P, params.regime_shares,
                                   df=params.regime_df)
    # Day 0 has no shock of its own; give it day 1's probabilities.
    return pd.DataFrame(np.vstack([probs[:1], probs]), index=paths.index)


def _fat_tailed(eps: np.ndarray, df: float) -> np.ndarray:
    """Turn standard normal draws into Student-t draws with sd 1, matching percentiles.

    Using the same normal draws keeps random numbers common across models. Draws are capped at
    MAX_SHOCK_SDS: the exponential of a t has an infinite mean, so without a cap the average
    simulated price would hang on a handful of absurd draws.
    """
    t = stdtrit(df, ndtr(-np.abs(eps))) * np.sqrt((df - 2) / df)    # lower tail: accurate far out
    return np.sign(eps) * np.minimum(-t, MAX_SHOCK_SDS)


def simulate(params: PriceModelParams, dates, n_paths: int, x0: float = 0.0,
             seed: int | None = None, regime0=None) -> pd.DataFrame:
    """Simulate price paths on the given trading dates. Rows = dates, columns = paths.

    x0 is the starting deviation from the seasonal mean (log terms) on the first date;
    the spike factor starts at zero. regime0 gives the regime probabilities on the first date
    (e.g. the last row of regime_probabilities); by default the long-run shares.

    Every random draw is made each day whether it is used or not, so the same seed gives
    the same shocks under any parameters (common random numbers): comparing two models
    on one seed then shows the effect of the parameters, not of different luck.
    """
    dates = pd.DatetimeIndex(dates)
    rng = np.random.default_rng(seed)
    n = len(dates)
    x = np.empty((n, n_paths))
    y = np.zeros((n, n_paths))
    x[0] = x0
    phi, phi_s = params.phi, params.phi_spike
    spike_prob = params.spike_prob_on(dates)

    # Volatility regime of each path; one regime with sigma when the model has none.
    if params.n_regimes:
        sigmas = np.array(params.regime_sigmas)
        cum_P = np.cumsum(params.regime_transition, axis=1)
        start = params.regime_shares if regime0 is None else np.asarray(regime0, dtype=float)
    else:
        sigmas, cum_P, start = np.array([params.sigma]), np.ones((1, 1)), np.ones(1)
    regime_u0 = rng.random(n_paths)
    regime = np.minimum((regime_u0[:, None] > np.cumsum(start / start.sum())).sum(axis=1), len(sigmas) - 1)

    for t in range(1, n):
        eps, jump_u, jump_z, spike_u, spike_e, regime_u = (
            rng.standard_normal(n_paths), rng.random(n_paths), rng.standard_normal(n_paths),
            rng.random(n_paths), rng.standard_exponential(n_paths), rng.random(n_paths))
        if params.regime_df is not None:
            eps = _fat_tailed(eps, params.regime_df)
        jump = jump_u < params.jump_prob
        # Move each path from yesterday's regime to today's, then draw today's shock from it.
        regime = np.minimum((regime_u[:, None] > cum_P[regime]).sum(axis=1), len(sigmas) - 1)
        x[t] = phi * x[t - 1] + sigmas[regime] * eps + jump * (params.jump_mean + params.jump_sd * jump_z)
        spike = spike_u < spike_prob[t]
        y[t] = phi_s * y[t - 1] + spike * (params.spike_floor + params.spike_mean * spike_e)
    log_p = seasonal_mean(dates, params)[:, None] + x + y
    return pd.DataFrame(np.exp(log_p), index=dates)
