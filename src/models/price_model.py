"""Seasonal mean-reverting jump model for daily natural gas prices.

Model (one step = one trading day):

    log S_t = f(t) + X_t
    f(t)    = mu + a1 cos(2 pi u) + b1 sin(2 pi u) + a2 cos(4 pi u) + b2 sin(4 pi u)
    X_t+1   = phi X_t + sigma eps_t + J_t        (eps ~ N(0, 1))

- f(t) is the seasonal mean of the log price; u is the fraction of the calendar year.
- X_t is the deviation from it. phi = exp(-kappa) < 1 pulls X back toward 0 (mean
  reversion): this is the exact daily discretisation of an Ornstein-Uhlenbeck process.
- J_t is a jump: with probability `jump_prob` per day, a N(jump_mean, jump_sd) shock that
  then decays at the same rate as any other deviation (spikes fade, levels don't stay).

Calibration:
1. Fit f(t) by least squares on log prices.
2. Regress X_t+1 on X_t to get phi (so kappa and the half-life).
3. Split the regression residuals into ordinary shocks and jumps with a robust threshold;
   sigma comes from the ordinary shocks, the jump parameters from the rest.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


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
        d["jumps_per_year"] = self.jump_prob * TRADING_DAYS_PER_YEAR
        return d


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


def fit(prices: pd.Series, jump_threshold: float = 4.0) -> PriceModelParams:
    """Calibrate the model to a daily price series (trading days only, prices > 0)."""
    prices = prices.dropna().sort_index()
    if (prices <= 0).any():
        raise ValueError("Prices must be positive to take logs")
    log_p = np.log(prices)
    coef = fit_seasonal(log_p)
    x = log_p.to_numpy() - _seasonal_design(log_p.index) @ coef

    phi, resid = fit_ar1(x)
    if not 0 < phi < 1:
        raise ValueError(f"No mean reversion found (phi = {phi:.4f})")
    mix = fit_jump_mixture(resid, jump_threshold)

    # Upward jumps lift the long-run average of X by p*m/(1 - phi); the seasonal fit
    # absorbed that lift into mu. Remove it so simulation (which adds jumps) isn't biased up.
    coef = coef.copy()
    coef[0] -= mix["p"] * mix["m"] / (1 - phi)

    return PriceModelParams(
        *map(float, coef),
        kappa=float(-np.log(phi)),
        sigma=mix["sigma"],
        jump_prob=mix["p"],
        jump_mean=mix["m"],
        jump_sd=mix["s"],
    )


def simulate(params: PriceModelParams, dates, n_paths: int, x0: float = 0.0,
             seed: int | None = None) -> pd.DataFrame:
    """Simulate price paths on the given trading dates. Rows = dates, columns = paths.

    x0 is the starting deviation from the seasonal mean (log terms) on the first date.
    """
    dates = pd.DatetimeIndex(dates)
    rng = np.random.default_rng(seed)
    n = len(dates)
    x = np.empty((n, n_paths))
    x[0] = x0
    phi = params.phi
    for t in range(1, n):
        shock = params.sigma * rng.standard_normal(n_paths)
        jump = rng.random(n_paths) < params.jump_prob
        if jump.any():
            shock[jump] += rng.normal(params.jump_mean, params.jump_sd, jump.sum())
        x[t] = phi * x[t - 1] + shock
    log_p = seasonal_mean(dates, params)[:, None] + x
    return pd.DataFrame(np.exp(log_p), index=dates)
