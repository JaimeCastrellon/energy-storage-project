"""Markov volatility regimes for the daily shocks of the price model.

The market is in one of K hidden states (e.g. calm / normal / crisis). Each state has its
own shock size; each day the state may switch, with fixed probabilities:

    eps_t | state k     ~ N(c, sigma_k^2)
    P[i, j]             = probability of moving from state i today to state j tomorrow

With fat tails the normal is replaced by a Student-t with the same sd sigma_k and `df` degrees
of freedom (one number for all states): within a state, rare moves are larger than a normal
allows. Without it the fit adds extra states just to explain them.

The states are never observed, so they are inferred: the forward-backward algorithm gives,
for every day, the probability of each state given the whole history, and EM
(Baum-Welch) alternates between those probabilities and re-estimating sigma_k and P.
States are returned sorted from calmest to most volatile.
"""

import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, gammaln
from scipy.stats import norm

DF_RANGE = (2.5, 200.0)  # below 2 the variance is infinite; at 200 a t is a normal
MIN_SIGMA_SHARE = 0.05  # smallest regime sd, as a share of the overall sd (see fit_regimes)


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Long-run share of days in each state: pi with pi P = pi, sum(pi) = 1."""
    k = len(P)
    A = np.vstack([P.T - np.eye(k), np.ones(k)])
    b = np.r_[np.zeros(k), 1.0]
    return np.linalg.lstsq(A, b, rcond=None)[0]


def log_density(resid: np.ndarray, sigmas, c: float = 0.0, df: float | None = None) -> np.ndarray:
    """Log density of each shock (rows) in each state (columns). sigmas are standard
    deviations; df=None is the normal, otherwise a Student-t rescaled to that sd."""
    sigmas = np.asarray(sigmas)
    if df is None:
        return norm.logpdf(resid[:, None], c, sigmas[None, :])
    scale = sigmas * np.sqrt((df - 2) / df)
    z2 = ((resid[:, None] - c) / scale) ** 2
    return (gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(np.pi * df) - np.log(scale)
            - (df + 1) / 2 * np.log1p(z2 / df))


def forward_backward(resid: np.ndarray, sigmas, P, start, c: float = 0.0, df: float | None = None):
    """State probabilities for each day given the whole series (smoothed), plus the
    expected transition counts and the log-likelihood.

    Densities are rescaled every day (scaled forward-backward) so long series don't underflow.
    """
    sigmas, P = np.asarray(sigmas), np.asarray(P)
    n, k = len(resid), len(sigmas)
    log_b = log_density(resid, sigmas, c, df)
    shift = log_b.max(axis=1, keepdims=True)
    b = np.exp(log_b - shift)

    alpha = np.empty((n, k))
    scale = np.empty(n)
    a = np.asarray(start) * b[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ P) * b[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]

    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = P @ (b[t + 1] * beta[t + 1]) / scale[t + 1]

    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    # Expected number of i -> j moves, summed over days.
    xi = (alpha[:-1].T @ (b[1:] * beta[1:] / scale[1:, None])) * P
    loglik = float(np.log(scale).sum() + shift.sum())
    return gamma, xi, loglik


def _update_df(df: float, mean_log_u_minus_u: float) -> float:
    """EM update of the Student-t degrees of freedom (root of its likelihood equation)."""
    known = 1 + mean_log_u_minus_u + digamma((df + 1) / 2) - np.log((df + 1) / 2)

    def slope(v):
        return np.log(v / 2) - digamma(v / 2) + known

    lo, hi = DF_RANGE
    if slope(lo) <= 0:
        return lo
    return hi if slope(hi) >= 0 else float(brentq(slope, lo, hi))


def fit_regimes(resid: np.ndarray, k: int = 3, max_iter: int = 1000, tol: float = 1e-4,
                n_starts: int = 3, fat_tails: bool = False) -> dict:
    """Fit K volatility regimes to a shock series with EM; best of a few starting points.

    Returns sigmas (ascending), transition matrix P, start probabilities, common mean c,
    smoothed state probabilities per day and the log-likelihood. fat_tails=True also fits df,
    the Student-t degrees of freedom (lower = fatter tails); otherwise df is None.

    No regime's sd may fall below MIN_SIGMA_SHARE of the overall sd: a run of identical shocks
    (stale prices) would otherwise get a regime of its own with sd near 0 and an unbounded
    likelihood.
    """
    resid = np.asarray(resid, dtype=float)
    if resid.size == 0 or not np.isfinite(resid).all() or np.ptp(resid) == 0:
        raise ValueError("Need shocks that are not empty, missing, infinite or all the same")
    sd = resid.std()
    best = None
    for spread in np.linspace(2.0, 4.0, n_starts):
        sigmas = sd * np.geomspace(1 / np.sqrt(spread), np.sqrt(spread), k) if k > 1 else np.array([sd])
        P = np.full((k, k), 0.03 / max(k - 1, 1)) + np.eye(k) * (0.97 - 0.03 / max(k - 1, 1))
        start = np.full(k, 1 / k)
        c = float(resid.mean())
        df = 8.0 if fat_tails else None
        prev_ll, converged = -np.inf, False
        for _ in range(max_iter):
            gamma, xi, ll = forward_backward(resid, sigmas, P, start, c, df)
            start = gamma[0]
            P = xi / xi.sum(axis=1, keepdims=True)
            weights = gamma.sum(axis=0)
            if fat_tails:
                # A Student-t is a normal whose variance varies by day: u is that day's
                # expected precision, so outliers count less towards sigma and the mean.
                scale = sigmas * np.sqrt((df - 2) / df)
                u = (df + 1) / (df + ((resid[:, None] - c) / scale) ** 2)
            else:
                scale, u = sigmas, 1.0
            prec = gamma * u / scale**2                  # precision-weighted common mean
            c = float((prec * resid[:, None]).sum() / prec.sum())
            scale = np.sqrt((gamma * u * (resid[:, None] - c) ** 2).sum(axis=0) / weights)
            if fat_tails:
                df = _update_df(df, float((gamma * (np.log(u) - u)).sum() / len(resid)))
            sigmas = scale * np.sqrt(df / (df - 2)) if fat_tails else scale
            sigmas = np.maximum(sigmas, MIN_SIGMA_SHARE * sd)
            if ll - prev_ll < tol:
                converged = True
                break
            prev_ll = ll
        if best is None or ll > best["loglik"]:
            best = {"sigmas": sigmas, "P": P, "start": start, "c": c, "df": df, "loglik": ll,
                    "converged": converged}

    if not best["converged"]:
        warnings.warn(f"Regime fit did not converge in {max_iter} iterations", RuntimeWarning, stacklevel=2)

    order = np.argsort(best["sigmas"])
    sigmas, P, start = best["sigmas"][order], best["P"][np.ix_(order, order)], best["start"][order]
    gamma, _, ll = forward_backward(resid, sigmas, P, start, best["c"], best["df"])
    n_params = k + k * (k - 1) + 1 + fat_tails           # sigmas, free entries of P, mean, df
    return {"sigmas": sigmas, "P": P, "start": start, "c": best["c"], "df": best["df"],
            "probs": gamma, "loglik": ll, "bic": -2 * ll + n_params * np.log(len(resid))}
