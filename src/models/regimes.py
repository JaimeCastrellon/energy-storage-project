"""Markov volatility regimes for the daily shocks of the price model.

The market is in one of K hidden states (e.g. calm / normal / crisis). Each state has its
own shock size; each day the state may switch, with fixed probabilities:

    eps_t | state k     ~ N(c, sigma_k^2)
    P[i, j]             = probability of moving from state i today to state j tomorrow

With fat tails the normal is replaced by a Student-t with the same sd sigma_k and `df` degrees
of freedom (one number for all states): within a state, rare moves are larger than a normal
allows. Without it the fit adds extra states just to explain them.

The states are never observed, so they are inferred: the forward-backward algorithm gives,
for every day, the probability of each state given the whole history.
"""

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm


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
