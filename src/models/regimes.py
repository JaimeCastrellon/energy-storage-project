"""Markov volatility regimes for the daily shocks of the price model.

The market is in one of K hidden states (e.g. calm / normal / crisis). Each state has its
own shock size; each day the state may switch, with fixed probabilities:

    eps_t | state k     ~ N(c, sigma_k^2)
    P[i, j]             = probability of moving from state i today to state j tomorrow
"""

import numpy as np


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Long-run share of days in each state: pi with pi P = pi, sum(pi) = 1."""
    k = len(P)
    A = np.vstack([P.T - np.eye(k), np.ones(k)])
    b = np.r_[np.zeros(k), 1.0]
    return np.linalg.lstsq(A, b, rcond=None)[0]
