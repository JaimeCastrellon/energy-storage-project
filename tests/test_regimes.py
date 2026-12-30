import itertools

import numpy as np
import pytest
from scipy import stats

from src.models.regimes import forward_backward, stationary_distribution

P2 = np.array([[0.98, 0.02], [0.05, 0.95]])     # calm lasts ~50 days, turbulent ~20
SIG2 = np.array([0.02, 0.07])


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
