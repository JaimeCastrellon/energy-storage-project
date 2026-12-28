import numpy as np

from src.models.regimes import stationary_distribution

P2 = np.array([[0.98, 0.02], [0.05, 0.95]])     # calm lasts ~50 days, turbulent ~20


def test_stationary_distribution_is_unchanged_by_one_step():

    pi = stationary_distribution(P2)

    assert np.allclose(pi @ P2, pi) and np.isclose(pi.sum(), 1)
    assert np.allclose(pi, [0.05 / 0.07, 0.02 / 0.07])
