import numpy as np
import pytest

from inflation_regime.optimize.mixture import horizon_state_probabilities, mixture_moments
from inflation_regime.rng import make_rng
from inflation_regime.simulate.regime_paths import simulate_regime_paths

P = np.array([[0.95, 0.05], [0.10, 0.90]])
MEANS = np.array([[0.006, 0.002], [-0.002, 0.008]])
COVS = np.array([[[0.0016, 0.0002], [0.0002, 0.0009]], [[0.0030, -0.0004], [-0.0004, 0.0020]]])


def test_horizon_state_probabilities() -> None:
    probs = horizon_state_probabilities(np.array([1.0, 0.0]), P, 3)
    assert probs.shape == (3, 2)
    np.testing.assert_allclose(probs[0], P[0])
    np.testing.assert_allclose(probs[2], np.array([1.0, 0.0]) @ np.linalg.matrix_power(P, 3))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_identical_regimes_return_that_regime() -> None:
    mu, cov = mixture_moments(
        np.array([0.3, 0.7]), P, np.stack([MEANS[0]] * 2), np.stack([COVS[0]] * 2), 12
    )
    np.testing.assert_allclose(mu, MEANS[0])
    np.testing.assert_allclose(cov, COVS[0], atol=1e-15)


def test_absorbing_regime() -> None:
    mu, cov = mixture_moments(np.array([0.0, 1.0]), np.eye(2), MEANS, COVS, 60)
    np.testing.assert_allclose(mu, MEANS[1])
    np.testing.assert_allclose(cov, COVS[1], atol=1e-15)


def test_matches_pooled_moments_of_simulation() -> None:
    start, horizon, n_paths = np.array([0.5, 0.5]), 24, 40_000
    rng = make_rng(1)
    paths = simulate_regime_paths(start, P, n_paths, horizon, rng)
    chol = np.linalg.cholesky(COVS)
    z = rng.standard_normal((n_paths, horizon, 2))
    draws = MEANS[paths] + np.einsum("phij,phj->phi", chol[paths], z)
    pooled = draws.reshape(-1, 2)
    mu, cov = mixture_moments(start, P, MEANS, COVS, horizon)
    # Regime persistence correlates months within a path; bound the error by paths, not draws.
    tolerance = 4 * pooled.std(axis=0) / np.sqrt(n_paths)
    assert np.all(np.abs(pooled.mean(axis=0) - mu) < tolerance)
    np.testing.assert_allclose(np.cov(pooled, rowvar=False), cov, rtol=0.03)


def test_shape_validation() -> None:
    with pytest.raises(ValueError, match="regimes"):
        mixture_moments(np.array([1.0, 0.0]), P, MEANS[:1], COVS[:1], 12)
