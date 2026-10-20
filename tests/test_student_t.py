import numpy as np
import pytest
from scipy.stats import kurtosis, multivariate_t

from inflation_regime.rng import make_rng
from inflation_regime.simulate.student_t import fit_pooled_df, simulate_student_t

MEAN = np.array([0.005, 0.002, 0.004])
COV = np.array([[0.0016, 0.0003, 0.0], [0.0003, 0.0009, 0.0001], [0.0, 0.0001, 0.0025]])


def test_recovers_degrees_of_freedom() -> None:
    df_true = 5.0
    shape = COV * (df_true - 2) / df_true
    X = multivariate_t(loc=MEAN, shape=shape, df=df_true).rvs(size=6000, random_state=1)
    probs = np.ones((6000, 1))
    df_hat = fit_pooled_df(X, probs, MEAN[None], COV[None])
    assert 4.3 < df_hat < 5.9


def test_gaussian_data_gives_large_df() -> None:
    X = make_rng(2).multivariate_normal(MEAN, COV, size=6000)
    assert fit_pooled_df(X, np.ones((6000, 1)), MEAN[None], COV[None]) > 30


def test_regime_weights_route_observations() -> None:
    rng = make_rng(3)
    shape = COV * 3 / 5
    heavy = multivariate_t(loc=MEAN, shape=shape, df=5).rvs(size=4000, random_state=4)
    noise_mean = MEAN + 1.0  # a second regime far away that gets zero weight
    X = np.vstack([heavy, rng.multivariate_normal(noise_mean, COV, size=4000)])
    probs = np.vstack([np.tile([1.0, 0.0], (4000, 1)), np.tile([0.0, 1.0], (4000, 1))])
    df_hat = fit_pooled_df(X, probs, np.stack([MEAN, noise_mean]), np.stack([COV, COV]))
    assert df_hat < 15  # pooled across a t(5) regime and a Gaussian regime


def test_engine_reproduces_regime_moments_with_heavy_tails() -> None:
    log_mean = np.stack([MEAN - 0.01, MEAN])[None]  # m=1, k=2
    log_cov = np.stack([COV, COV])[None]
    paths = np.ones((40_000, 3), dtype=int)
    draws = simulate_student_t(paths, log_mean, log_cov, 6.0, make_rng(5)).reshape(-1, 3)
    se = draws.std(axis=0) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - MEAN) < 4 * se)
    np.testing.assert_allclose(np.cov(draws, rowvar=False), COV, rtol=0.05, atol=2e-5)
    assert np.all(kurtosis(draws, axis=0) > 1.5)  # t(6) excess kurtosis is 3


def test_pool_index_selects_parameters_per_path() -> None:
    log_mean = np.stack([np.zeros((1, 3)), np.ones((1, 3))])  # m=2, k=1
    log_cov = np.broadcast_to(COV * 1e-6, (2, 1, 3, 3)).copy()
    paths = np.zeros((4, 2), dtype=int)
    draws = simulate_student_t(
        paths, log_mean, log_cov, 8.0, make_rng(6), pool_index=np.array([0, 1, 0, 1])
    )
    np.testing.assert_allclose(draws[[0, 2]], 0.0, atol=0.01)
    np.testing.assert_allclose(draws[[1, 3]], 1.0, atol=0.01)


def test_requires_pool_index_for_multiple_parameter_sets() -> None:
    with pytest.raises(ValueError, match="pool_index"):
        simulate_student_t(
            np.zeros((2, 2), dtype=int),
            np.zeros((2, 1, 3)),
            np.stack([COV[None]] * 2),
            5.0,
            make_rng(7),
        )
