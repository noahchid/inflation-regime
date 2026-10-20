import numpy as np
import pytest

from inflation_regime.rng import make_rng
from inflation_regime.simulate.bootstrap import stationary_bootstrap_indices


def test_indices_in_range_and_reproducible() -> None:
    a = stationary_bootstrap_indices(50, 1000, 6.0, make_rng(1))
    b = stationary_bootstrap_indices(50, 1000, 6.0, make_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() < 50


@pytest.mark.parametrize("mean_block", [3.0, 6.0, 12.0])
def test_continuation_rate_matches_mean_block_length(mean_block: float) -> None:
    n_obs, n_draws = 100_000, 200_000
    idx = stationary_bootstrap_indices(n_obs, n_draws, mean_block, make_rng(2))
    continued = np.mean(idx[1:] == (idx[:-1] + 1) % n_obs)
    expected = 1.0 - 1.0 / mean_block  # chance restarts landing on i+1 are ~1/n_obs
    se = np.sqrt(expected * (1 - expected) / (n_draws - 1))
    assert abs(continued - expected) < 4 * se


def test_mean_block_one_is_iid() -> None:
    idx = stationary_bootstrap_indices(1_000_000, 10_000, 1.0, make_rng(3))
    assert np.mean(idx[1:] == idx[:-1] + 1) < 0.001


def test_wraps_circularly() -> None:
    idx = stationary_bootstrap_indices(5, 2000, 1e9, make_rng(4))  # never restarts
    np.testing.assert_array_equal(idx[1:], (idx[:-1] + 1) % 5)


def test_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="mean_block"):
        stationary_bootstrap_indices(10, 10, 0.5, make_rng(5))
    with pytest.raises(ValueError, match="n_obs"):
        stationary_bootstrap_indices(0, 10, 2.0, make_rng(5))
