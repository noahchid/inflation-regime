import numpy as np
import pandas as pd
import pytest

from inflation_regime.rng import make_rng
from inflation_regime.simulate.historical import (
    hard_labels,
    regime_bootstrap_indices,
    simulate_regime_bootstrap,
    window_labels,
)


def test_hard_labels() -> None:
    probs = pd.DataFrame({"low": [0.9, 0.2, 0.5], "elevated": [0.1, 0.8, 0.5]})
    np.testing.assert_array_equal(hard_labels(probs), [0, 1, 0])


def test_window_labels() -> None:
    idx = pd.date_range("1972-11-30", periods=5, freq="ME")
    np.testing.assert_array_equal(window_labels(idx, "1973-01", "1973-02"), [-1, -1, 0, 0, -1])
    with pytest.raises(ValueError, match="no months"):
        window_labels(idx, "1990-01", "1990-12")


def test_draws_only_months_of_the_current_regime() -> None:
    rng = make_rng(1)
    labels = rng.integers(2, size=500)
    paths = rng.integers(2, size=(300, 40))
    idx = regime_bootstrap_indices(labels, paths, 6.0, make_rng(2))
    np.testing.assert_array_equal(labels[idx], paths)


def test_continuation_rate_within_one_regime() -> None:
    labels = np.zeros(100_000, dtype=int)
    paths = np.zeros((200, 600), dtype=int)
    idx = regime_bootstrap_indices(labels, paths, 6.0, make_rng(3))
    continued = np.mean(idx[:, 1:] == idx[:, :-1] + 1)
    se = np.sqrt((5 / 6) * (1 / 6) / idx[:, 1:].size)
    assert abs(continued - 5 / 6) < 4 * se + 1e-4


def test_blocks_stop_at_regime_boundaries() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    paths = np.zeros((500, 10), dtype=int)
    idx = regime_bootstrap_indices(labels, paths, 1e9, make_rng(4))  # always try to continue
    assert np.all(idx <= 2)  # never runs from month 2 into regime-1 month 3


def test_window_bootstrap_stays_in_window() -> None:
    labels = np.array([-1, -1, 0, 0, 0, -1])
    paths = np.zeros((100, 12), dtype=int)
    history = np.arange(6, dtype=float)[:, None]
    draws = simulate_regime_bootstrap(history, labels, paths, 3.0, make_rng(5))
    assert draws.shape == (100, 12, 1)
    assert set(np.unique(draws)) <= {2.0, 3.0, 4.0}


def test_missing_regime_raises_with_name() -> None:
    with pytest.raises(ValueError, match="regime 1"):
        regime_bootstrap_indices(
            np.zeros(10, dtype=int), np.ones((2, 2), dtype=int), 3.0, make_rng(6)
        )
