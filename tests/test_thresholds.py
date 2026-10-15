import numpy as np
import pandas as pd
import pytest

from inflation_regime.regimes.thresholds import (
    absolute_regime,
    count_transition_matrix,
    labels_to_probabilities,
    relative_regime,
    threshold_fit,
    yoy_inflation_pct,
)


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1973-01-31", periods=n, freq="ME")


def test_yoy_inflation_pct() -> None:
    s = pd.Series(np.full(24, 0.0025), index=_idx(24))
    yoy = yoy_inflation_pct(s)
    assert len(yoy) == 13
    assert yoy.iloc[0] == pytest.approx(100 * (np.exp(0.03) - 1))


def test_absolute_regime() -> None:
    yoy = pd.Series([2.0, 4.0, 4.1, 9.0], index=_idx(4))
    assert absolute_regime(yoy, threshold=4.0).tolist() == [0, 0, 1, 1]


def test_relative_regime_uses_only_past_values() -> None:
    yoy = pd.Series([2.0] * 24 + [3.0, 1.0], index=_idx(26))
    labels = relative_regime(yoy, window_years=2)
    assert labels.index[0] == yoy.index[24]
    assert labels.tolist() == [1, 0]
    # Look-ahead guard: changing the future leaves earlier labels untouched.
    future_changed = yoy.copy()
    future_changed.iloc[25] = 50.0
    assert relative_regime(future_changed, window_years=2).iloc[0] == 1


def test_relative_regime_margin() -> None:
    yoy = pd.Series([2.0] * 12 + [2.4], index=_idx(13))
    assert relative_regime(yoy, window_years=1, margin=0.5).tolist() == [0]
    assert relative_regime(yoy, window_years=1, margin=0.3).tolist() == [1]


def test_labels_to_probabilities() -> None:
    labels = pd.Series([0, 1, 1], index=_idx(3))
    probs = labels_to_probabilities(labels)
    assert list(probs.columns) == ["low", "elevated"]
    assert probs.to_numpy().tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]


def test_count_transition_matrix() -> None:
    labels = pd.Series([0, 0, 1, 1, 1, 0], index=_idx(6))
    np.testing.assert_allclose(count_transition_matrix(labels), [[0.5, 0.5], [1 / 3, 2 / 3]])
    np.testing.assert_allclose(
        count_transition_matrix(labels, prior=1.0), [[0.5, 0.5], [2 / 5, 3 / 5]]
    )


def test_count_transition_matrix_never_left_state() -> None:
    with pytest.raises(ValueError, match="elevated"):
        count_transition_matrix(pd.Series([0, 0, 0, 1], index=_idx(4)))


def test_threshold_fit() -> None:
    labels = pd.Series([0, 0, 1, 1, 1, 0], index=_idx(6))
    inflation = pd.Series([2.0, 3.0, 7.0, 8.0, 9.0, 2.5], index=_idx(6))
    fit = threshold_fit(labels, inflation, prior=1.0)
    assert fit.labels == ("low", "elevated")
    np.testing.assert_allclose(fit.transition, [[0.5, 0.5], [2 / 5, 3 / 5]])
    np.testing.assert_allclose(fit.transition_dirichlet, [[2.0, 2.0], [2.0, 3.0]])
    np.testing.assert_allclose(fit.means, [2.5, 8.0])
    pd.testing.assert_frame_equal(fit.smoothed, fit.filtered)
    np.testing.assert_allclose(fit.current_probabilities(), [1.0, 0.0])
    assert np.isnan(fit.bic)


def test_threshold_fit_requires_every_regime() -> None:
    labels = pd.Series([0, 0, 0], index=_idx(3))
    with pytest.raises(ValueError, match="elevated"):
        threshold_fit(labels, pd.Series([1.0, 2.0, 3.0], index=_idx(3)))
