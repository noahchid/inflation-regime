import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from inflation_regime.optimize.tangency import (
    InfeasibleTangencyError,
    max_sharpe_weights,
    sharpe_ratio,
)

MU = np.array([0.006, 0.003, 0.004])
COV = np.array([[0.0020, 0.0002, 0.0001], [0.0002, 0.0004, 0.0000], [0.0001, 0.0000, 0.0016]])


def test_matches_closed_form_when_interior() -> None:
    raw = np.linalg.solve(COV, MU)
    assert np.all(raw > 0)
    np.testing.assert_allclose(max_sharpe_weights(MU, COV), raw / raw.sum(), atol=1e-6)


def test_negative_asset_gets_zero_weight() -> None:
    mu = np.array([0.006, -0.002])
    cov = np.diag([0.002, 0.001])
    np.testing.assert_allclose(max_sharpe_weights(mu, cov), [1.0, 0.0], atol=1e-6)


def test_infeasible_when_no_positive_excess_return() -> None:
    with pytest.raises(InfeasibleTangencyError):
        max_sharpe_weights(np.array([-0.001, 0.0]), np.diag([0.001, 0.001]))


def test_max_weight_cap_respected() -> None:
    w = max_sharpe_weights(MU, COV, max_weight=0.4)
    assert w.max() <= 0.4 + 1e-6
    assert w.sum() == pytest.approx(1.0)


def test_scale_invariance() -> None:
    np.testing.assert_allclose(
        max_sharpe_weights(MU * 12, COV * 144), max_sharpe_weights(MU, COV), atol=1e-6
    )


def test_sharpe_ratio() -> None:
    w = np.array([1.0, 0.0, 0.0])
    assert sharpe_ratio(w, MU, COV) == pytest.approx(0.006 / np.sqrt(0.002))


@st.composite
def problems(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(min_value=2, max_value=5))
    floats = st.floats(min_value=-0.05, max_value=0.05, allow_nan=False)
    A = draw(arrays(np.float64, (n, n), elements=floats))
    cov = A @ A.T + 1e-4 * np.eye(n)
    mu = draw(arrays(np.float64, (n,), elements=st.floats(min_value=-0.01, max_value=0.02)))
    mu[draw(st.integers(min_value=0, max_value=n - 1))] = draw(
        st.floats(min_value=1e-3, max_value=0.02)
    )
    return mu, cov


@settings(max_examples=50, deadline=None)
@given(problems())
def test_weights_valid_and_beat_simple_portfolios(problem: tuple[np.ndarray, np.ndarray]) -> None:
    mu, cov = problem
    w = max_sharpe_weights(mu, cov)
    assert np.all(w >= -1e-8)
    assert w.sum() == pytest.approx(1.0)
    best = sharpe_ratio(w, mu, cov)
    n = len(mu)
    # 1e-5 slack covers interior-point solver tolerance; true optimality violations are far larger.
    assert best >= sharpe_ratio(np.full(n, 1.0 / n), mu, cov) - 1e-5
    for i in np.flatnonzero(mu > 0):
        assert best >= sharpe_ratio(np.eye(n)[i], mu, cov) - 1e-5


def test_tiny_positive_excess_return_is_solved_not_infeasible() -> None:
    # Regression: a resample where only one asset beats cash, by 4e-5 per month, made the
    # unscaled problem (mu @ y == 1 needs y ~ 2e4) numerically "infeasible" in the solver.
    mu = np.array([4.22907656e-05, -1.69073866e-03, -2.47808572e-05, -2.60568906e-04])
    cov = np.diag([0.0016, 0.0004, 0.0016, 0.0016])
    cov[0, 1] = cov[1, 0] = 0.0002
    np.testing.assert_allclose(max_sharpe_weights(mu, cov), [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    # Positive excess returns 1000x smaller than a negative one must still solve.
    tiny = np.array([1e-6, 2e-6, -1e-3])
    raw = np.linalg.solve(np.diag([0.0016, 0.0004, 0.0016])[:2, :2], tiny[:2])
    np.testing.assert_allclose(
        max_sharpe_weights(tiny, np.diag([0.0016, 0.0004, 0.0016]))[:2], raw / raw.sum(), atol=1e-6
    )
