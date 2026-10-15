import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from inflation_regime.regimes.markov import RegimeFit, _to_regime_fit
from inflation_regime.rng import make_rng
from inflation_regime.simulate.regime_paths import (
    constant_regime_paths,
    draw_transition_matrices,
    project_to_simplex,
    simulate_regime_paths,
    switch_regime_paths,
)
from tests.builders import simulate_markov_chain


def test_project_to_simplex_examples() -> None:
    np.testing.assert_allclose(project_to_simplex(np.array([0.6, 0.6])), [0.5, 0.5])
    np.testing.assert_allclose(project_to_simplex(np.array([1.2, -0.1])), [1.0, 0.0])
    valid = np.array([[0.2, 0.3, 0.5], [0.9, 0.1, 0.0]])
    np.testing.assert_allclose(project_to_simplex(valid), valid)


def test_project_to_simplex_outputs_are_distributions() -> None:
    v = make_rng(1).normal(size=(500, 3))
    p = project_to_simplex(v)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1.0)


def _fit_with_high_mean_first() -> RegimeFit:
    p = np.array([[0.98, 0.02], [0.10, 0.90]])
    rng = np.random.default_rng(21)
    s = simulate_markov_chain(p, 3000, rng)
    y = np.where(s == 0, 2.0, 8.0) + np.where(s == 0, 1.0, 3.0) * rng.standard_normal(3000)
    series = pd.Series(y, index=pd.date_range("1900-01-31", periods=3000, freq="ME"))
    model = MarkovRegression(series, k_regimes=2, trend="c", switching_variance=True)
    res = model.fit(start_params=[0.9, 0.02, 8.0, 2.0, 9.0, 1.0], disp=False)
    fit = _to_regime_fit(res, 2)
    assert fit.state_order == (1, 0)
    return fit


@pytest.fixture(scope="module")
def fit() -> RegimeFit:
    return _fit_with_high_mean_first()


def test_draws_are_centered_on_estimate_in_label_order(fit: RegimeFit) -> None:
    draws = draw_transition_matrices(fit, 20_000, make_rng(2))
    assert draws.shape == (20_000, 2, 2)
    np.testing.assert_allclose(draws.sum(axis=2), 1.0)
    np.testing.assert_allclose(draws.mean(axis=0), fit.transition, atol=0.005)


def test_draw_spread_matches_standard_errors(fit: RegimeFit) -> None:
    draws = draw_transition_matrices(fit, 20_000, make_rng(3))
    raw_state_of_low = fit.state_order[0]
    name = f"p[{raw_state_of_low}->0]"
    se = float(np.sqrt(fit.raw_cov.loc[name, name]))
    assert draws[:, 0, 0].std() == pytest.approx(se, rel=0.1)


def test_non_finite_covariance_raises(fit: RegimeFit) -> None:
    broken_cov = fit.raw_cov.copy()
    broken_cov.iloc[0, 0] = np.nan
    broken = RegimeFit(**{**fit.__dict__, "raw_cov": broken_cov})
    with pytest.raises(ValueError, match="not finite"):
        draw_transition_matrices(broken, 10, make_rng(4))


def test_paths_follow_transition_frequencies() -> None:
    p = np.array([[0.9, 0.1], [0.3, 0.7]])
    paths = simulate_regime_paths(np.array([0.75, 0.25]), p, 20_000, 30, make_rng(5))
    prev, nxt = paths[:, :-1].ravel(), paths[:, 1:].ravel()
    for i in range(2):
        from_i = prev == i
        freq = np.mean(nxt[from_i] == 1 - i)
        se = np.sqrt(p[i, 1 - i] * (1 - p[i, 1 - i]) / from_i.sum())
        assert abs(freq - p[i, 1 - i]) < 4 * se


def test_first_month_is_one_step_after_today() -> None:
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    paths = simulate_regime_paths(np.array([1.0, 0.0]), p, 40_000, 1, make_rng(6))
    share = np.mean(paths[:, 0] == 1)
    assert abs(share - 0.3) < 4 * np.sqrt(0.3 * 0.7 / 40_000)


def test_per_path_transition_matrices_are_used() -> None:
    stay = np.eye(2)
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    transitions = np.stack([stay] * 3 + [flip] * 3)
    paths = simulate_regime_paths(np.array([1.0, 0.0]), transitions, 6, 4, make_rng(7))
    np.testing.assert_array_equal(paths[:3], 0)
    np.testing.assert_array_equal(paths[3:], [[1, 0, 1, 0]] * 3)


def test_forced_paths() -> None:
    np.testing.assert_array_equal(constant_regime_paths(2, 3, 1), [[1, 1, 1], [1, 1, 1]])
    np.testing.assert_array_equal(switch_regime_paths(1, 5, 0, 1, 2), [[0, 0, 1, 1, 1]])


def test_dirichlet_draws_for_threshold_fits() -> None:
    from inflation_regime.regimes.thresholds import threshold_fit

    labels = pd.Series([0] * 40 + [1] * 20 + [0] * 40, index=pd.RangeIndex(100))
    fit = threshold_fit(labels, pd.Series(np.where(labels == 1, 8.0, 2.0)), prior=1.0)
    draws = draw_transition_matrices(fit, 20_000, make_rng(8))
    alpha = fit.transition_dirichlet
    assert alpha is not None
    np.testing.assert_allclose(draws.sum(axis=2), 1.0)
    np.testing.assert_allclose(
        draws.mean(axis=0), alpha / alpha.sum(axis=1, keepdims=True), atol=0.01
    )
    assert np.all(draws > 0)  # Dirichlet draws never produce absorbing states
