import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from inflation_regime.regimes.markov import (
    RegimeFit,
    _to_regime_fit,
    annualized_inflation_pct,
    fit_markov_switching,
)
from tests.builders import simulate_markov_chain

TRUE_P = np.array([[0.98, 0.02], [0.04, 0.96]])
TRUE_MEANS = np.array([2.0, 8.0])
TRUE_SDS = np.array([1.0, 3.0])


def _synthetic(n: int, seed: int, start: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(TRUE_P, n, rng, start=start)
    y = TRUE_MEANS[s] + TRUE_SDS[s] * rng.standard_normal(n)
    return pd.Series(y, index=pd.date_range("1900-01-31", periods=n, freq="ME"))


@pytest.fixture(scope="module")
def big_fit() -> RegimeFit:
    return fit_markov_switching(_synthetic(3000, seed=1), n_starts=5, seed=0)


def _se(fit: RegimeFit, name: str) -> float:
    return float(np.sqrt(fit.raw_cov.loc[name, name]))


def test_recovers_means_and_variances_within_4_se(big_fit: RegimeFit) -> None:
    for k in range(2):
        s = big_fit.state_order[k]
        assert abs(big_fit.means[k] - TRUE_MEANS[k]) < 4 * _se(big_fit, f"const[{s}]")
        assert abs(big_fit.variances[k] - TRUE_SDS[k] ** 2) < 4 * _se(big_fit, f"sigma2[{s}]")


def test_recovers_transition_within_4_se(big_fit: RegimeFit) -> None:
    for k in range(2):
        s = big_fit.state_order[k]
        se = _se(big_fit, f"p[{s}->0]")  # for k=2, P(stay in s) shares the SE of p[s->0]
        assert abs(big_fit.transition[k, k] - TRUE_P[k, k]) < 4 * se


def test_transition_is_row_stochastic(big_fit: RegimeFit) -> None:
    np.testing.assert_allclose(big_fit.transition.sum(axis=1), 1.0, atol=1e-10)


def test_probabilities_are_valid(big_fit: RegimeFit) -> None:
    for probs in (big_fit.smoothed, big_fit.filtered):
        assert list(probs.columns) == ["low", "elevated"]
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(big_fit.current_probabilities(), big_fit.filtered.iloc[-1])


def test_regimes_ordered_by_mean_even_if_series_starts_elevated() -> None:
    fit = fit_markov_switching(_synthetic(1200, seed=3, start=1), n_starts=3, seed=0)
    assert fit.means[0] < fit.means[1]
    assert fit.labels == ("low", "elevated")


def test_expected_durations(big_fit: RegimeFit) -> None:
    np.testing.assert_allclose(
        big_fit.expected_durations, 1.0 / (1.0 - np.diag(big_fit.transition))
    )


def test_deterministic_given_seed() -> None:
    y = _synthetic(600, seed=5)
    a = fit_markov_switching(y, n_starts=3, seed=11)
    b = fit_markov_switching(y, n_starts=3, seed=11)
    assert a.llf == b.llf
    np.testing.assert_array_equal(a.means, b.means)


def test_failed_starts_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    original = MarkovRegression.fit
    calls = {"n": 0}

    def flaky(self: MarkovRegression, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MarkovRegression, "fit", flaky)
    fit = fit_markov_switching(_synthetic(600, seed=5), n_starts=3, seed=0)
    assert np.isfinite(fit.llf)


def test_all_starts_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(self: MarkovRegression, *args: object, **kwargs: object) -> object:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(MarkovRegression, "fit", broken)
    with pytest.raises(RuntimeError, match="all 3 starts"):
        fit_markov_switching(_synthetic(300, seed=5), n_starts=3, seed=0)


def test_annualized_inflation_pct() -> None:
    s = pd.Series([0.0025])
    assert annualized_inflation_pct(s).iloc[0] == pytest.approx(3.0)


def test_reordering_when_raw_state_zero_is_high_mean() -> None:
    # Real data fits with statsmodels state 0 = high mean, so exercise that path explicitly.
    p = np.array([[0.98, 0.02], [0.10, 0.90]])  # true: low stays 0.98, high stays 0.90
    rng = np.random.default_rng(21)
    s = simulate_markov_chain(p, 3000, rng)
    y = np.where(s == 0, 2.0, 8.0) + np.where(s == 0, 1.0, 3.0) * rng.standard_normal(3000)
    series = pd.Series(y, index=pd.date_range("1900-01-31", periods=3000, freq="ME"))
    model = MarkovRegression(series, k_regimes=2, trend="c", switching_variance=True)
    res = model.fit(start_params=[0.9, 0.02, 8.0, 2.0, 9.0, 1.0], disp=False)
    assert res.params["const[0]"] > res.params["const[1]"]  # raw state 0 is the high-mean state
    fit = _to_regime_fit(res, 2)
    assert fit.state_order == (1, 0)
    assert fit.means[0] < fit.means[1]
    assert fit.variances[0] < fit.variances[1]
    assert fit.transition[0, 0] == pytest.approx(0.98, abs=0.01)
    assert fit.transition[1, 1] == pytest.approx(0.90, abs=0.03)
    np.testing.assert_allclose(fit.expected_durations, res.expected_durations[[1, 0]], rtol=1e-8)
    np.testing.assert_allclose(fit.smoothed["low"], res.smoothed_marginal_probabilities[1])
    np.testing.assert_allclose(fit.filtered["elevated"], res.filtered_marginal_probabilities[0])


def _ar_regime_series(n: int, seed: int, phi: float = 0.5) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(TRUE_P, n, rng)
    y = np.empty(n)
    deviation = 0.0
    for t in range(n):
        deviation = phi * deviation + TRUE_SDS[s[t]] * rng.standard_normal()
        y[t] = TRUE_MEANS[s[t]] + deviation
    return pd.Series(y, index=pd.date_range("1900-01-31", periods=n, freq="ME"))


def test_ar1_variant_recovers_persistence() -> None:
    y = _ar_regime_series(3000, seed=4)
    fit = fit_markov_switching(y, n_starts=3, seed=0, order=1)
    se = float(np.sqrt(fit.raw_cov.loc["ar.L1", "ar.L1"]))
    assert abs(float(fit.raw_params["ar.L1"]) - 0.5) < 4 * se
    assert fit.smoothed.index[0] == y.index[1]  # one month lost to the lag
    assert fit.means[0] < fit.means[1]
    assert fit.transition_dirichlet is None
