import numpy as np
import pandas as pd
import pytest

from inflation_regime.optimize.resampled import (
    ResampledAllocations,
    bootstrap_moment_pool,
    regime_difference,
    resampled_allocations,
)
from inflation_regime.optimize.tangency import max_sharpe_weights
from inflation_regime.regimes.moments import (
    ThinRegimeError,
    regime_moments,
    simple_excess_moments,
)
from inflation_regime.rng import make_rng

COLUMNS = ["cash", "equity", "bond", "gold"]
ASSETS = ["equity", "bond", "gold"]
VOLS = np.array([0.0005, 0.04, 0.02, 0.04])


def _panel(means: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    values = means + VOLS * make_rng(seed).standard_normal((n, 4))
    return pd.DataFrame(values, columns=COLUMNS, index=pd.RangeIndex(n))


def _two_regime(
    gold_high: float, n: int = 1600, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    low = _panel(np.array([0.003, 0.009, 0.004, 0.001]), n // 2, seed)
    high = _panel(np.array([0.003, 0.009, 0.004, gold_high]), n // 2, seed + 1)
    panel = pd.concat([low, high], ignore_index=True)
    elevated = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    probs = pd.DataFrame({"low": 1 - elevated, "elevated": elevated, "all": 1.0})
    return panel, probs


def _identity_transitions(m: int) -> np.ndarray:
    return np.broadcast_to(np.eye(2), (m, 2, 2)).copy()


def test_pool_shape_and_centering() -> None:
    panel, probs = _two_regime(0.012)
    pool = bootstrap_moment_pool(panel, probs, 60, 6.0, make_rng(1))
    assert pool.labels == ("low", "elevated", "all")
    assert pool.log_mean.shape == (60, 3, 4)
    assert pool.log_cov.shape == (60, 3, 4, 4)
    point = regime_moments(panel, probs)
    np.testing.assert_allclose(pool.log_mean.mean(axis=0), point.log_mean, atol=0.002)


def test_true_optimum_inside_resampled_interval() -> None:
    true_mean = np.array([0.003, 0.009, 0.004, 0.005])
    panel = _panel(true_mean, 2000, seed=3)
    probs = pd.DataFrame({"low": 1.0, "all": 1.0}, index=panel.index)
    pool = bootstrap_moment_pool(panel, probs, 200, 6.0, make_rng(4))
    transitions = np.ones((200, 1, 1))
    result = resampled_allocations(pool, ["low"], np.array([1.0]), transitions, 12, ASSETS)
    mu, cov = simple_excess_moments(true_mean, np.diag(VOLS**2), COLUMNS, ASSETS)
    truth = max_sharpe_weights(mu, cov)
    summary = result.summary(level=0.98).loc["low"]
    for asset, w in zip(ASSETS, truth, strict=True):
        assert summary.loc[asset, "lower"] - 1e-6 <= w <= summary.loc[asset, "upper"] + 1e-6


def test_horizon_equals_regime_when_regime_is_absorbing() -> None:
    panel, probs = _two_regime(0.012)
    pool = bootstrap_moment_pool(panel, probs, 20, 6.0, make_rng(5))
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.0, 1.0]), _identity_transitions(20), 60, ASSETS
    )
    q = list(result.questions)
    assert q == ["low", "elevated", "static", "horizon"]
    np.testing.assert_allclose(
        result.weights[:, q.index("horizon")], result.weights[:, q.index("elevated")], atol=1e-5
    )


def _zero_excess_panel(n: int, seed: int) -> pd.DataFrame:
    """Sample moments imply exactly zero simple excess return for every asset."""
    noise = VOLS * make_rng(seed).standard_normal((n, 4))
    noise -= noise.mean(axis=0)
    var = noise.var(axis=0)
    # exp(m_i + var_i/2) == exp(m_cash + var_cash/2)  =>  zero lognormal excess mean
    means = 0.003 + var[0] / 2 - var / 2
    return pd.DataFrame(noise + means, columns=COLUMNS, index=pd.RangeIndex(n))


def test_infeasible_resamples_are_nan_and_counted() -> None:
    # Resampled excess means scatter around zero, so some resamples have no positive asset.
    panel = _zero_excess_panel(300, seed=6)
    probs = pd.DataFrame({"low": 1.0, "all": 1.0}, index=panel.index)
    pool = bootstrap_moment_pool(panel, probs, 60, 6.0, make_rng(7))
    result = resampled_allocations(pool, ["low"], np.array([1.0]), np.ones((60, 1, 1)), 12, ASSETS)
    share = result.summary().loc[("low", "equity"), "feasible_share"]
    assert 0.0 < share < 1.0
    assert np.isnan(result.weights[:, 0]).any()


def test_regime_difference_detects_real_difference() -> None:
    panel, probs = _two_regime(gold_high=0.015)
    pool = bootstrap_moment_pool(panel, probs, 100, 6.0, make_rng(8))
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.5, 0.5]), _identity_transitions(100), 12, ASSETS
    )
    diff = regime_difference(result, high="elevated", low="low")
    assert list(diff.columns) == ["mean_diff", "lower", "upper", "n_used", "regime_dependent"]
    assert bool(diff.loc["gold", "regime_dependent"])
    assert diff.loc["gold", "lower"] > 0


def test_regime_difference_small_when_regimes_identical() -> None:
    panel, probs = _two_regime(gold_high=0.001)
    pool = bootstrap_moment_pool(panel, probs, 100, 6.0, make_rng(9))
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.5, 0.5]), _identity_transitions(100), 12, ASSETS
    )
    diff = regime_difference(result, high="elevated", low="low")
    assert (diff["mean_diff"].abs() < 0.2).all()


def test_thin_resamples_counted_then_fatal() -> None:
    panel = _panel(np.array([0.003, 0.009, 0.004, 0.005]), 400, seed=10)
    elevated = np.zeros(400)
    elevated[:14] = 1.0  # 14 effective months: resamples often fall below 3 x 4 = 12
    probs = pd.DataFrame({"low": 1 - elevated, "elevated": elevated}, index=panel.index)
    with pytest.raises(ThinRegimeError, match="resamples"):
        bootstrap_moment_pool(panel, probs, 50, 20.0, make_rng(11))


def test_summary_layout() -> None:
    weights = np.array([[[0.6, 0.4]], [[0.4, 0.6]], [[np.nan, np.nan]]])
    summary = ResampledAllocations(("low",), ("equity", "bond"), weights).summary()
    assert summary.loc[("low", "equity"), "mean"] == pytest.approx(0.5)
    assert summary.loc[("low", "equity"), "feasible_share"] == pytest.approx(2 / 3)


def test_some_thin_resamples_are_skipped_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    import inflation_regime.optimize.resampled as resampled_module

    original = resampled_module.regime_moments
    calls = {"n": 0}

    def thin_on_first_call(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ThinRegimeError("regime 'elevated' has 3.0 effective months")
        return original(*args, **kwargs)

    monkeypatch.setattr(resampled_module, "regime_moments", thin_on_first_call)
    panel, probs = _two_regime(0.012)
    pool = bootstrap_moment_pool(panel, probs, 20, 6.0, make_rng(12))
    assert pool.n_failed == 1
    assert pool.log_mean.shape[0] == 19
