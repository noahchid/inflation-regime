import numpy as np
import pytest

from inflation_regime.optimize.risk import (
    RISK_METRICS,
    cvar,
    deflate,
    fan_chart,
    max_drawdown,
    portfolio_returns,
    risk_metrics,
    wealth,
)

COLUMNS = ["inflation", "cash", "a", "b"]


def _constant(n: int, horizon: int, monthly_simple: dict[str, float]) -> np.ndarray:
    values = np.array([np.log1p(monthly_simple.get(c, 0.0)) for c in COLUMNS])
    return np.broadcast_to(values, (n, horizon, len(COLUMNS))).copy()


def test_monthly_rebalance() -> None:
    x = _constant(1, 3, {"a": 0.10, "b": 0.0})
    np.testing.assert_allclose(portfolio_returns(x, COLUMNS, {"a": 0.5, "b": 0.5}), 0.05)


def test_annual_rebalance_drifts_then_resets() -> None:
    x = _constant(1, 13, {"a": 0.10, "b": 0.0})
    r = portfolio_returns(x, COLUMNS, {"a": 0.5, "b": 0.5}, rebalance="annual")[0]
    assert r[0] == pytest.approx(0.05)
    assert r[1] == pytest.approx((0.55 * 1.1 + 0.5) / 1.05 - 1)
    assert r[12] == pytest.approx(0.05)  # reset to target weights after 12 months


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum"):
        portfolio_returns(_constant(1, 2, {}), COLUMNS, {"a": 0.5, "b": 0.4})


def test_wealth_and_deflation() -> None:
    w = wealth(np.full((1, 3), 0.01))
    np.testing.assert_allclose(w, [[1.01, 1.01**2, 1.01**3]])
    real = deflate(np.ones((1, 3)), np.full((1, 3), 0.01))
    np.testing.assert_allclose(real, [[np.exp(-0.01), np.exp(-0.02), np.exp(-0.03)]])


def test_max_drawdown() -> None:
    paths = np.array([[1.1, 0.88, 0.99, 1.2], [0.9, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(max_drawdown(paths), [0.2, 0.1])


def test_cvar() -> None:
    assert cvar(np.arange(1.0, 101.0), 0.05) == pytest.approx(3.0)
    assert cvar(np.array([5.0, -1.0]), 0.05) == pytest.approx(-1.0)


def test_risk_metrics_on_constant_paths() -> None:
    x = _constant(10, 24, {"inflation": 0.002, "cash": 0.005, "a": 0.01})
    m = risk_metrics(x, COLUMNS, {"a": 1.0})
    assert set(m) == set(RISK_METRICS)
    assert m["ann_return_median"] == pytest.approx(1.01**12 - 1)
    assert m["ann_real_return_median"] == pytest.approx((1.01 / 1.002) ** 12 - 1)
    assert m["prob_real_loss"] == 0.0
    assert m["max_drawdown_median"] == pytest.approx(0.0)
    assert np.isnan(m["sharpe"])  # zero excess volatility: Sharpe undefined, not infinite


def test_sharpe_formula() -> None:
    x = np.zeros((2, 1, 4))
    x[0, 0, 2], x[1, 0, 2] = np.log1p(0.01), np.log1p(0.03)
    m = risk_metrics(x, COLUMNS, {"a": 1.0})
    assert m["sharpe"] == pytest.approx(0.02 * 12 / (0.01 * np.sqrt(12)))


def test_fan_chart() -> None:
    real = np.vstack([np.full(3, v) for v in np.linspace(0.5, 1.5, 101)])
    chart = fan_chart(real)
    assert list(chart.columns) == ["q05", "q25", "q50", "q75", "q95"]
    assert list(chart.index) == [1, 2, 3]
    assert chart.loc[1, "q50"] == pytest.approx(1.0)
