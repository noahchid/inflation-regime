"""Portfolio paths from simulated log returns, and real-terms risk metrics."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

RISK_METRICS = (
    "ann_return_median",
    "ann_real_return_median",
    "ann_volatility",
    "sharpe",
    "cvar95_real_horizon_return",
    "max_drawdown_median",
    "max_drawdown_p95",
    "prob_real_loss",
)


def portfolio_returns(
    log_returns: np.ndarray,
    columns: Sequence[str],
    weights: Mapping[str, float],
    rebalance: str = "monthly",
) -> np.ndarray:
    w = np.array(list(weights.values()), dtype=float)
    if abs(w.sum() - 1.0) > 1e-8:
        raise ValueError(f"portfolio weights must sum to 1, got {w.sum():.6f}")
    cols = list(columns)
    simple = np.expm1(log_returns[..., [cols.index(a) for a in weights]])
    if rebalance == "monthly":
        return np.asarray(simple @ w)
    if rebalance != "annual":
        raise ValueError(f"unknown rebalance rule {rebalance!r}")
    n_paths, horizon, n_assets = simple.shape
    out = np.empty((n_paths, horizon))
    holdings = np.empty((n_paths, n_assets))
    for h in range(horizon):
        if h % 12 == 0:
            holdings[:] = w
        start_value = holdings.sum(axis=1)
        holdings = holdings * (1.0 + simple[:, h])
        out[:, h] = holdings.sum(axis=1) / start_value - 1.0
    return out


def wealth(returns: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + returns, axis=1)


def deflate(nominal_wealth: np.ndarray, log_inflation: np.ndarray) -> np.ndarray:
    return np.asarray(nominal_wealth / np.exp(np.cumsum(log_inflation, axis=1)))


def max_drawdown(wealth_paths: np.ndarray) -> np.ndarray:
    with_start = np.hstack([np.ones((wealth_paths.shape[0], 1)), wealth_paths])
    peaks = np.maximum.accumulate(with_start, axis=1)
    return np.asarray((1.0 - with_start / peaks).max(axis=1))


def cvar(x: np.ndarray, alpha: float = 0.05) -> float:
    ordered = np.sort(np.asarray(x, dtype=float))
    k = max(1, math.ceil(alpha * len(ordered)))
    return float(ordered[:k].mean())


def risk_metrics(
    log_returns: np.ndarray,
    columns: Sequence[str],
    weights: Mapping[str, float],
    rebalance: str = "monthly",
    alpha: float = 0.05,
) -> dict[str, float]:
    cols = list(columns)
    returns = portfolio_returns(log_returns, cols, weights, rebalance)
    excess = returns - np.expm1(log_returns[..., cols.index("cash")])
    nominal = wealth(returns)
    real = deflate(nominal, log_returns[..., cols.index("inflation")])
    years = returns.shape[1] / 12.0
    drawdowns = max_drawdown(real)
    excess_sd = excess.std()
    sharpe = excess.mean() * 12 / (excess_sd * np.sqrt(12)) if excess_sd > 0 else np.nan
    return {
        "ann_return_median": float(np.median(nominal[:, -1]) ** (1 / years) - 1),
        "ann_real_return_median": float(np.median(real[:, -1]) ** (1 / years) - 1),
        "ann_volatility": float(returns.std() * np.sqrt(12)),
        "sharpe": float(sharpe),
        "cvar95_real_horizon_return": cvar(real[:, -1] - 1.0, alpha),
        "max_drawdown_median": float(np.median(drawdowns)),
        "max_drawdown_p95": float(np.quantile(drawdowns, 0.95)),
        "prob_real_loss": float(np.mean(real[:, -1] < 1.0)),
    }


def fan_chart(
    real_wealth: np.ndarray, quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)
) -> pd.DataFrame:
    values = np.quantile(real_wealth, quantiles, axis=0).T
    columns = [f"q{round(q * 100):02d}" for q in quantiles]
    index = pd.RangeIndex(1, real_wealth.shape[1] + 1, name="month")
    return pd.DataFrame(values, index=index, columns=columns)
