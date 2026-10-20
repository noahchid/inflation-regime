"""Walk-forward backtest: regime-aware horizon allocations vs static and simple benchmarks.

Protocol (one decision every `hold_months`, starting at `first_decision`):

1. Training window: every panel month up to `t - signal_lag_months` (CPI for month t is
   only published in month t+1, so the default lag of one month keeps the information set
   to what was actually available at the decision date).
2. Re-estimate the regime model on that window only (multi-start MS fit), then the
   probability-weighted regime moments and the unconditional moments.
3. Horizon-optimal weights: tangency portfolio of the regime-mixture moments over the next
   `horizon_months`, starting from the filtered regime probabilities at the end of the
   window projected forward `signal_lag_months` steps (a nowcast for `t`).
   Fallbacks, recorded in the decision log: static weights if the horizon problem is
   infeasible or a regime is too thin to estimate; equal weight if static is infeasible too.
4. Hold the target weights for months `t+1 .. t+hold_months`, rebalancing monthly; no
   transaction costs.

Nothing published after `t` enters step 2 or 3 (pinned by corruption tests). Realized-inflation
period labels in `period_performance` are applied ex post, for attribution only.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import BacktestConfig, Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.data.parsers import month_end_index
from inflation_regime.optimize.resampled import weights_or_nan
from inflation_regime.optimize.risk import max_drawdown
from inflation_regime.pipeline import WRITTEN_COLUMN_NAMES
from inflation_regime.regimes.markov import annualized_inflation_pct, fit_markov_switching
from inflation_regime.regimes.moments import (
    ThinRegimeError,
    simple_excess_moments,
    unconditional_moments,
)
from inflation_regime.regimes.variants import VARIANT_SPECS
from inflation_regime.rng import make_rng
from inflation_regime.simulate.bootstrap import stationary_bootstrap_indices
from inflation_regime.stress import point_weights

BENCHMARK_STRATEGIES = ("static_optimum", "60_40", "equal_weight")
_EQUAL = np.full(len(RISKY_ASSETS), 1.0 / len(RISKY_ASSETS))
_SIXTY_FORTY = np.array(
    [0.6 if a == "equity" else 0.4 if a == "bond" else 0.0 for a in RISKY_ASSETS]
)
_SHARPE_TEST_KEY = 7


@dataclass(frozen=True)
class BacktestResults:
    returns: pd.DataFrame
    weights: pd.DataFrame
    summary: pd.DataFrame
    sharpe_tests: pd.DataFrame
    period_performance: pd.DataFrame


def decision_positions(index: pd.DatetimeIndex, first_decision: str, hold_months: int) -> list[int]:
    start = int(index.searchsorted(month_end_index(pd.PeriodIndex([first_decision], freq="M"))[0]))
    return list(range(start, len(index) - 1, hold_months))


def static_weights(train: pd.DataFrame) -> tuple[np.ndarray, str]:
    moments = unconditional_moments(train)
    w = weights_or_nan(
        *simple_excess_moments(*moments.for_regime("all"), moments.columns, RISKY_ASSETS)
    )
    return (w, "static") if not np.isnan(w).any() else (_EQUAL.copy(), "equal_weight")


def regime_weights(
    train: pd.DataFrame, model: str, cfg: BacktestConfig, seed: int
) -> tuple[np.ndarray, str, float]:
    switching_mean, switching_variance = VARIANT_SPECS[model]
    fit = fit_markov_switching(
        annualized_inflation_pct(train["inflation"]),
        n_starts=cfg.n_starts,
        seed=seed,
        switching_mean=switching_mean,
        switching_variance=switching_variance,
    )
    # The window ends `signal_lag_months` before the decision (CPI release lag); project the
    # last filtered probabilities forward to nowcast the regime at the decision date.
    nowcast = fit.current_probabilities() @ np.linalg.matrix_power(
        fit.transition, cfg.signal_lag_months
    )
    p_top = float(nowcast[-1])
    try:
        weights = point_weights(
            train,
            fit.smoothed,
            nowcast,
            fit.transition,
            cfg.horizon_months,
            RISKY_ASSETS,
        )
    except ThinRegimeError:
        # Early decision dates can leave a regime with too few months to estimate.
        w, source = static_weights(train)
        return w, source, p_top
    for source in ("horizon", "static"):
        if not np.isnan(weights[source]).any():
            return weights[source], source, p_top
    return _EQUAL.copy(), "equal_weight", p_top


def annualized_sharpe(excess: np.ndarray) -> float:
    return float(np.mean(excess) * 12 / (np.std(excess, ddof=1) * np.sqrt(12)))


def sharpe_difference_test(
    r_a: np.ndarray,
    r_b: np.ndarray,
    cash: np.ndarray,
    n_bootstrap: int,
    block_length: float,
    rng: np.random.Generator,
    level: float = 0.95,
) -> dict[str, float]:
    ea, eb = np.asarray(r_a) - cash, np.asarray(r_b) - cash
    observed = annualized_sharpe(ea) - annualized_sharpe(eb)
    n = len(ea)
    draws = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n, n, block_length, rng)
        draws[b] = annualized_sharpe(ea[idx]) - annualized_sharpe(eb[idx])
    tail = (1.0 - level) / 2.0 * 100.0
    lower, upper = np.percentile(draws, [tail, 100.0 - tail])
    # Two-sided p-value by inverting the same percentile bootstrap that gives the interval,
    # so "interval excludes zero" and "p < 1 - level" always agree.
    share_below = float(np.mean(draws <= 0.0))
    share_above = float(np.mean(draws >= 0.0))
    p_value = min(1.0, 2.0 * min(share_below, share_above))
    return {
        "sharpe_diff": observed,
        "lower": float(lower),
        "upper": float(upper),
        "p_value": p_value,
    }


def _period_metrics(returns: pd.Series, cash: pd.Series, inflation: pd.Series) -> dict[str, float]:
    r = returns.to_numpy(dtype=float)
    n = len(r)
    growth = np.prod(1.0 + r)
    excess = r - cash.to_numpy(dtype=float)
    return {
        "n_months": float(n),
        "ann_return": float(growth ** (12 / n) - 1),
        "ann_real_return": float((growth / np.exp(inflation.sum())) ** (12 / n) - 1),
        "ann_volatility": float(np.std(r, ddof=1) * np.sqrt(12)) if n > 1 else np.nan,
        "sharpe": annualized_sharpe(excess) if n > 1 else np.nan,
    }


def attribution_periods(
    panel: pd.DataFrame,
    months: pd.DatetimeIndex,
    threshold: float,
    episodes: tuple[tuple[str, str], ...],
) -> dict[str, pd.DatetimeIndex]:
    """Ex-post labels for realized months (attribution only; never used for decisions)."""
    yoy = (100.0 * np.expm1(panel["inflation"].rolling(12).sum())).reindex(months)
    periods = {
        "all": months,
        f"yoy_above_{threshold:g}pct": months[(yoy > threshold).to_numpy()],
        f"yoy_at_or_below_{threshold:g}pct": months[(yoy <= threshold).to_numpy()],
    }
    period_index = months.to_period("M")
    for start, end in episodes:
        inside = months[
            (period_index >= pd.Period(start, "M")) & (period_index <= pd.Period(end, "M"))
        ]
        if len(inside):
            periods[f"episode_{start}_{end}"] = inside
    return periods


def _performance(returns: pd.Series, cash: pd.Series, inflation: pd.Series) -> dict[str, float]:
    r = returns.to_numpy(dtype=float)
    n = len(r)
    growth = np.prod(1.0 + r)
    real_growth = growth / np.exp(inflation.sum())
    nominal_wealth = np.cumprod(1.0 + r)[None, :]
    return {
        "ann_return": float(growth ** (12 / n) - 1),
        "ann_real_return": float(real_growth ** (12 / n) - 1),
        "ann_volatility": float(np.std(r, ddof=1) * np.sqrt(12)),
        "sharpe": annualized_sharpe(r - cash.to_numpy(dtype=float)),
        "max_drawdown": float(max_drawdown(nominal_wealth)[0]),
        "n_months": float(n),
    }


def run_backtest(panel: pd.DataFrame, cfg: Config) -> BacktestResults:
    bt = cfg.backtest
    index = pd.DatetimeIndex(panel.index)
    simple = np.expm1(panel[list(RISKY_ASSETS)].to_numpy(dtype=float))
    strategies = [f"regime_{m}" for m in bt.regime_models] + list(BENCHMARK_STRATEGIES)
    pieces: dict[str, list[pd.Series]] = {s: [] for s in strategies}
    weight_rows: dict[tuple[pd.Timestamp, str], dict[str, float | str]] = {}
    previous: dict[str, np.ndarray] = {}
    for pos in decision_positions(index, bt.first_decision, bt.hold_months):
        # Information set: data published by the decision date, i.e. through t - lag.
        train = panel.iloc[: pos + 1 - bt.signal_lag_months]
        hold = slice(pos + 1, min(pos + 1 + bt.hold_months, len(index)))
        # Year-over-year CPI inflation known at the decision date (for the decision log).
        yoy_now = 100.0 * float(np.expm1(train["inflation"].iloc[-12:].sum()))
        chosen: dict[str, tuple[np.ndarray, str, float]] = {
            f"regime_{m}": regime_weights(train, m, bt, cfg.seed) for m in bt.regime_models
        }
        chosen["static_optimum"] = (*static_weights(train), np.nan)
        chosen["60_40"] = (_SIXTY_FORTY, "fixed", np.nan)
        chosen["equal_weight"] = (_EQUAL, "fixed", np.nan)
        for strategy, (w, source, p_top) in chosen.items():
            turnover = (
                0.5 * float(np.abs(w - previous[strategy]).sum())
                if strategy in previous
                else np.nan
            )
            previous[strategy] = w
            weight_rows[(index[pos], strategy)] = {
                **dict(zip(RISKY_ASSETS, w.tolist(), strict=True)),
                "source": source,
                "p_elevated": p_top,
                "yoy_inflation": yoy_now,
                "turnover": turnover,
            }
            pieces[strategy].append(pd.Series(simple[hold] @ w, index=index[hold]))
    returns = pd.DataFrame({s: pd.concat(pieces[s]) for s in strategies})
    cash = np.expm1(panel["cash"]).loc[returns.index]
    inflation = panel["inflation"].loc[returns.index]
    weights = pd.DataFrame.from_dict(weight_rows, orient="index")
    weights.index = pd.MultiIndex.from_tuples(weights.index, names=["decision", "strategy"])
    summary = pd.DataFrame(
        {s: _performance(returns[s], cash, inflation) for s in strategies}
    ).T.rename_axis("strategy")
    summary["avg_decision_turnover"] = (
        weights["turnover"].groupby(level="strategy").mean().reindex(summary.index)
    )
    period_rows: dict[tuple[str, str], dict[str, float]] = {}
    periods = attribution_periods(
        panel, pd.DatetimeIndex(returns.index), bt.attribution_threshold, bt.episodes
    )
    for period, months in periods.items():
        if len(months) == 0:
            continue
        for s in strategies:
            period_rows[(period, s)] = _period_metrics(
                returns.loc[months, s], cash.loc[months], inflation.loc[months]
            )
    period_performance = pd.DataFrame.from_dict(period_rows, orient="index")
    period_performance.index = pd.MultiIndex.from_tuples(
        period_performance.index, names=["period", "strategy"]
    )
    tests: dict[tuple[str, str], dict[str, float]] = {}
    for i, strategy in enumerate(s for s in strategies if s.startswith("regime_")):
        for j, benchmark in enumerate(BENCHMARK_STRATEGIES):
            tests[(strategy, benchmark)] = sharpe_difference_test(
                returns[strategy].to_numpy(),
                returns[benchmark].to_numpy(),
                cash.to_numpy(),
                bt.n_bootstrap,
                bt.block_length,
                make_rng(cfg.seed, _SHARPE_TEST_KEY, i, j),
            )
    sharpe_tests = pd.DataFrame.from_dict(tests, orient="index")
    sharpe_tests.index = pd.MultiIndex.from_tuples(
        sharpe_tests.index, names=["strategy", "benchmark"]
    )
    return BacktestResults(
        returns=returns,
        weights=weights,
        summary=summary,
        sharpe_tests=sharpe_tests,
        period_performance=period_performance,
    )


def write_backtest_outputs(results: BacktestResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "backtest_returns.csv": results.returns,
        "backtest_weights.csv": results.weights.rename(columns=WRITTEN_COLUMN_NAMES),
        "backtest_summary.csv": results.summary,
        "backtest_sharpe_tests.csv": results.sharpe_tests,
        "backtest_period_performance.csv": results.period_performance,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        table.to_csv(path)
        paths.append(path)
    return paths
