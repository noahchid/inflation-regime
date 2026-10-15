"""5-year horizon analysis per regime model: allocations, resampling, simulation, stress tests."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inflation_regime.config import Config, SimulationConfig
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.optimize.mixture import mixture_moments
from inflation_regime.optimize.resampled import (
    bootstrap_moment_pool,
    regime_difference,
    resampled_allocations,
    weights_or_nan,
)
from inflation_regime.optimize.risk import (
    RISK_METRICS,
    deflate,
    fan_chart,
    portfolio_returns,
    risk_metrics,
    wealth,
)
from inflation_regime.pipeline import INFEASIBLE_STATUS, WRITTEN_COLUMN_NAMES, CoreResults
from inflation_regime.regimes.markov import RegimeFit
from inflation_regime.regimes.moments import (
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
)
from inflation_regime.regimes.variants import VARIANT_SPECS
from inflation_regime.rng import make_rng
from inflation_regime.simulate.historical import (
    hard_labels,
    simulate_regime_bootstrap,
    window_labels,
)
from inflation_regime.simulate.regime_paths import (
    constant_regime_paths,
    draw_transition_matrices,
    simulate_regime_paths,
    switch_regime_paths,
)
from inflation_regime.simulate.student_t import fit_pooled_df, simulate_student_t


def benchmark_portfolios(assets: Sequence[str]) -> dict[str, dict[str, float]]:
    portfolios: dict[str, dict[str, float]] = {}
    if "equity" in assets and "bond" in assets:
        portfolios["60_40"] = {"equity": 0.6, "bond": 0.4}
    portfolios["equal_weight"] = {a: 1.0 / len(assets) for a in assets}
    return portfolios


BENCHMARKS = benchmark_portfolios(RISKY_ASSETS)
ENGINES = ("parametric", "bootstrap")
SCENARIOS = ("model", "all_low", "all_elevated", "switch")
REPLAY = "replay_1970s"
# Portfolio whose 5-year outcome spread is compared with and without parameter uncertainty:
# the first feasible of these (benchmarks are always feasible).
UNCERTAINTY_FOCUS = ("horizon", "static", "equal_weight")
_POOL, _TRANSITIONS, _ASSIGN, _PATHS, _ENGINE, _SHOCKS_ONLY = range(6)

Row = dict[str, float | str]


@dataclass(frozen=True)
class HorizonResults:
    point_allocations: pd.DataFrame
    resampled_summary: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty: pd.DataFrame
    degrees_of_freedom: pd.DataFrame
    diagnostics: pd.DataFrame


@dataclass(frozen=True)
class ModelHorizon:
    model: str
    point_allocations: pd.DataFrame
    resampled_summary: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty: pd.DataFrame
    df: float
    diagnostics: dict[str, int]


def point_weights(
    panel: pd.DataFrame,
    probs: pd.DataFrame,
    start_probs: np.ndarray,
    transition: np.ndarray,
    horizon: int,
    assets: Sequence[str],
) -> dict[str, np.ndarray]:
    moments = regime_moments(panel, probs)
    labels = [str(c) for c in probs.columns]
    simple = [
        simple_excess_moments(*moments.for_regime(label), moments.columns, assets)
        for label in labels
    ]
    weights = {label: weights_or_nan(*simple[i]) for i, label in enumerate(labels)}
    static = unconditional_moments(panel)
    weights["static"] = weights_or_nan(
        *simple_excess_moments(*static.for_regime("all"), static.columns, assets)
    )
    mu, cov = mixture_moments(
        start_probs,
        transition,
        np.array([s[0] for s in simple]),
        np.array([s[1] for s in simple]),
        horizon,
    )
    weights["horizon"] = weights_or_nan(mu, cov)
    return weights


def _frame(rows: dict[Any, Any], names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=names)
    return frame


def _allocation_rows(
    model: str, weights: dict[str, np.ndarray], assets: Sequence[str]
) -> dict[tuple[str, str], Row]:
    rows: dict[tuple[str, str], Row] = {}
    for question, w in weights.items():
        status = INFEASIBLE_STATUS if np.isnan(w).any() else "optimal"
        rows[(model, question)] = {**dict(zip(assets, w.tolist(), strict=True)), "status": status}
    return rows


def _portfolios(
    weights: dict[str, np.ndarray], assets: Sequence[str]
) -> dict[str, dict[str, float]]:
    feasible = {
        name: dict(zip(assets, w.tolist(), strict=True))
        for name, w in weights.items()
        if not np.isnan(w).any()
    }
    return {**feasible, **benchmark_portfolios(assets)}


def _real_wealth(
    sims: np.ndarray, columns: list[str], weights: dict[str, float], rebalance: str
) -> np.ndarray:
    nominal = wealth(portfolio_returns(sims, columns, weights, rebalance))
    return deflate(nominal, sims[..., columns.index("inflation")])


def _quantile_row(portfolio: str, terminal: np.ndarray) -> Row:
    p05, p50, p95 = np.quantile(terminal, [0.05, 0.5, 0.95])
    return {
        "portfolio": portfolio,
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
        "interval_width": float(p95 - p05),
    }


def analyze_regime_model(
    panel: pd.DataFrame,
    fit: RegimeFit,
    model: str,
    sim: SimulationConfig,
    seed: int,
    key: int,
    assets: Sequence[str] = RISKY_ASSETS,
) -> ModelHorizon:
    """Point, resampled, and simulated 5-year analysis for one regime model."""
    common = panel.index.intersection(fit.smoothed.index)
    panel = panel.loc[common]
    probs = fit.smoothed.loc[common]
    columns = [str(c) for c in panel.columns]
    history = panel.to_numpy(dtype=float)
    horizon, n_paths = sim.horizon_months, sim.n_paths
    k = len(fit.labels)
    start = fit.current_probabilities()

    point = point_weights(panel, probs, start, fit.transition, horizon, assets)
    allocation_rows = _allocation_rows(model, point, assets)

    pool = bootstrap_moment_pool(
        panel, probs.assign(all=1.0), sim.n_resamples, sim.block_length, make_rng(seed, key, _POOL)
    )
    m = pool.log_mean.shape[0]
    diagnostics = {"n_resamples": sim.n_resamples, "n_used": m, "n_failed": pool.n_failed}
    if sim.parameter_uncertainty:
        transitions = draw_transition_matrices(fit, m, make_rng(seed, key, _TRANSITIONS))
    else:
        transitions = np.broadcast_to(fit.transition, (m, k, k)).copy()
    resampled = resampled_allocations(pool, fit.labels, start, transitions, horizon, assets)
    diff = regime_difference(resampled, high=fit.labels[-1], low=fit.labels[0])

    moments = regime_moments(panel, probs)
    df = fit_pooled_df(history, probs.to_numpy(dtype=float), moments.log_mean, moments.log_cov)

    assign = make_rng(seed, key, _ASSIGN)
    pool_index: np.ndarray | None
    if sim.parameter_uncertainty:
        sim_mean, sim_cov = pool.log_mean[:, :k], pool.log_cov[:, :k]
        pool_index = assign.integers(m, size=n_paths)
        path_transitions = transitions[assign.integers(m, size=n_paths)]
    else:
        sim_mean, sim_cov = moments.log_mean[None], moments.log_cov[None]
        pool_index, path_transitions = None, fit.transition
    scenarios = {
        "model": simulate_regime_paths(
            start, path_transitions, n_paths, horizon, make_rng(seed, key, _PATHS)
        ),
        "all_low": constant_regime_paths(n_paths, horizon, 0),
        "all_elevated": constant_regime_paths(n_paths, horizon, k - 1),
        "switch": switch_regime_paths(n_paths, horizon, 0, k - 1, sim.switch_month),
    }
    labels = hard_labels(probs)
    portfolios = _portfolios(point, assets)
    metric_rows: dict[tuple[str, str, str, str], dict[str, float]] = {}
    fans: list[pd.DataFrame] = []
    model_parametric = np.empty(0)
    for si, (scenario, paths) in enumerate(scenarios.items()):
        for ei, engine in enumerate(ENGINES):
            rng = make_rng(seed, key, _ENGINE, si, ei)
            if engine == "parametric":
                sims = simulate_student_t(paths, sim_mean, sim_cov, df, rng, pool_index)
            else:
                sims = simulate_regime_bootstrap(history, labels, paths, sim.block_length, rng)
            if scenario == "model" and engine == "parametric":
                model_parametric = sims
            for name, weights in portfolios.items():
                metric_rows[(model, engine, scenario, name)] = risk_metrics(
                    sims, columns, weights, sim.rebalance
                )
                if scenario == "model":
                    chart = fan_chart(_real_wealth(sims, columns, weights, sim.rebalance))
                    chart.index = pd.MultiIndex.from_product(
                        [[model], [engine], [name], chart.index],
                        names=["model", "engine", "portfolio", "month"],
                    )
                    fans.append(chart)
    replay = simulate_regime_bootstrap(
        history,
        window_labels(pd.DatetimeIndex(panel.index), sim.replay_start, sim.replay_end),
        constant_regime_paths(n_paths, horizon, 0),
        sim.block_length,
        make_rng(seed, key, _ENGINE, len(SCENARIOS), 1),
    )
    for name, weights in portfolios.items():
        metric_rows[(model, "bootstrap", REPLAY, name)] = risk_metrics(
            replay, columns, weights, sim.rebalance
        )

    uncertainty_rows: dict[tuple[str, str], Row] = {}
    focus = next(name for name in UNCERTAINTY_FOCUS if name in portfolios)
    if sim.parameter_uncertainty:
        # The main model/parametric run already carries parameter uncertainty.
        uncertainty_rows[(model, "with_parameter_uncertainty")] = _quantile_row(
            focus, _real_wealth(model_parametric, columns, portfolios[focus], sim.rebalance)[:, -1]
        )
    shock_rng = make_rng(seed, key, _SHOCKS_ONLY)
    point_paths = simulate_regime_paths(start, fit.transition, n_paths, horizon, shock_rng)
    shocks_only = simulate_student_t(
        point_paths, moments.log_mean[None], moments.log_cov[None], df, shock_rng
    )
    uncertainty_rows[(model, "shocks_only")] = _quantile_row(
        focus, _real_wealth(shocks_only, columns, portfolios[focus], sim.rebalance)[:, -1]
    )

    stress_metrics = _frame(metric_rows, ["model", "engine", "scenario", "portfolio"])
    return ModelHorizon(
        model=model,
        point_allocations=_frame(allocation_rows, ["model", "question"])[[*assets, "status"]],
        resampled_summary=pd.concat({model: resampled.summary()}, names=["model"]),
        regime_difference=pd.concat({model: diff}, names=["model", "asset"]),
        stress_metrics=stress_metrics[list(RISK_METRICS)],
        fan_charts=pd.concat(fans),
        uncertainty=_frame(uncertainty_rows, ["model", "setting"]),
        df=df,
        diagnostics=diagnostics,
    )


def run_horizon_analysis(core: CoreResults, cfg: Config) -> HorizonResults:
    parts = [
        analyze_regime_model(
            core.panel,
            core.variant_fits[model],
            model,
            cfg.simulation,
            cfg.seed,
            list(VARIANT_SPECS).index(model),
        )
        for model in cfg.simulation.regime_models
    ]
    return HorizonResults(
        point_allocations=pd.concat([p.point_allocations for p in parts]),
        resampled_summary=pd.concat([p.resampled_summary for p in parts]),
        regime_difference=pd.concat([p.regime_difference for p in parts]),
        stress_metrics=pd.concat([p.stress_metrics for p in parts]),
        fan_charts=pd.concat([p.fan_charts for p in parts]),
        uncertainty=pd.concat([p.uncertainty for p in parts]),
        degrees_of_freedom=pd.DataFrame({"df": {p.model: p.df for p in parts}}).rename_axis(
            "model"
        ),
        diagnostics=pd.DataFrame.from_dict(
            {p.model: p.diagnostics for p in parts}, orient="index"
        ).rename_axis("model"),
    )


def _label_proxy(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=WRITTEN_COLUMN_NAMES, index=WRITTEN_COLUMN_NAMES)


def write_horizon_outputs(results: HorizonResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "horizon_allocations.csv": results.point_allocations,
        "resampled_allocations.csv": results.resampled_summary,
        "regime_difference.csv": results.regime_difference,
        "stress_metrics.csv": results.stress_metrics,
        "fan_charts.csv": results.fan_charts,
        "uncertainty_decomposition.csv": results.uncertainty,
        "student_t_df.csv": results.degrees_of_freedom,
        "run_diagnostics.csv": results.diagnostics,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        _label_proxy(table).to_csv(path)
        paths.append(path)
    return paths
