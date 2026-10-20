"""5-year horizon analysis per regime model: allocations, resampling, simulation, stress tests."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import Config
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

BENCHMARKS: dict[str, dict[str, float]] = {
    "60_40": {"equity": 0.6, "bond": 0.4},
    "equal_weight": {a: 1.0 / len(RISKY_ASSETS) for a in RISKY_ASSETS},
}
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


def _point_weights(panel: pd.DataFrame, fit: RegimeFit, horizon: int) -> dict[str, np.ndarray]:
    moments = regime_moments(panel, fit.smoothed)
    simple = [
        simple_excess_moments(*moments.for_regime(label), moments.columns, RISKY_ASSETS)
        for label in fit.labels
    ]
    weights = {label: weights_or_nan(*simple[i]) for i, label in enumerate(fit.labels)}
    static = unconditional_moments(panel)
    weights["static"] = weights_or_nan(
        *simple_excess_moments(*static.for_regime("all"), static.columns, RISKY_ASSETS)
    )
    mu, cov = mixture_moments(
        fit.current_probabilities(),
        fit.transition,
        np.array([s[0] for s in simple]),
        np.array([s[1] for s in simple]),
        horizon,
    )
    weights["horizon"] = weights_or_nan(mu, cov)
    return weights


def _allocation_rows(model: str, weights: dict[str, np.ndarray]) -> dict[tuple[str, str], Row]:
    rows: dict[tuple[str, str], Row] = {}
    for question, w in weights.items():
        status = INFEASIBLE_STATUS if np.isnan(w).any() else "optimal"
        rows[(model, question)] = {
            **dict(zip(RISKY_ASSETS, w.tolist(), strict=True)),
            "status": status,
        }
    return rows


def _portfolios(weights: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    feasible = {
        name: dict(zip(RISKY_ASSETS, w.tolist(), strict=True))
        for name, w in weights.items()
        if not np.isnan(w).any()
    }
    return {**feasible, **BENCHMARKS}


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


def run_horizon_analysis(core: CoreResults, cfg: Config) -> HorizonResults:
    sim = cfg.simulation
    panel = core.panel
    columns = [str(c) for c in panel.columns]
    history = panel.to_numpy(dtype=float)
    horizon, n_paths = sim.horizon_months, sim.n_paths
    allocation_rows: dict[tuple[str, str], Row] = {}
    summaries: list[pd.DataFrame] = []
    differences: list[pd.DataFrame] = []
    metric_rows: dict[tuple[str, str, str, str], dict[str, float]] = {}
    fans: list[pd.DataFrame] = []
    uncertainty_rows: dict[tuple[str, str], Row] = {}
    dfs: dict[str, float] = {}
    diagnostics: dict[str, dict[str, int]] = {}

    for model in sim.regime_models:
        key = list(VARIANT_SPECS).index(model)
        fit = core.variant_fits[model]
        k = len(fit.labels)
        start = fit.current_probabilities()

        point = _point_weights(panel, fit, horizon)
        allocation_rows.update(_allocation_rows(model, point))

        probs = fit.smoothed.assign(all=1.0)
        pool = bootstrap_moment_pool(
            panel, probs, sim.n_resamples, sim.block_length, make_rng(cfg.seed, key, _POOL)
        )
        m = pool.log_mean.shape[0]
        diagnostics[model] = {
            "n_resamples": sim.n_resamples,
            "n_used": m,
            "n_failed": pool.n_failed,
        }
        if sim.parameter_uncertainty:
            transitions = draw_transition_matrices(fit, m, make_rng(cfg.seed, key, _TRANSITIONS))
        else:
            transitions = np.broadcast_to(fit.transition, (m, k, k)).copy()
        resampled = resampled_allocations(
            pool, fit.labels, start, transitions, horizon, RISKY_ASSETS
        )
        summaries.append(pd.concat({model: resampled.summary()}, names=["model"]))
        diff = regime_difference(resampled, high=fit.labels[-1], low=fit.labels[0])
        differences.append(pd.concat({model: diff}, names=["model", "asset"]))

        moments = regime_moments(panel, fit.smoothed)
        df = fit_pooled_df(
            history, fit.smoothed.to_numpy(dtype=float), moments.log_mean, moments.log_cov
        )
        dfs[model] = df

        assign = make_rng(cfg.seed, key, _ASSIGN)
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
                start, path_transitions, n_paths, horizon, make_rng(cfg.seed, key, _PATHS)
            ),
            "all_low": constant_regime_paths(n_paths, horizon, 0),
            "all_elevated": constant_regime_paths(n_paths, horizon, k - 1),
            "switch": switch_regime_paths(n_paths, horizon, 0, k - 1, sim.switch_month),
        }
        labels = hard_labels(fit.smoothed)
        portfolios = _portfolios(point)
        model_parametric = np.empty(0)
        for si, (scenario, paths) in enumerate(scenarios.items()):
            for ei, engine in enumerate(ENGINES):
                rng = make_rng(cfg.seed, key, _ENGINE, si, ei)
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
        replay_labels = window_labels(
            pd.DatetimeIndex(panel.index), sim.replay_start, sim.replay_end
        )
        replay = simulate_regime_bootstrap(
            history,
            replay_labels,
            constant_regime_paths(n_paths, horizon, 0),
            sim.block_length,
            make_rng(cfg.seed, key, _ENGINE, len(SCENARIOS), 1),
        )
        for name, weights in portfolios.items():
            metric_rows[(model, "bootstrap", REPLAY, name)] = risk_metrics(
                replay, columns, weights, sim.rebalance
            )

        focus = next(name for name in UNCERTAINTY_FOCUS if name in portfolios)
        if sim.parameter_uncertainty:
            # The main model/parametric run already carries parameter uncertainty.
            uncertainty_rows[(model, "with_parameter_uncertainty")] = _quantile_row(
                focus,
                _real_wealth(model_parametric, columns, portfolios[focus], sim.rebalance)[:, -1],
            )
        shock_rng = make_rng(cfg.seed, key, _SHOCKS_ONLY)
        point_paths = simulate_regime_paths(start, fit.transition, n_paths, horizon, shock_rng)
        shocks_only = simulate_student_t(
            point_paths, moments.log_mean[None], moments.log_cov[None], df, shock_rng
        )
        uncertainty_rows[(model, "shocks_only")] = _quantile_row(
            focus, _real_wealth(shocks_only, columns, portfolios[focus], sim.rebalance)[:, -1]
        )

    point_allocations = pd.DataFrame.from_dict(allocation_rows, orient="index")
    point_allocations.index = pd.MultiIndex.from_tuples(
        point_allocations.index, names=["model", "question"]
    )
    stress_metrics = pd.DataFrame.from_dict(metric_rows, orient="index")[list(RISK_METRICS)]
    stress_metrics.index = pd.MultiIndex.from_tuples(
        stress_metrics.index, names=["model", "engine", "scenario", "portfolio"]
    )
    uncertainty = pd.DataFrame.from_dict(uncertainty_rows, orient="index")
    uncertainty.index = pd.MultiIndex.from_tuples(uncertainty.index, names=["model", "setting"])
    return HorizonResults(
        point_allocations=point_allocations[[*RISKY_ASSETS, "status"]],
        resampled_summary=pd.concat(summaries),
        regime_difference=pd.concat(differences),
        stress_metrics=stress_metrics,
        fan_charts=pd.concat(fans),
        uncertainty=uncertainty,
        degrees_of_freedom=pd.DataFrame({"df": dfs}).rename_axis("model"),
        diagnostics=pd.DataFrame.from_dict(diagnostics, orient="index").rename_axis("model"),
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
