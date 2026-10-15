"""Robustness grid: alternative regime definitions and simulation settings.

Every definition and setting reuses analyze_regime_model; sensitivities on the primary model
share its RNG key (common random numbers) so differences reflect settings, not noise.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from inflation_regime.config import Config, SimulationConfig
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.pipeline import CoreResults
from inflation_regime.regimes.markov import (
    RegimeFit,
    annualized_inflation_pct,
    fit_markov_switching,
)
from inflation_regime.regimes.moments import ThinRegimeError
from inflation_regime.regimes.thresholds import (
    absolute_regime,
    relative_regime,
    threshold_fit,
    yoy_inflation_pct,
)
from inflation_regime.simulate.historical import hard_labels
from inflation_regime.stress import ENGINES, UNCERTAINTY_FOCUS, ModelHorizon, analyze_regime_model

DEFINITION_KEY_OFFSET = 100
PRIMARY = "ms_full"


@dataclass(frozen=True)
class RobustnessResults:
    regimes: pd.DataFrame
    sensitivity: pd.DataFrame


def _threshold(labels: pd.Series, inflation: pd.Series, prior: float) -> RegimeFit:
    labels = labels.reindex(inflation.index).dropna().astype(int)
    if labels.empty:
        raise ValueError("definition has no labelled months inside the sample")
    return threshold_fit(labels, inflation, prior=prior)


def regime_definitions(
    core: CoreResults, cpi: pd.Series, cfg: Config
) -> dict[str, Callable[[], RegimeFit]]:
    inflation = annualized_inflation_pct(core.panel["inflation"])
    rob, n_starts = cfg.robustness, cfg.regimes.n_starts
    yoy = yoy_inflation_pct(np.log(cpi).diff().dropna())
    definitions: dict[str, Callable[[], RegimeFit]] = {
        "ms_full": lambda: core.variant_fits["full"],
        "ms_mean_only": lambda: core.variant_fits["mean_only"],
        "ms_full_ar1": lambda: fit_markov_switching(
            inflation, n_starts=n_starts, seed=cfg.seed, order=1
        ),
        "ms_three_state": lambda: fit_markov_switching(
            inflation, k_regimes=3, n_starts=n_starts, seed=cfg.seed
        ),
    }
    for threshold in rob.absolute_thresholds:
        definitions[f"absolute_{threshold:g}pct"] = partial(
            _threshold, absolute_regime(yoy, threshold), inflation, rob.transition_prior
        )
    for window in rob.relative_windows_years:
        for margin in rob.relative_margins:
            definitions[f"relative_{window}y_plus_{margin:g}pp"] = partial(
                _threshold, relative_regime(yoy, window, margin), inflation, rob.transition_prior
            )
    return definitions


def _robustness_sim(cfg: Config) -> SimulationConfig:
    return cfg.simulation.model_copy(
        update={"n_paths": cfg.robustness.n_paths, "n_resamples": cfg.robustness.n_resamples}
    )


def _rows(frame: pd.DataFrame | pd.Series) -> dict[str, dict[str, Any]]:
    """Rows of a single-level-indexed frame as plain dicts (typed access for mypy)."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("expected a DataFrame of rows")
    return cast(dict[str, dict[str, Any]], frame.to_dict(orient="index"))


def _weights_and_metrics(
    out: ModelHorizon, name: str, engine: str, assets: Sequence[str]
) -> dict[str, Any]:
    alloc = _rows(out.point_allocations.loc[name])
    by_portfolio = _rows(
        out.stress_metrics.sort_index().xs(
            (name, engine, "model"), level=("model", "engine", "scenario")
        )
    )
    focus = next(p for p in UNCERTAINTY_FOCUS if p in by_portfolio)
    metrics = by_portfolio[focus]
    row: dict[str, Any] = {f"horizon_{a}": float(alloc["horizon"][a]) for a in assets}
    row.update(
        {
            "focus_portfolio": focus,
            "real_return_median": float(metrics["ann_real_return_median"]),
            "sharpe": float(metrics["sharpe"]),
            "cvar95": float(metrics["cvar95_real_horizon_return"]),
            "prob_real_loss": float(metrics["prob_real_loss"]),
        }
    )
    return row


def _regime_row(name: str, fit: RegimeFit, out: ModelHorizon, cfg: Config) -> dict[str, Any]:
    k = len(fit.labels)
    hard = pd.Series(hard_labels(fit.smoothed), index=fit.smoothed.index)
    alloc = _rows(out.point_allocations.loc[name])
    top, low = fit.labels[-1], fit.labels[0]
    row: dict[str, Any] = {
        "status": "ok",
        "n_regimes": k,
        "bic": fit.bic,
        "elevated_share": float((hard == k - 1).mean()),
        "current_top_prob": float(fit.current_probabilities()[-1]),
    }
    for start, end in cfg.robustness.episodes:
        months = pd.DatetimeIndex(hard.index).to_period("M")
        window = hard[(months >= pd.Period(start, "M")) & (months <= pd.Period(end, "M"))]
        row[f"share_top_{start}_{end}"] = float((window == k - 1).mean()) if len(window) else np.nan
    for question, prefix in ((top, "top"), (low, "low")):
        for asset in RISKY_ASSETS:
            row[f"{prefix}_{asset}"] = float(alloc[question][asset])
    diff = out.regime_difference.loc[name]
    dependent = [str(a) for a in diff.index[diff["regime_dependent"].astype(bool)]]
    row["regime_dependent_assets"] = ",".join(dependent) or "none"
    row.update(_weights_and_metrics(out, name, "parametric", RISKY_ASSETS))
    return row


def run_robustness(core: CoreResults, cpi: pd.Series, cfg: Config) -> RobustnessResults:
    sim = _robustness_sim(cfg)
    rows: dict[str, dict[str, Any]] = {}
    keys: dict[str, int] = {}
    for i, (name, build) in enumerate(regime_definitions(core, cpi, cfg).items()):
        keys[name] = DEFINITION_KEY_OFFSET + i
        try:
            fit = build()
            out = analyze_regime_model(core.panel, fit, name, sim, cfg.seed, keys[name])
            rows[name] = _regime_row(name, fit, out, cfg)
        except (ValueError, RuntimeError, ThinRegimeError) as exc:
            rows[name] = {"status": f"failed: {type(exc).__name__}: {exc}"}
    regimes = pd.DataFrame.from_dict(rows, orient="index").rename_axis("definition")

    primary_fit = core.variant_fits["full"]
    no_commodity = tuple(a for a in RISKY_ASSETS if a != "commodity")
    variants: dict[str, tuple[SimulationConfig, tuple[str, ...]]] = {
        "baseline": (sim, RISKY_ASSETS)
    }
    for block in cfg.robustness.block_lengths:
        variants[f"block_{block:g}"] = (
            sim.model_copy(update={"block_length": block}),
            RISKY_ASSETS,
        )
    variants["annual_rebalance"] = (sim.model_copy(update={"rebalance": "annual"}), RISKY_ASSETS)
    variants["no_parameter_uncertainty"] = (
        sim.model_copy(update={"parameter_uncertainty": False}),
        RISKY_ASSETS,
    )
    variants["no_commodities"] = (sim, no_commodity)
    sensitivity_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for variant, (variant_sim, assets) in variants.items():
        out = analyze_regime_model(
            core.panel, primary_fit, PRIMARY, variant_sim, cfg.seed, keys[PRIMARY], assets
        )
        for engine in ENGINES:
            sensitivity_rows[(variant, engine)] = _weights_and_metrics(out, PRIMARY, engine, assets)
    sensitivity = pd.DataFrame.from_dict(sensitivity_rows, orient="index")
    sensitivity.index = pd.MultiIndex.from_tuples(sensitivity.index, names=["variant", "engine"])
    return RobustnessResults(regimes=regimes, sensitivity=sensitivity)


def _label_proxy(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns=lambda c: str(c).replace("commodity", "commodity_spot_proxy"))
    if "regime_dependent_assets" in out.columns:
        out["regime_dependent_assets"] = out["regime_dependent_assets"].str.replace(
            "commodity", "commodity_spot_proxy"
        )
    return out


def write_robustness_outputs(results: RobustnessResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in (
        ("robustness_regimes.csv", results.regimes),
        ("robustness_sensitivity.csv", results.sensitivity),
    ):
        path = out_dir / name
        _label_proxy(table).to_csv(path)
        paths.append(path)
    return paths
