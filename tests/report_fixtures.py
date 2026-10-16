"""Build a complete outputs/ directory from synthetic data for report tests."""

from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.backtest import run_backtest, write_backtest_outputs
from inflation_regime.config import Config
from inflation_regime.forecast.walkforward import (
    evaluate_forecasts,
    walk_forward_forecasts,
    write_forecast_outputs,
)
from inflation_regime.pipeline import run_core, write_core_outputs
from inflation_regime.regimes.markov import annualized_inflation_pct
from inflation_regime.robustness import run_robustness, write_robustness_outputs
from inflation_regime.stress import run_horizon_analysis, write_horizon_outputs
from tests.builders import make_config, make_synthetic_panel


def tiny_config(tmp: Path) -> Config:
    raw = make_config(
        tmp / "raw",
        tmp,
        simulation={
            "n_paths": 100,
            "horizon_months": 12,
            "n_resamples": 10,
            "switch_month": 6,
            "replay_start": "1975-01",
            "replay_end": "1980-12",
        },
    ).model_dump(mode="json")
    raw["forecast"] = {
        "first_origin": "2005-01",
        "horizons": [1, 12],
        "max_arma_order": 1,
        "n_starts": 2,
    }
    raw["backtest"] = {
        "first_decision": "2000-01",
        "hold_months": 36,
        "n_starts": 2,
        "n_bootstrap": 200,
    }
    raw["robustness"] = {
        "n_paths": 100,
        "n_resamples": 10,
        "absolute_thresholds": [5.0],
        "relative_windows_years": [2],
        "relative_margins": [0.0],
        "block_lengths": [3.0],
        "episodes": [["1975-01", "1980-12"]],
    }
    return Config.model_validate(raw)


def build_outputs(out_dir: Path) -> Path:
    cfg = tiny_config(out_dir)
    panel = make_synthetic_panel(480, seed=7)
    core = run_core(panel, cfg)
    write_core_outputs(core, out_dir)
    write_horizon_outputs(run_horizon_analysis(core, cfg), out_dir)
    y = annualized_inflation_pct(panel["inflation"])
    forecasts = walk_forward_forecasts(y, cfg.forecast, cfg.seed)
    write_forecast_outputs(
        forecasts, evaluate_forecasts(forecasts, cfg.forecast.horizons, 5), out_dir
    )
    write_backtest_outputs(run_backtest(panel, cfg), out_dir)
    cpi = pd.Series(100.0 * np.exp(panel["inflation"].cumsum()), index=panel.index)
    write_robustness_outputs(run_robustness(core, cpi, cfg), out_dir)
    return out_dir
