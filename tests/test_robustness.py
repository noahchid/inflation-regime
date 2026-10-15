import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import Config
from inflation_regime.pipeline import CoreResults, run_core
from inflation_regime.robustness import (
    RobustnessResults,
    regime_definitions,
    run_robustness,
    write_robustness_outputs,
)
from tests.builders import make_config, make_raw_sources, make_synthetic_panel, write_raw_snapshot

SIM = {
    "n_paths": 100,
    "horizon_months": 12,
    "n_resamples": 10,
    "switch_month": 6,
    "replay_start": "1975-01",
    "replay_end": "1980-12",
}
ROB = {
    "n_paths": 100,
    "n_resamples": 10,
    "absolute_thresholds": [5.0],
    "relative_windows_years": [2, 60],
    "relative_margins": [0.0],
    "block_lengths": [3.0],
    "episodes": [["1975-01", "1980-12"]],
}


def _cfg(tmp: Path) -> Config:
    raw = make_config(tmp / "raw", tmp / "out", simulation=SIM).model_dump(mode="json")
    raw["robustness"] = ROB
    return Config.model_validate(raw)


def _cpi(panel: pd.DataFrame) -> pd.Series:
    return pd.Series(100.0 * np.exp(panel["inflation"].cumsum()), index=panel.index)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, CoreResults, pd.Series]:
    cfg = _cfg(tmp_path_factory.mktemp("rob"))
    core = run_core(make_synthetic_panel(480, seed=7), cfg)
    return cfg, core, _cpi(core.panel)


@pytest.fixture(scope="module")
def results(setup: tuple[Config, CoreResults, pd.Series]) -> RobustnessResults:
    cfg, core, cpi = setup
    return run_robustness(core, cpi, cfg)


def test_definition_names(setup: tuple[Config, CoreResults, pd.Series]) -> None:
    cfg, core, cpi = setup
    assert list(regime_definitions(core, cpi, cfg)) == [
        "ms_full",
        "ms_mean_only",
        "ms_full_ar1",
        "ms_three_state",
        "absolute_5pct",
        "relative_2y_plus_0pp",
        "relative_60y_plus_0pp",
    ]


def test_failed_definition_is_recorded(results: RobustnessResults) -> None:
    status = results.regimes["status"]
    assert status["relative_60y_plus_0pp"].startswith("failed: ValueError")
    assert status["ms_full"] == "ok"
    assert (status.str.startswith("failed") | (status == "ok")).all()


def test_threshold_agrees_with_ms_on_clean_synthetic_regimes(results: RobustnessResults) -> None:
    regimes = results.regimes
    assert regimes.loc["absolute_5pct", "status"] == "ok"
    gap = abs(
        regimes.loc["absolute_5pct", "elevated_share"] - regimes.loc["ms_full", "elevated_share"]
    )
    assert gap < 0.1
    assert 0 <= regimes.loc["ms_full", "share_top_1975-01_1980-12"] <= 1


def test_regime_row_columns(results: RobustnessResults) -> None:
    row = results.regimes.loc["ms_full"]
    for col in (
        "horizon_equity",
        "top_gold",
        "low_bond",
        "regime_dependent_assets",
        "sharpe",
        "bic",
    ):
        assert col in row.index
    np.testing.assert_allclose(
        row[["horizon_equity", "horizon_bond", "horizon_gold", "horizon_commodity"]].sum(), 1.0
    )


def test_sensitivity_variants(results: RobustnessResults) -> None:
    s = results.sensitivity
    variants = list(dict.fromkeys(s.index.get_level_values("variant")))
    assert variants == [
        "baseline",
        "block_3",
        "annual_rebalance",
        "no_parameter_uncertainty",
        "no_commodities",
    ]
    assert np.isnan(s.loc[("no_commodities", "parametric"), "horizon_commodity"])
    # Common random numbers: baseline reproduces the ms_full definition row exactly.
    assert s.loc[("baseline", "parametric"), "sharpe"] == pytest.approx(
        results.regimes.loc["ms_full", "sharpe"]
    )
    # Block length changes resampling and the bootstrap engine, never the point estimates.
    assert s.loc[("block_3", "parametric"), "horizon_equity"] == pytest.approx(
        s.loc[("baseline", "parametric"), "horizon_equity"]
    )


def test_outputs_label_proxy(results: RobustnessResults, tmp_path: Path) -> None:
    paths = write_robustness_outputs(results, tmp_path)
    assert {p.name for p in paths} == {"robustness_regimes.csv", "robustness_sensitivity.csv"}
    for p in paths:
        assert not re.search(r"commodity(?!_spot_proxy)", p.read_text())


def test_cli_robustness(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    result = CliRunner().invoke(app, ["robustness", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "robustness_regimes.csv").exists()
