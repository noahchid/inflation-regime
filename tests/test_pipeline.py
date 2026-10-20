import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.pipeline import CoreResults, run_core, write_core_outputs
from tests.builders import (
    ELEVATED_MEANS,
    make_config,
    make_raw_sources,
    make_synthetic_panel,
    write_config_yaml,
    write_raw_snapshot,
)

GOLDEN = Path("tests/golden/core_allocations.csv")


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> CoreResults:
    tmp = tmp_path_factory.mktemp("core")
    cfg = make_config(tmp / "raw", tmp / "out")
    return run_core(make_synthetic_panel(480, seed=7), cfg)


def test_allocation_shape_and_validity(results: CoreResults) -> None:
    alloc = results.allocations
    assert list(alloc.index) == ["low", "elevated", "static"]
    assert list(alloc.columns) == [*RISKY_ASSETS, "status"]
    weights = alloc[list(RISKY_ASSETS)].to_numpy(dtype=float)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
    assert np.all(weights >= -1e-8)
    assert (alloc["status"] == "optimal").all()


def test_regimes_shift_allocation_in_expected_direction(results: CoreResults) -> None:
    alloc = results.allocations
    assert alloc.loc["elevated", "gold"] > alloc.loc["low", "gold"]
    assert alloc.loc["low", "equity"] > alloc.loc["elevated", "equity"]


def test_regime_summary(results: CoreResults) -> None:
    summary = results.regime_summary
    assert list(summary.index) == ["low", "elevated"]
    assert summary.loc["low", "mean_inflation_pct"] < summary.loc["elevated", "mean_inflation_pct"]
    assert summary["current_probability"].sum() == pytest.approx(1.0)


def test_infeasible_regime_reported_not_raised(tmp_path: Path) -> None:
    losing = {
        **ELEVATED_MEANS,
        "cash": 0.02,
        "equity": -0.01,
        "bond": -0.01,
        "gold": -0.005,
        "commodity": -0.005,
    }
    panel = make_synthetic_panel(480, seed=7, elevated_means=losing)
    out = run_core(panel, make_config(tmp_path / "raw", tmp_path / "out"))
    row = out.allocations.loc["elevated"]
    assert row["status"].startswith("infeasible")
    assert row[list(RISKY_ASSETS)].isna().all()
    assert out.allocations.loc["low", "status"] == "optimal"


def test_write_core_outputs(results: CoreResults, tmp_path: Path) -> None:
    paths = write_core_outputs(results, tmp_path)
    assert {p.name for p in paths} == {
        "allocations.csv",
        "regime_summary.csv",
        "regime_probabilities.csv",
        "panel.csv",
        "regime_variants.csv",
        "vol_driven_months.csv",
        "allocations_mean_only.csv",
        "regime_probabilities_variants.csv",
    }
    assert all(p.exists() for p in paths)


def test_golden_allocations(results: CoreResults) -> None:
    current = results.allocations[list(RISKY_ASSETS)].astype(float)
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        current.to_csv(GOLDEN, float_format="%.8f")
    assert GOLDEN.exists(), "golden file missing; run with UPDATE_GOLDEN=1 and review it"
    expected = pd.read_csv(GOLDEN, index_col=0)
    pd.testing.assert_frame_equal(current, expected, atol=1e-4, check_names=False)


def test_cli_run(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = CliRunner().invoke(app, ["run", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "allocations.csv").exists()
    assert "elevated" in result.output


def test_written_tables_label_commodity_as_spot_proxy(results: CoreResults, tmp_path: Path) -> None:
    write_core_outputs(results, tmp_path)
    for name in ("allocations.csv", "allocations_mean_only.csv", "panel.csv"):
        columns = pd.read_csv(tmp_path / name, index_col=0).columns
        assert "commodity_spot_proxy" in columns
        assert "commodity" not in columns
    assert "commodity" in results.allocations.columns  # in-memory schema unchanged


def test_regime_variant_outputs(results: CoreResults) -> None:
    assert list(results.regime_variants.index) == ["full", "mean_only", "variance_only"]
    assert results.regime_variants.loc["full", "llf"] == pytest.approx(results.regime_fit.llf)
    alloc = results.allocations_mean_only
    assert list(alloc.index) == ["low", "elevated"]
    assert list(alloc.columns) == [*RISKY_ASSETS, "status"]
    assert list(results.vol_driven.columns) == ["full_p_elevated", "mean_only_p_elevated"]
    assert (results.vol_driven["full_p_elevated"] > 0.5).all()


def test_core_results_expose_variant_fits(results: CoreResults) -> None:
    assert set(results.variant_fits) == {"full", "mean_only", "variance_only"}
    assert results.variant_fits["full"] is results.regime_fit


def test_variant_probabilities_written(results: CoreResults, tmp_path: Path) -> None:
    write_core_outputs(results, tmp_path)
    frame = pd.read_csv(tmp_path / "regime_probabilities_variants.csv", index_col=0)
    assert list(frame.columns) == ["full", "mean_only", "variance_only"]
    assert frame["full"].between(-1e-9, 1 + 1e-9).all()  # statsmodels round-off
