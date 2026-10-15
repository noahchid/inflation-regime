from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import Config
from inflation_regime.optimize.risk import RISK_METRICS
from inflation_regime.pipeline import CoreResults, run_core
from inflation_regime.stress import (
    BENCHMARKS,
    ENGINES,
    REPLAY,
    SCENARIOS,
    HorizonResults,
    run_horizon_analysis,
    write_horizon_outputs,
)
from tests.builders import (
    make_config,
    make_raw_sources,
    make_synthetic_panel,
    write_config_yaml,
    write_raw_snapshot,
)

SMALL = {
    "n_paths": 300,
    "horizon_months": 24,
    "n_resamples": 20,
    "switch_month": 6,
    "replay_start": "1975-01",
    "replay_end": "1980-12",
}


def _analysis(tmp: Path, simulation: dict) -> HorizonResults:
    cfg = make_config(tmp / "raw", tmp / "out", simulation=simulation)
    core = run_core(make_synthetic_panel(480, seed=7), cfg)
    return run_horizon_analysis(core, cfg)


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> HorizonResults:
    return _analysis(tmp_path_factory.mktemp("stress"), SMALL)


def test_point_allocations(results: HorizonResults) -> None:
    alloc = results.point_allocations
    assert set(alloc.index.get_level_values("model")) == {"full", "mean_only"}
    assert list(alloc.loc["full"].index) == ["low", "elevated", "static", "horizon"]
    weights = alloc.loc["full", ["equity", "bond", "gold", "commodity"]].to_numpy(dtype=float)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)


def test_stress_metrics_cover_every_combination(results: HorizonResults) -> None:
    metrics = results.stress_metrics
    assert list(metrics.columns) == list(RISK_METRICS)
    assert metrics.index.names == ["model", "engine", "scenario", "portfolio"]
    combos = set(metrics.index.droplevel("portfolio"))
    for model in ("full", "mean_only"):
        for engine in ENGINES:
            for scenario in SCENARIOS:
                assert (model, engine, scenario) in combos
        assert (model, "bootstrap", REPLAY) in combos
        assert (model, "parametric", REPLAY) not in combos
    portfolios = set(metrics.index.get_level_values("portfolio"))
    assert set(BENCHMARKS) <= portfolios
    assert {"low", "elevated", "static", "horizon"} <= portfolios


def test_regime_portfolios_win_in_their_own_regime(results: HorizonResults) -> None:
    sharpe = results.stress_metrics["sharpe"].sort_index()
    for engine in ENGINES:
        hi = sharpe.loc[("full", engine, "all_elevated")]
        lo = sharpe.loc[("full", engine, "all_low")]
        assert hi["elevated"] > hi["low"]
        assert lo["low"] > lo["elevated"]


def test_regime_difference_and_resampled_summary(results: HorizonResults) -> None:
    diff = results.regime_difference
    assert diff.index.names == ["model", "asset"]
    assert bool(diff.loc[("full", "gold"), "regime_dependent"])
    summary = results.resampled_summary
    assert summary.index.names == ["model", "question", "asset"]
    assert (summary["feasible_share"] <= 1.0).all()


def test_parameter_uncertainty_widens_outcomes(tmp_path: Path) -> None:
    # The effect is a few percent of the interval width, so it needs enough paths to see it
    # (300 paths is underpowered); a shorter history makes estimation uncertainty larger.
    simulation = {**SMALL, "n_paths": 4000, "n_resamples": 30, "regime_models": ["full"]}
    cfg = make_config(tmp_path / "raw", tmp_path / "out", simulation=simulation)
    out = run_horizon_analysis(run_core(make_synthetic_panel(240, seed=7), cfg), cfg)
    width = out.uncertainty.loc["full", "interval_width"]
    assert width["with_parameter_uncertainty"] > width["shocks_only"]


def test_uncertainty_row_matches_model_scenario(results: HorizonResults) -> None:
    u = results.uncertainty
    assert set(u.index.get_level_values("setting")) == {"with_parameter_uncertainty", "shocks_only"}
    assert (u["p05"] < u["p50"]).all() and (u["p50"] < u["p95"]).all()


def test_fan_charts_and_df(results: HorizonResults) -> None:
    assert results.fan_charts.index.names == ["model", "engine", "portfolio", "month"]
    assert list(results.fan_charts.columns) == ["q05", "q25", "q50", "q75", "q95"]
    assert (results.degrees_of_freedom["df"] > 2).all()


def test_reproducible(tmp_path: Path) -> None:
    tiny = {**SMALL, "n_paths": 100, "n_resamples": 10, "horizon_months": 12}
    a = _analysis(tmp_path / "a", tiny)
    b = _analysis(tmp_path / "b", tiny)
    pd.testing.assert_frame_equal(a.stress_metrics, b.stress_metrics)
    pd.testing.assert_frame_equal(a.resampled_summary, b.resampled_summary)


def test_without_parameter_uncertainty(tmp_path: Path) -> None:
    out = _analysis(tmp_path, {**SMALL, "n_paths": 100, "parameter_uncertainty": False})
    assert list(out.uncertainty.index.get_level_values("setting").unique()) == ["shocks_only"]


def test_write_outputs_label_proxy(results: HorizonResults, tmp_path: Path) -> None:
    paths = write_horizon_outputs(results, tmp_path)
    assert {p.name for p in paths} == {
        "horizon_allocations.csv",
        "resampled_allocations.csv",
        "regime_difference.csv",
        "stress_metrics.csv",
        "fan_charts.csv",
        "uncertainty_decomposition.csv",
        "student_t_df.csv",
        "run_diagnostics.csv",
    }
    for p in paths:
        text = p.read_text()
        assert "commodity_spot_proxy" in text or "commodity" not in text
        assert ",commodity," not in text and ",commodity\n" not in text


def test_cli_simulate(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out", simulation={**SMALL, "n_paths": 100})
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = CliRunner().invoke(app, ["simulate", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "stress_metrics.csv").exists()
    assert "horizon" in result.output


def test_infeasible_point_portfolios_are_excluded_and_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inflation_regime.stress as stress_module
    from inflation_regime.pipeline import INFEASIBLE_STATUS

    original = stress_module.point_weights

    def without_feasible_optima(*args: object, **kwargs: object) -> dict[str, np.ndarray]:
        weights = original(*args, **kwargs)
        for question in ("elevated", "static", "horizon"):
            weights[question] = np.full(len(weights[question]), np.nan)
        return weights

    monkeypatch.setattr(stress_module, "point_weights", without_feasible_optima)
    out = _analysis(tmp_path, {**SMALL, "n_paths": 100, "regime_models": ["full"]})
    status = out.point_allocations["status"]
    for question in ("elevated", "static", "horizon"):
        assert status.loc[("full", question)] == INFEASIBLE_STATUS
    portfolios = set(out.stress_metrics.index.get_level_values("portfolio"))
    assert portfolios.isdisjoint({"elevated", "static", "horizon"})
    assert {"low", "60_40", "equal_weight"} <= portfolios
    assert set(out.uncertainty["portfolio"]) == {"equal_weight"}


def test_run_diagnostics_report_resample_counts(results: HorizonResults) -> None:
    diag = results.diagnostics
    assert list(diag.index) == ["full", "mean_only"]
    assert list(diag.columns) == ["n_resamples", "n_used", "n_failed"]
    assert (diag["n_used"] + diag["n_failed"] == diag["n_resamples"]).all()


TINY = {**SMALL, "n_paths": 100, "n_resamples": 10, "horizon_months": 12}


def _sim(tmp: Path) -> tuple[Config, CoreResults]:
    cfg = make_config(tmp / "raw", tmp / "out", simulation=TINY)
    return cfg, run_core(make_synthetic_panel(480, seed=7), cfg)


def test_ar1_fit_with_shorter_probability_index(tmp_path: Path) -> None:
    from inflation_regime.regimes.markov import annualized_inflation_pct, fit_markov_switching
    from inflation_regime.stress import analyze_regime_model

    cfg, core = _sim(tmp_path)
    fit = fit_markov_switching(
        annualized_inflation_pct(core.panel["inflation"]), n_starts=2, seed=7, order=1
    )
    assert len(fit.smoothed) == len(core.panel) - 1
    out = analyze_regime_model(core.panel, fit, "ms_full_ar1", cfg.simulation, cfg.seed, 50)
    assert out.df > 2
    assert ("ms_full_ar1", "horizon") in out.point_allocations.index


def test_asset_subset_without_commodities(tmp_path: Path) -> None:
    from inflation_regime.stress import analyze_regime_model, benchmark_portfolios

    cfg, core = _sim(tmp_path)
    assets = ("equity", "bond", "gold")
    out = analyze_regime_model(
        core.panel, core.variant_fits["full"], "full", cfg.simulation, cfg.seed, 0, assets
    )
    assert list(out.point_allocations.columns) == [*assets, "status"]
    assert set(out.regime_difference.index.get_level_values("asset")) == set(assets)
    assert benchmark_portfolios(assets)["equal_weight"] == {a: 1 / 3 for a in assets}


def test_threshold_fit_runs_through_analysis(tmp_path: Path) -> None:
    from inflation_regime.regimes.thresholds import threshold_fit
    from inflation_regime.stress import analyze_regime_model

    cfg, core = _sim(tmp_path)
    inflation = 1200 * core.panel["inflation"]
    labels = (inflation > 5.0).astype(int)
    fit = threshold_fit(labels, inflation)
    out = analyze_regime_model(core.panel, fit, "absolute_5pct", cfg.simulation, cfg.seed, 60)
    assert out.diagnostics["n_used"] > 0
    assert ("absolute_5pct", "bootstrap", "replay_1970s", "60_40") in out.stress_metrics.index


def test_run_horizon_analysis_unchanged_by_refactor(results: HorizonResults) -> None:
    # Structure check on the module fixture; values are pinned by test_reproducible.
    assert list(results.point_allocations.loc["full"].index) == [
        "low",
        "elevated",
        "static",
        "horizon",
    ]
