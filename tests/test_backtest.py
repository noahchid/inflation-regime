from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import inflation_regime.backtest as backtest_module
from inflation_regime.backtest import (
    BENCHMARK_STRATEGIES,
    BacktestResults,
    annualized_sharpe,
    decision_positions,
    run_backtest,
    sharpe_difference_test,
    write_backtest_outputs,
)
from inflation_regime.cli import app
from inflation_regime.config import Config
from inflation_regime.rng import make_rng
from tests.builders import make_config, make_raw_sources, make_synthetic_panel, write_raw_snapshot

BT = {"first_decision": "1995-01", "hold_months": 60, "n_starts": 2, "n_bootstrap": 200}


def _cfg(tmp: Path) -> Config:
    cfg = make_config(tmp / "raw", tmp / "out")
    raw = cfg.model_dump(mode="json")
    raw["backtest"] = BT
    return Config.model_validate(raw)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_synthetic_panel(480, seed=7)


@pytest.fixture(scope="module")
def results(panel: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> BacktestResults:
    return run_backtest(panel, _cfg(tmp_path_factory.mktemp("bt")))


def test_decision_positions() -> None:
    idx = pd.date_range("1990-01-31", periods=30, freq="ME")
    assert decision_positions(idx, "1990-06", 12) == [5, 17]  # month 29 is last: no decision
    assert decision_positions(idx, "1992-06", 12) == []


def test_returns_cover_the_out_of_sample_months(results: BacktestResults) -> None:
    r = results.returns
    assert list(r.columns) == ["regime_full", "regime_mean_only", *BENCHMARK_STRATEGIES]
    assert r.index[0] == pd.Timestamp("1995-02-28")
    assert r.index[-1] == pd.Timestamp("2012-12-31")
    assert not r.isna().any().any()


def test_benchmark_returns_are_exact(panel: pd.DataFrame, results: BacktestResults) -> None:
    simple = np.expm1(panel[["equity", "bond"]]).loc[results.returns.index]
    expected = 0.6 * simple["equity"] + 0.4 * simple["bond"]
    np.testing.assert_allclose(results.returns["60_40"], expected)


def test_decision_log(results: BacktestResults) -> None:
    w = results.weights
    assert w.index.names == ["decision", "strategy"]
    assets = ["equity", "bond", "gold", "commodity"]
    np.testing.assert_allclose(w[assets].sum(axis=1), 1.0, atol=1e-8)
    assert set(w["source"]) <= {"horizon", "static", "equal_weight", "fixed"}
    regime = w.xs("regime_full", level="strategy")
    assert regime["p_elevated"].between(0, 1).all()
    assert w.xs("60_40", level="strategy")["p_elevated"].isna().all()
    assert np.isnan(regime["turnover"].iloc[0])
    assert (w.xs("60_40", level="strategy")["turnover"].iloc[1:] == 0).all()
    expected = 0.5 * np.abs(np.diff(regime[assets].to_numpy(), axis=0)).sum(axis=1)
    np.testing.assert_allclose(regime["turnover"].iloc[1:], expected)


def test_period_performance(results: BacktestResults) -> None:
    perf = results.period_performance
    assert perf.index.names == ["period", "strategy"]
    periods = list(dict.fromkeys(perf.index.get_level_values("period")))
    assert periods == ["all", "yoy_above_4pct", "yoy_at_or_below_4pct"]  # 2021-23 is outside
    n_all = perf.loc[("all", "60_40"), "n_months"]
    n_split = (
        perf.loc[("yoy_above_4pct", "60_40"), "n_months"]
        + perf.loc[("yoy_at_or_below_4pct", "60_40"), "n_months"]
    )
    assert n_all == n_split == len(results.returns)
    assert perf.loc[("all", "60_40"), "sharpe"] == pytest.approx(
        results.summary.loc["60_40", "sharpe"]
    )


def test_no_look_ahead(panel: pd.DataFrame, results: BacktestResults, tmp_path: Path) -> None:
    first_decision = results.weights.index.get_level_values("decision")[0]
    corrupted = panel.copy()
    corrupted.loc[corrupted.index > first_decision] += 0.05
    again = run_backtest(corrupted, _cfg(tmp_path))
    pd.testing.assert_frame_equal(
        results.weights.loc[first_decision], again.weights.loc[first_decision]
    )


def test_infeasible_horizon_falls_back(
    panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = backtest_module.point_weights

    def no_horizon(*args: object, **kwargs: object) -> dict[str, np.ndarray]:
        weights = original(*args, **kwargs)
        weights["horizon"] = np.full(4, np.nan)
        return weights

    monkeypatch.setattr(backtest_module, "point_weights", no_horizon)
    out = run_backtest(panel, _cfg(tmp_path))
    sources = out.weights.xs("regime_full", level="strategy")["source"]
    assert set(sources) == {"static"}


def test_sharpe_difference_test() -> None:
    rng = make_rng(1)
    cash = np.full(240, 0.003)
    a = 0.008 + 0.04 * rng.standard_normal(240)
    same = sharpe_difference_test(a, a, cash, 200, 6.0, make_rng(2))
    assert same["sharpe_diff"] == 0.0 and same["p_value"] == 1.0
    better = sharpe_difference_test(a + 0.01, a, cash, 500, 6.0, make_rng(3))
    assert better["sharpe_diff"] > 0 and better["lower"] > 0 and better["p_value"] < 0.05


def test_annualized_sharpe() -> None:
    x = np.array([0.01, 0.03])
    assert annualized_sharpe(x) == pytest.approx(0.02 * 12 / (np.std(x, ddof=1) * np.sqrt(12)))


def test_summary_and_tests(results: BacktestResults) -> None:
    assert list(results.summary.columns) == [
        "ann_return",
        "ann_real_return",
        "ann_volatility",
        "sharpe",
        "max_drawdown",
        "n_months",
        "avg_decision_turnover",
    ]
    assert results.sharpe_tests.index.names == ["strategy", "benchmark"]
    assert len(results.sharpe_tests) == 2 * len(BENCHMARK_STRATEGIES)


def test_write_and_cli(results: BacktestResults, tmp_path: Path) -> None:
    paths = write_backtest_outputs(results, tmp_path / "w")
    assert {p.name for p in paths} == {
        "backtest_returns.csv",
        "backtest_weights.csv",
        "backtest_summary.csv",
        "backtest_sharpe_tests.csv",
        "backtest_period_performance.csv",
    }
    assert "commodity_spot_proxy" in (tmp_path / "w" / "backtest_weights.csv").read_text()
    cfg = _cfg(tmp_path)
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    raw = cfg.model_dump(mode="json")
    raw["backtest"] = {**BT, "first_decision": "1985-01"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(
        app, ["backtest", "--config", str(path), "--report", str(tmp_path / "BACKTEST.md")]
    )
    assert result.exit_code == 0, result.output
    assert "sharpe" in result.output


def test_decision_log_records_inflation_known_at_decision(
    panel: pd.DataFrame, results: BacktestResults
) -> None:
    decision = results.weights.index.get_level_values("decision")[0]
    # Known at the decision: CPI through the previous month (one-month release lag).
    window = panel["inflation"].loc[:decision].iloc[-13:-1]
    expected = 100 * np.expm1(window.sum())
    logged = results.weights.loc[(decision, "regime_full"), "yoy_inflation"]
    assert logged == pytest.approx(expected)


def test_decision_ignores_inflation_published_after_the_decision(
    panel: pd.DataFrame, results: BacktestResults, tmp_path: Path
) -> None:
    # CPI for month t is released in mid t+1: with the default one-month signal lag, changing
    # only the decision month's inflation must not change that decision.
    decision = results.weights.index.get_level_values("decision")[1]
    corrupted = panel.copy()
    corrupted.loc[decision, "inflation"] += 0.02
    again = run_backtest(corrupted, _cfg(tmp_path))
    pd.testing.assert_frame_equal(results.weights.loc[decision], again.weights.loc[decision])


def test_signal_lag_default_is_one_month() -> None:
    from inflation_regime.config import BacktestConfig

    assert BacktestConfig().signal_lag_months == 1


def test_sharpe_interval_level() -> None:
    rng = make_rng(4)
    a = 0.008 + 0.04 * rng.standard_normal(240)
    b = 0.006 + 0.03 * rng.standard_normal(240)
    cash = np.full(240, 0.003)
    wide = sharpe_difference_test(a, b, cash, 400, 6.0, make_rng(5))
    narrow = sharpe_difference_test(a, b, cash, 400, 6.0, make_rng(5), level=0.90)
    assert wide["lower"] < narrow["lower"] and wide["upper"] > narrow["upper"]


def test_sharpe_interval_and_p_value_always_agree() -> None:
    # The interval excludes zero exactly when p < 0.05 (p inverts the same percentile
    # bootstrap), so the write-up can never show a "significant" interval with "p > 0.05".
    # Seed 104 reaches a case (shift 0.00175) where a re-centered p-value disagreed.
    rng = make_rng(104)
    cash = np.full(240, 0.003)
    for shift in np.linspace(0.0005, 0.003, 11)[:6]:
        a = 0.007 + shift + 0.035 * rng.standard_normal(240)
        b = 0.007 + 0.6 * (a - 0.007 - shift) + 0.02 * rng.standard_normal(240)
        out = sharpe_difference_test(a, b, cash, 500, 6.0, make_rng(10))
        excludes_zero = out["lower"] > 0 or out["upper"] < 0
        assert excludes_zero == (out["p_value"] < 0.05), out
