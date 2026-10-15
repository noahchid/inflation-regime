import re
from pathlib import Path

import pytest

from inflation_regime.backtest import BENCHMARK_STRATEGIES, BacktestResults, run_backtest
from inflation_regime.backtest_report import (
    markdown_table,
    regime_switches,
    render_backtest_report,
)
from inflation_regime.config import Config
from tests.builders import make_config, make_synthetic_panel

SECTIONS = [
    "# Walk-forward backtest",
    "## Summary",
    "## Question",
    "## Protocol",
    "## Look-ahead safeguards",
    "## Strategies",
    "## Statistics",
    "## Results",
    "### Performance",
    "### Sharpe-ratio differences",
    "### Performance by inflation environment",
    "### Decision log",
    "## Findings",
    "## Limitations",
    "## Reproduce",
]


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[BacktestResults, Config]:
    tmp = tmp_path_factory.mktemp("btr")
    raw = make_config(tmp / "raw", tmp / "out").model_dump(mode="json")
    raw["backtest"] = {
        "first_decision": "1995-01",
        "hold_months": 60,
        "n_starts": 2,
        "n_bootstrap": 200,
        "episodes": [["2000-01", "2002-12"]],
    }
    cfg = Config.model_validate(raw)
    return run_backtest(make_synthetic_panel(480, seed=7), cfg), cfg


@pytest.fixture(scope="module")
def report(setup: tuple[BacktestResults, Config]) -> str:
    return render_backtest_report(*setup)


def test_sections_in_order(report: str) -> None:
    positions = [
        report.index(f"\n{h}\n") if not h.startswith("# ") else report.index(h) for h in SECTIONS
    ]
    assert positions == sorted(positions)


def test_markdown_table() -> None:
    import pandas as pd

    frame = pd.DataFrame({"a": [1.23456, float("nan")], "b": ["x", "y"]}, index=["r1", "r2"])
    frame.index.name = "row"
    assert markdown_table(frame).splitlines() == [
        "| row | a | b |",
        "|---|---:|---|",
        "| r1 | 1.235 | x |",
        "| r2 | – | y |",
    ]


def test_numbers_match_results(setup: tuple[BacktestResults, Config], report: str) -> None:
    results, _ = setup
    for strategy in results.summary.index:
        assert f"| {strategy} |" in report
        assert f"{results.summary.loc[strategy, 'sharpe']:.3f}" in report
    first, last = results.returns.index[0], results.returns.index[-1]
    assert f"{first:%Y-%m} to {last:%Y-%m}" in report


def test_findings_state_every_comparison_with_correct_verdict(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    findings = report.split("## Findings")[1].split("## Limitations")[0]
    for (strategy, benchmark), row in results.sharpe_tests.iterrows():
        line = next(
            text for text in findings.splitlines() if f"`{strategy}` vs `{benchmark}`" in text
        )
        assert f"{row['sharpe_diff']:+.2f}" in line
        verdict = "significant at 5%" if row["p_value"] < 0.05 else "not significant at 5%"
        assert verdict in line
    assert len(results.sharpe_tests) == 2 * len(BENCHMARK_STRATEGIES)


def test_decision_log_has_one_row_per_decision(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    log = report.split("### Decision log")[1].split("## Findings")[0]
    rows = [text for text in log.splitlines() if re.match(r"\| \d{4}-\d{2} \|", text)]
    decisions = results.weights.index.get_level_values("decision").unique()
    assert len(rows) == len(decisions)
    assert "commodity (spot proxy)" in log


def test_limitations_quantify_power(setup: tuple[BacktestResults, Config], report: str) -> None:
    results, _ = setup
    limitations = report.split("## Limitations")[1].split("## Reproduce")[0]
    n_decisions = results.weights.index.get_level_values("decision").nunique()
    assert f"{n_decisions} decisions" in limitations
    assert f"{regime_switches(results, 'regime_full')} regime switch" in limitations
    assert "transaction costs" in limitations


def test_cli_writes_report(tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from inflation_regime.cli import app
    from tests.builders import make_raw_sources, write_raw_snapshot

    raw = make_config(tmp_path / "raw", tmp_path / "out").model_dump(mode="json")
    raw["backtest"] = {
        "first_decision": "1985-01",
        "hold_months": 60,
        "n_starts": 2,
        "n_bootstrap": 200,
    }
    write_raw_snapshot(tmp_path / "raw", make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    target = tmp_path / "BACKTEST.md"
    result = CliRunner().invoke(app, ["backtest", "--config", str(path), "--report", str(target)])
    assert result.exit_code == 0, result.output
    assert target.read_text().startswith("# Walk-forward backtest")


def test_integer_columns_render_without_decimals() -> None:
    import pandas as pd

    frame = pd.DataFrame({"n": [439], "x": [0.5]}, index=["r"])
    assert markdown_table(frame).splitlines()[-1] == "| r | 439 | 0.500 |"


def test_summary_reports_drawdown_comparison(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    summary = report.split("## Summary")[1].split("## Question")[0]
    assert f"{100 * results.summary.loc['regime_full', 'max_drawdown']:.1f}%" in summary
    assert f"{100 * results.summary.loc['60_40', 'max_drawdown']:.1f}%" in summary


def test_period_table_keeps_logical_order(report: str) -> None:
    section = report.split("### Performance by inflation environment")[1].split("Annualized")[0]
    labels = [line.split("|")[1].strip() for line in section.splitlines() if line.startswith("| ")]
    assert labels[1:5] == [
        "all",
        "yoy_above_4pct",
        "yoy_at_or_below_4pct",
        "episode_2000-01_2002-12",
    ]


def test_findings_list_elevated_calls_with_inflation_at_decision(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    findings = report.split("## Findings")[1].split("## Limitations")[0]
    log = results.weights.xs("regime_full", level="strategy")
    calls = log[log["p_elevated"] > 0.5]
    line = next(text for text in findings.splitlines() if "elevated regime" in text)
    for decision, row in calls.iterrows():
        assert f"{decision:%Y-%m} (YoY CPI {row['yoy_inflation']:.1f}%)" in line
