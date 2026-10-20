import re
from pathlib import Path

import pytest

from inflation_regime.report.build import (
    FIGURES,
    README_END,
    README_START,
    build_report,
    update_readme_block,
)
from tests.report_fixtures import build_outputs, tiny_config

SECTIONS = [
    "## Summary",
    "## Question and data",
    "## Inflation regimes",
    "## Forecasting inflation",
    "## Simulation design",
    "## Allocations and their uncertainty",
    "## Stress tests",
    "## Walk-forward backtest",
    "## Robustness",
    "## Limitations",
    "## Reproduce",
]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[Path]]:
    tmp = tmp_path_factory.mktemp("report")
    out_dir = build_outputs(tmp / "outputs")
    readme = tmp / "README.md"
    readme.write_text("# Project\n\nIntro paragraph.\n\n## Quickstart\n\nsteps\n")
    paths = build_report(out_dir, tmp / "docs", readme, tiny_config(tmp / "outputs"))
    return tmp, readme, paths


def test_report_sections_and_no_missing_values(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, _, _ = built
    text = (tmp / "docs" / "REPORT.md").read_text()
    positions = [text.index(h) for h in SECTIONS]
    assert positions == sorted(positions)
    assert not re.search(r"\bnan\b|\bNone\b|\{\{|\}\}", text)
    assert "BACKTEST.md" in text


def test_every_figure_in_both_themes_and_embedded(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, _, _ = built
    text = (tmp / "docs" / "REPORT.md").read_text()
    for name in FIGURES:
        assert (tmp / "docs" / "figures" / f"{name}.png").exists()
        assert (tmp / "docs" / "figures" / f"{name}-dark.png").exists()
        assert f'srcset="figures/{name}-dark.png"' in text
        assert f'src="figures/{name}.png"' in text


def test_readme_block_inserted_once_and_idempotent(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, readme, _ = built
    first = readme.read_text()
    assert first.count(README_START) == 1 and first.count(README_END) == 1
    assert first.index(README_START) < first.index("## Quickstart")
    build_report(tmp / "outputs", tmp / "docs", readme, tiny_config(tmp / "outputs"))
    assert readme.read_text() == first


def test_update_readme_block_rejects_duplicated_markers() -> None:
    text = f"# T\n\n{README_START}\na\n{README_END}\n{README_START}\nb\n{README_END}\n"
    with pytest.raises(ValueError, match="markers"):
        update_readme_block(text, "x")


def test_cli_report_and_missing_outputs(tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from inflation_regime.cli import app

    out_dir = build_outputs(tmp_path / "outputs")
    cfg = tiny_config(out_dir)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    readme = tmp_path / "README.md"
    readme.write_text("# P\n\nIntro.\n")
    args = [
        "report",
        "--config",
        str(path),
        "--docs",
        str(tmp_path / "docs"),
        "--readme",
        str(readme),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "docs" / "REPORT.md").exists()
    (out_dir / "forecast_dm.csv").unlink()
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "inflation-regime forecast" in str(result.exception)


def _copy_outputs(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(src, dst)
    return dst


def test_report_survives_all_failed_robustness(
    built: tuple[Path, Path, list[Path]], tmp_path: Path
) -> None:
    import pandas as pd

    tmp, _, _ = built
    out_dir = _copy_outputs(tmp / "outputs", tmp_path / "outputs")
    regimes = pd.read_csv(out_dir / "robustness_regimes.csv", index_col=0)
    pd.DataFrame({"status": "failed: ValueError: x"}, index=regimes.index).to_csv(
        out_dir / "robustness_regimes.csv"
    )
    readme = tmp_path / "README.md"
    readme.write_text("# P\n\nIntro.\n")
    build_report(out_dir, tmp_path / "docs", readme, tiny_config(tmp / "outputs"))
    text = (tmp_path / "docs" / "REPORT.md").read_text()
    assert "No regime definition could be estimated" in text


def test_config_mismatch_is_rejected(built: tuple[Path, Path, list[Path]], tmp_path: Path) -> None:
    from inflation_regime.report.context import ReportInputError

    tmp, _, _ = built
    cfg = tiny_config(tmp / "outputs")
    other = cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"n_resamples": 999})}
    )
    readme = tmp_path / "README.md"
    readme.write_text("# P\n\nIntro.\n")
    with pytest.raises(ReportInputError, match="different settings"):
        build_report(tmp / "outputs", tmp_path / "docs", readme, other)


def test_limitations_and_robustness_disclosures(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, _, _ = built
    text = (tmp / "docs" / "REPORT.md").read_text()
    limitations = text.split("## Limitations")[1].split("## Reproduce")[0]
    for phrase in (
        "Multiple comparisons",
        "transaction costs",
        "drift",
        "US",
        "sample period",
        "Bartlett",
        "statistical power",
    ):
        assert phrase in limitations, phrase
    robustness = text.split("## Robustness")[1].split("## Limitations")[0]
    assert "| bic |" in robustness or " bic |" in robustness
    assert "today" in robustness.lower()
    assert "log" in text.split("## Inflation regimes")[1].split("## Forecasting")[0].lower()
