from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import load_config
from inflation_regime.data.panel import COLUMNS, build_panel, load_raw_sources
from tests.builders import make_config, make_raw_sources, write_config_yaml, write_raw_snapshot

runner = CliRunner()


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    return write_config_yaml(cfg, tmp_path / "config.yaml")


def test_build_writes_panel_and_reports_range(config_path: Path) -> None:
    result = runner.invoke(app, ["build", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "1973-01 to 1990-12" in result.output
    panel = pd.read_csv(config_path.parent / "out" / "panel.csv", index_col=0)
    assert tuple(panel.columns) == COLUMNS


def test_build_fails_cleanly_without_snapshot(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "empty_raw", tmp_path / "out")
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = runner.invoke(app, ["build", "--config", str(path)])
    assert result.exit_code != 0
    assert "inflation-regime fetch" in str(result.exception)


@pytest.mark.network
def test_live_fetch_and_build(tmp_path: Path) -> None:
    base = load_config(Path("configs/base.yaml"))
    cfg = base.model_copy(
        update={"data": base.data.model_copy(update={"raw_dir": tmp_path / "raw"})}
    )
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = runner.invoke(app, ["fetch", "--config", str(path)])
    assert result.exit_code == 0, result.output
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    assert panel.index[0] == pd.Timestamp("1973-01-31")
    assert len(panel) > 600
