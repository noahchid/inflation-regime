from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import ForecastConfig
from inflation_regime.forecast.walkforward import (
    FORECAST_COLUMNS,
    evaluate_forecasts,
    walk_forward_forecasts,
    write_forecast_outputs,
)
from tests.builders import (
    REGIME_TRANSITION,
    make_config,
    make_raw_sources,
    simulate_markov_chain,
    write_raw_snapshot,
)

CFG = ForecastConfig(
    first_origin="1988-01", horizons=(1, 12), refit_every_months=12, max_arma_order=1, n_starts=2
)


def _inflation(n: int = 240, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(REGIME_TRANSITION, n, rng)
    y = np.where(s == 0, 2.4, 8.4) + np.where(s == 0, 1.2, 3.6) * rng.standard_normal(n)
    return pd.Series(y, index=pd.date_range("1973-01-31", periods=n, freq="ME"))


@pytest.fixture(scope="module")
def forecasts() -> pd.DataFrame:
    return walk_forward_forecasts(_inflation(), CFG, seed=7)


def test_forecast_rows(forecasts: pd.DataFrame) -> None:
    assert list(forecasts.columns) == list(FORECAST_COLUMNS)
    assert set(forecasts["model"]) == {"arima", "ms"}
    assert forecasts["origin"].min() == pd.Timestamp("1988-01-31")
    last = pd.Timestamp("1992-12-31")
    assert (forecasts["target"] <= last).all()
    assert not forecasts[["actual", "mu_0", "sd_0", "w_0"]].isna().any().any()
    np.testing.assert_allclose(forecasts["w_0"] + forecasts["w_1"], 1.0)
    h12 = forecasts[(forecasts["horizon"] == 12) & (forecasts["model"] == "ms")]
    assert h12["origin"].max() == last - pd.offsets.MonthEnd(12)


def test_no_look_ahead(forecasts: pd.DataFrame) -> None:
    y = _inflation()
    cutoff = pd.Timestamp("1989-06-30")
    corrupted = y.copy()
    corrupted[corrupted.index > cutoff] = 50.0
    again = walk_forward_forecasts(corrupted, CFG, seed=7)
    keep = [c for c in FORECAST_COLUMNS if c != "actual"]
    before = forecasts[forecasts["origin"] <= cutoff][keep].reset_index(drop=True)
    after = again[again["origin"] <= cutoff][keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_arima_on_iid_data_is_calibrated() -> None:
    rng = np.random.default_rng(3)
    y = pd.Series(
        5.0 + rng.standard_normal(300), index=pd.date_range("1960-01-31", periods=300, freq="ME")
    )
    cfg = CFG.model_copy(update={"first_origin": "1980-01", "horizons": (1,)})
    out = walk_forward_forecasts(y, cfg, seed=1)
    arima = out[out["model"] == "arima"]
    assert arima["mu_0"].mean() == pytest.approx(5.0, abs=0.2)
    assert arima["sd_0"].mean() == pytest.approx(1.0, abs=0.15)


def test_evaluation_tables(forecasts: pd.DataFrame) -> None:
    ev = evaluate_forecasts(forecasts, (1, 12), 5)
    assert list(ev.accuracy.columns) == ["n", "rmse", "mae", "log_score", "pit_chi2_p"]
    assert set(ev.accuracy.index) == {(1, "arima"), (1, "ms"), (12, "arima"), (12, "ms")}
    assert list(ev.dm.columns) == ["n", "dm_stat", "p_value", "more_accurate"]
    assert set(ev.dm["more_accurate"]) <= {"ms", "arima", "neither"}
    counts = ev.pit["count"].groupby(level=["horizon", "model"]).sum()
    assert (counts == ev.accuracy["n"].reindex(counts.index)).all()


def test_missing_horizon_reports_empty_row(forecasts: pd.DataFrame) -> None:
    ev = evaluate_forecasts(forecasts, (1, 600), 5)
    assert ev.accuracy.loc[(600, "ms"), "n"] == 0
    assert np.isnan(ev.dm.loc[600, "dm_stat"])


def test_write_outputs(forecasts: pd.DataFrame, tmp_path: Path) -> None:
    paths = write_forecast_outputs(forecasts, evaluate_forecasts(forecasts, (1, 12), 5), tmp_path)
    assert {p.name for p in paths} == {
        "forecasts.csv",
        "forecast_accuracy.csv",
        "forecast_dm.csv",
        "forecast_pit.csv",
    }


def test_cli_forecast(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    raw = cfg.model_dump(mode="json")
    raw["forecast"] = {
        "first_origin": "1988-01",
        "horizons": [1, 12],
        "max_arma_order": 1,
        "n_starts": 2,
    }
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["forecast", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "forecast_dm.csv").exists()
    assert "more_accurate" in result.output
