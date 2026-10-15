from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from inflation_regime.config import Config, load_config

BASE = Path("configs/base.yaml")


def _base_dict() -> dict:
    return yaml.safe_load(BASE.read_text())


def test_base_config_loads() -> None:
    cfg = load_config(BASE)
    assert cfg.data.start == "1973-01"
    assert cfg.regimes.k_regimes == 2
    assert cfg.data.cpi.url.endswith("id=CPIAUCSL")
    assert cfg.data.commodity_column == "Total Index"
    assert cfg.data.dgs10.url.endswith("id=DGS10")
    assert cfg.data.gold.url == "https://goldprice.com/gold-price-history.csv"


def test_unknown_key_rejected() -> None:
    raw = _base_dict()
    raw["typo_key"] = 1
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_k_regimes_bounds() -> None:
    raw = _base_dict()
    raw["regimes"] = {"k_regimes": 4}
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_bad_start_format_rejected() -> None:
    raw = _base_dict()
    raw["data"]["start"] = "1973/01"
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_cpi_impute_months_validated() -> None:
    raw = _base_dict()
    assert load_config(BASE).data.cpi_impute_months == ("2025-10",)
    raw["data"]["cpi_impute_months"] = ["2025/10"]
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_simulation_defaults() -> None:
    sim = load_config(BASE).simulation
    assert sim.n_paths == 10_000
    assert sim.horizon_months == 60
    assert sim.regime_models == ("full", "mean_only")
    assert sim.parameter_uncertainty is True


def test_switch_month_must_be_inside_horizon() -> None:
    raw = _base_dict()
    raw["simulation"] = {"horizon_months": 24, "switch_month": 24}
    with pytest.raises(ValidationError, match="switch_month"):
        Config.model_validate(raw)


def test_unknown_regime_model_rejected() -> None:
    raw = _base_dict()
    raw["simulation"] = {"regime_models": ["full", "threshold"]}
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_analysis_defaults() -> None:
    cfg = load_config(BASE)
    assert cfg.forecast.horizons == (1, 12, 60)
    assert cfg.forecast.first_origin == "1990-01"
    assert cfg.backtest.hold_months == 12
    assert cfg.backtest.regime_models == ("full", "mean_only")
    assert cfg.backtest.episodes == (("2021-01", "2023-12"),)
    assert cfg.robustness.relative_windows_years == (5, 10, 20)
    assert cfg.robustness.episodes[0] == ("1973-01", "1982-12")


def test_forecast_horizons_must_be_positive() -> None:
    raw = _base_dict()
    raw["forecast"] = {"horizons": [0, 12]}
    with pytest.raises(ValidationError, match="horizons"):
        Config.model_validate(raw)
