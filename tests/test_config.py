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
