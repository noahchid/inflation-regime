"""Typed run configuration loaded from YAML."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    url: str
    filename: str


class DataConfig(_Strict):
    raw_dir: Path = Path("data/raw")
    start: str = Field(default="1973-01", pattern=r"^\d{4}-\d{2}$")
    cpi: SourceConfig
    gs10: SourceConfig
    french: SourceConfig
    pink_sheet: SourceConfig
    gold_column: str = "Gold"
    commodity_column: str = "Total Index"


class RegimeConfig(_Strict):
    k_regimes: int = Field(default=2, ge=2, le=3)
    n_starts: int = Field(default=20, ge=1)


class Config(_Strict):
    seed: int = 20260930
    output_dir: Path = Path("outputs")
    data: DataConfig
    regimes: RegimeConfig = RegimeConfig()


def load_config(path: Path) -> Config:
    with path.open() as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
