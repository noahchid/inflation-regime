"""Typed run configuration loaded from YAML."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Month = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    url: str
    filename: str


class DataConfig(_Strict):
    raw_dir: Path = Path("data/raw")
    start: str = Field(default="1973-01", pattern=r"^\d{4}-\d{2}$")
    cpi: SourceConfig
    dgs10: SourceConfig  # daily 10Y yield; sampled at month-end
    french: SourceConfig
    gold: SourceConfig  # daily LBMA fixes; sampled at month-end
    pink_sheet: SourceConfig  # commodities only (monthly-average spot index)
    commodity_column: str = "Total Index"
    # Months with no published CPI (e.g. 2025-10, US government shutdown), filled by
    # geometric interpolation. Any other gap still fails validation.
    cpi_impute_months: tuple[Month, ...] = ()


class RegimeConfig(_Strict):
    k_regimes: int = Field(default=2, ge=2, le=3)
    n_starts: int = Field(default=20, ge=1)


RegimeModelName = Literal["full", "mean_only", "variance_only"]


class SimulationConfig(_Strict):
    n_paths: int = Field(default=10_000, ge=100)
    horizon_months: int = Field(default=60, ge=12)
    parameter_uncertainty: bool = True
    n_resamples: int = Field(default=500, ge=10)
    block_length: float = Field(default=6.0, ge=1.0)
    rebalance: Literal["monthly", "annual"] = "monthly"
    regime_models: tuple[RegimeModelName, ...] = ("full", "mean_only")
    switch_month: int = Field(default=12, ge=1)
    replay_start: Month = "1973-01"
    replay_end: Month = "1982-12"

    @model_validator(mode="after")
    def _switch_inside_horizon(self) -> "SimulationConfig":
        if self.switch_month >= self.horizon_months:
            raise ValueError("switch_month must be smaller than horizon_months")
        return self


class Config(_Strict):
    seed: int = 20260930
    output_dir: Path = Path("outputs")
    data: DataConfig
    regimes: RegimeConfig = RegimeConfig()
    simulation: SimulationConfig = SimulationConfig()


def load_config(path: Path) -> Config:
    with path.open() as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
