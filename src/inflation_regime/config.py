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
    gold: SourceConfig  # daily closes (LBMA fixes, then Metals.dev); sampled at month-end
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


class ForecastConfig(_Strict):
    first_origin: Month = "1990-01"
    horizons: tuple[int, ...] = (1, 12, 60)
    refit_every_months: int = Field(default=12, ge=1)
    max_arma_order: int = Field(default=3, ge=0)
    n_starts: int = Field(default=5, ge=1)
    pit_bins: int = Field(default=10, ge=2)

    @model_validator(mode="after")
    def _positive_horizons(self) -> "ForecastConfig":
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("horizons must be positive month counts")
        return self


class BacktestConfig(_Strict):
    first_decision: Month = "1990-01"
    hold_months: int = Field(default=12, ge=1)
    n_starts: int = Field(default=5, ge=1)
    regime_models: tuple[RegimeModelName, ...] = ("full", "mean_only")
    horizon_months: int = Field(default=60, ge=1)
    n_bootstrap: int = Field(default=2000, ge=100)
    block_length: float = Field(default=6.0, ge=1.0)
    attribution_threshold: float = 4.0
    episodes: tuple[tuple[Month, Month], ...] = (("2021-01", "2023-12"),)
    # CPI for month t is published mid t+1: decisions at t estimate on data through t - lag.
    signal_lag_months: int = Field(default=1, ge=0)


class RobustnessConfig(_Strict):
    n_paths: int = Field(default=2000, ge=100)
    n_resamples: int = Field(default=200, ge=10)
    absolute_thresholds: tuple[float, ...] = (3.0, 3.5, 4.0, 4.5, 5.0)
    relative_windows_years: tuple[int, ...] = (5, 10, 20)
    relative_margins: tuple[float, ...] = (0.0, 0.5, 1.0)
    block_lengths: tuple[float, ...] = (3.0, 12.0)
    transition_prior: float = Field(default=1.0, gt=0.0)
    episodes: tuple[tuple[Month, Month], ...] = (("1973-01", "1982-12"), ("2021-01", "2023-12"))


class Config(_Strict):
    seed: int = 20260930
    output_dir: Path = Path("outputs")
    data: DataConfig
    regimes: RegimeConfig = RegimeConfig()
    simulation: SimulationConfig = SimulationConfig()
    forecast: ForecastConfig = ForecastConfig()
    backtest: BacktestConfig = BacktestConfig()
    robustness: RobustnessConfig = RobustnessConfig()


def load_config(path: Path) -> Config:
    with path.open() as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
