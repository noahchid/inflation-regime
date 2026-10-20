"""Build and validate the monthly log-return panel from raw sources."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inflation_regime.config import DataConfig
from inflation_regime.data.bonds import par_bond_returns
from inflation_regime.data.parsers import (
    month_end_index,
    month_end_last,
    parse_daily_csv,
    parse_fred_csv,
    parse_french_factors,
    parse_pink_sheet,
    read_french_zip,
)
from inflation_regime.data.snapshot import verify_snapshot

COLUMNS = ("inflation", "cash", "equity", "bond", "gold", "commodity")
RETURN_COLUMNS = ("cash", "equity", "bond", "gold", "commodity")
RISKY_ASSETS = ("equity", "bond", "gold", "commodity")
SOURCE_NAMES = ("cpi", "dgs10", "french", "gold", "pink_sheet")
MIN_MONTHS = 120
MAX_ABS_SIMPLE_RETURN = 0.5
MAX_ABS_MONTHLY_INFLATION = 0.05


class PanelValidationError(ValueError):
    """Raised when the panel or a raw input violates integrity checks."""


@dataclass(frozen=True)
class RawSources:
    cpi: pd.Series
    yield_10y: pd.Series
    french: pd.DataFrame
    gold: pd.Series
    commodity: pd.Series


def missing_months(index: pd.DatetimeIndex) -> list[str]:
    actual = index.to_period("M")
    expected = pd.period_range(actual.min(), actual.max(), freq="M")
    return [str(p) for p in expected.difference(actual)]


def interpolate_months(series: pd.Series, months: Iterable[str]) -> pd.Series:
    """Fill explicitly listed missing months by geometric interpolation of their neighbors."""
    out = series.copy()
    for month in months:
        target = month_end_index(pd.PeriodIndex([month], freq="M"))[0]
        if target in out.index:
            raise PanelValidationError(f"month {month} is not missing; refusing to impute it")
        before = target - pd.offsets.MonthEnd(1)
        after = target + pd.offsets.MonthEnd(1)
        if before not in out.index or after not in out.index:
            raise PanelValidationError(f"cannot impute {month}: both neighbors must be present")
        value = float(np.sqrt(out[before] * out[after]))
        out = pd.concat([out, pd.Series([value], index=pd.DatetimeIndex([target]), name=out.name)])
    return out.sort_index()


def load_raw_sources(cfg: DataConfig) -> RawSources:
    sources = {name: getattr(cfg, name) for name in SOURCE_NAMES}
    expected = {name: (src.url, src.filename) for name, src in sources.items()}
    paths = verify_snapshot(cfg.raw_dir, SOURCE_NAMES, expected=expected)
    pink = paths["pink_sheet"].read_bytes()
    return RawSources(
        cpi=interpolate_months(
            parse_fred_csv(paths["cpi"].read_text(), "CPIAUCSL"), cfg.cpi_impute_months
        ),
        yield_10y=month_end_last(parse_daily_csv(paths["dgs10"].read_text(), "DGS10")),
        french=parse_french_factors(read_french_zip(paths["french"].read_bytes())),
        gold=month_end_last(parse_daily_csv(paths["gold"].read_text(), "close_usd_per_troy_oz")),
        commodity=parse_pink_sheet(pink, "Monthly Indices", cfg.commodity_column),
    )


def _require_contiguous(name: str, index: pd.Index, since: pd.Timestamp) -> None:
    recent = pd.DatetimeIndex(index[index >= since])
    if len(recent) == 0:
        raise PanelValidationError(f"raw source '{name}' has no data on or after {since:%Y-%m}")
    gaps = missing_months(recent)
    if gaps:
        raise PanelValidationError(f"raw source '{name}' is missing months {gaps[:12]}")


def build_panel(raw: RawSources, start: str) -> pd.DataFrame:
    start_ts = month_end_index(pd.PeriodIndex([start], freq="M"))[0]
    base_ts = start_ts - pd.offsets.MonthEnd(1)
    for name, index in (
        ("cpi", raw.cpi.index),
        ("dgs10", raw.yield_10y.index),
        ("french", raw.french.index),
        ("gold", raw.gold.index),
        ("commodity", raw.commodity.index),
    ):
        _require_contiguous(name, index, base_ts)
    parts = {
        "inflation": np.log(raw.cpi).diff(),
        "cash": np.log1p(raw.french["RF"]),
        "equity": np.log1p(raw.french["Mkt-RF"] + raw.french["RF"]),
        "bond": np.log1p(par_bond_returns(raw.yield_10y)),
        "gold": np.log(raw.gold).diff(),
        "commodity": np.log(raw.commodity).diff(),
    }
    panel = pd.concat(parts, axis=1, join="inner").dropna()
    trimmed: pd.DataFrame = panel[panel.index >= start_ts]
    validate_panel(trimmed)
    return trimmed


def validate_panel(panel: pd.DataFrame) -> None:
    if tuple(panel.columns) != COLUMNS:
        raise PanelValidationError(f"panel columns {list(panel.columns)} != {list(COLUMNS)}")
    index = panel.index
    if not isinstance(index, pd.DatetimeIndex):
        raise PanelValidationError("panel index must be a DatetimeIndex")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise PanelValidationError("panel index must be strictly increasing")
    if not bool(index.is_month_end.all()):
        raise PanelValidationError("panel index must contain only month-end dates")
    if len(panel) < MIN_MONTHS:
        raise PanelValidationError(f"panel has {len(panel)} months; need at least {MIN_MONTHS}")
    gaps = missing_months(index)
    if gaps:
        raise PanelValidationError(f"panel is missing months {gaps[:12]}")
    if panel.isna().to_numpy().any():
        raise PanelValidationError("panel contains NaN values")
    returns = panel[list(RETURN_COLUMNS)]
    simple = pd.DataFrame(np.expm1(returns.to_numpy()), index=index, columns=returns.columns)
    bad = simple.abs() > MAX_ABS_SIMPLE_RETURN
    if bad.to_numpy().any():
        col = str(bad.any().idxmax())
        when = index[int(np.argmax(bad[col].to_numpy()))]
        value = float(simple[col].loc[when])
        raise PanelValidationError(
            f"implausible monthly return in '{col}' at {when:%Y-%m}: {value:.3f}"
        )
    inflation = pd.Series(np.expm1(panel["inflation"].to_numpy()), index=index).abs()
    if (inflation > MAX_ABS_MONTHLY_INFLATION).any():
        worst = index[int(np.argmax(inflation.to_numpy()))]
        raise PanelValidationError(f"implausible monthly inflation at {worst:%Y-%m}")
