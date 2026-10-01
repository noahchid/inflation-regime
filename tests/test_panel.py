import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.panel import (
    COLUMNS,
    PanelValidationError,
    RawSources,
    build_panel,
    missing_months,
    validate_panel,
)
from tests.builders import make_raw_sources, make_synthetic_panel


def test_build_panel_columns_and_values() -> None:
    raw = make_raw_sources()
    panel = build_panel(raw, "1973-01")
    assert tuple(panel.columns) == COLUMNS
    assert panel.index[0] == pd.Timestamp("1973-01-31")
    t = pd.Timestamp("1980-06-30")
    expected_equity = np.log1p(raw.french.loc[t, "Mkt-RF"] + raw.french.loc[t, "RF"])
    assert panel.loc[t, "equity"] == pytest.approx(expected_equity)
    prev = pd.Timestamp("1980-05-31")
    assert panel.loc[t, "inflation"] == pytest.approx(np.log(raw.cpi[t] / raw.cpi[prev]))


def test_build_panel_respects_start() -> None:
    panel = build_panel(make_raw_sources(), "1975-03")
    assert panel.index[0] == pd.Timestamp("1975-03-31")


def test_panel_ends_at_latest_common_month() -> None:
    raw = make_raw_sources()
    shorter = RawSources(
        cpi=raw.cpi,
        gs10=raw.gs10,
        french=raw.french,
        gold=raw.gold,
        commodity=raw.commodity.iloc[:-6],
    )
    panel = build_panel(shorter, "1973-01")
    assert panel.index[-1] == shorter.commodity.index[-1]


def test_interior_gap_in_raw_source_is_rejected() -> None:
    raw = make_raw_sources()
    gap = pd.Timestamp("1980-06-30")
    gappy = RawSources(
        cpi=raw.cpi,
        gs10=raw.gs10,
        french=raw.french,
        gold=raw.gold.drop(gap),
        commodity=raw.commodity,
    )
    with pytest.raises(PanelValidationError, match=r"gold.*1980-06"):
        build_panel(gappy, "1973-01")


def test_missing_months() -> None:
    idx = pd.DatetimeIndex(["1990-01-31", "1990-02-28", "1990-05-31"])
    assert missing_months(idx) == ["1990-03", "1990-04"]


def test_validate_rejects_out_of_bounds_return() -> None:
    panel = make_synthetic_panel(240)
    panel.iloc[50, panel.columns.get_loc("gold")] = np.log(1.8)
    with pytest.raises(PanelValidationError, match="gold"):
        validate_panel(panel)


def test_validate_rejects_extreme_inflation() -> None:
    panel = make_synthetic_panel(240)
    panel.iloc[10, panel.columns.get_loc("inflation")] = 0.2
    with pytest.raises(PanelValidationError, match="inflation"):
        validate_panel(panel)


def test_validate_rejects_nan_and_non_month_end() -> None:
    panel = make_synthetic_panel(240)
    with_nan = panel.copy()
    with_nan.iloc[3, 2] = np.nan
    with pytest.raises(PanelValidationError, match="NaN"):
        validate_panel(with_nan)
    shifted = panel.copy()
    shifted.index = shifted.index - pd.Timedelta(days=1)
    with pytest.raises(PanelValidationError, match="month-end"):
        validate_panel(shifted)


def test_validate_rejects_short_panel() -> None:
    with pytest.raises(PanelValidationError, match="120"):
        validate_panel(make_synthetic_panel(60))


def test_validate_rejects_wrong_columns() -> None:
    panel = make_synthetic_panel(240).rename(columns={"gold": "Gold"})
    with pytest.raises(PanelValidationError, match="columns"):
        validate_panel(panel)
