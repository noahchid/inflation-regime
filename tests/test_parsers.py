import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.parsers import (
    SourceFormatError,
    month_end_index,
    parse_fred_csv,
    parse_french_factors,
    parse_pink_sheet,
    read_french_zip,
)
from tests.builders import fred_csv, french_csv_text, french_zip_bytes, pink_sheet_bytes

IDX = pd.date_range("1973-01-31", periods=4, freq="ME")


def test_month_end_index() -> None:
    periods = pd.PeriodIndex(["1973-01", "1973-02"], freq="M")
    assert list(month_end_index(periods)) == [
        pd.Timestamp("1973-01-31"),
        pd.Timestamp("1973-02-28"),
    ]


@pytest.mark.parametrize("header", ["observation_date", "DATE"])
def test_parse_fred_csv(header: str) -> None:
    values = pd.Series([42.0, 42.5, np.nan, 43.0], index=IDX)
    s = parse_fred_csv(fred_csv("CPIAUCSL", values, date_header=header), "CPIAUCSL")
    assert s.name == "CPIAUCSL"
    assert list(s.index) == [IDX[0], IDX[1], IDX[3]]  # "." dropped
    assert s.iloc[1] == pytest.approx(42.5)


def test_parse_fred_csv_wrong_series_names_column() -> None:
    text = fred_csv("GS10", pd.Series([7.0], index=IDX[:1]))
    with pytest.raises(SourceFormatError, match="CPIAUCSL"):
        parse_fred_csv(text, "CPIAUCSL")


def test_parse_fred_csv_unknown_date_header() -> None:
    with pytest.raises(SourceFormatError, match="date column"):
        parse_fred_csv("when,CPIAUCSL\n1973-01-01,42.0\n", "CPIAUCSL")


def test_parse_french_factors_monthly_block_only() -> None:
    text = french_csv_text(
        pd.Series([1.5, -2.0, 0.5, 3.0], index=IDX), pd.Series([0.4, 0.5, 0.5, 0.6], index=IDX)
    )
    df = parse_french_factors(read_french_zip(french_zip_bytes(text)))
    assert list(df.columns) == ["Mkt-RF", "RF"]
    assert list(df.index) == list(IDX)
    assert df.loc[IDX[1], "Mkt-RF"] == pytest.approx(-0.02)
    assert df.loc[IDX[3], "RF"] == pytest.approx(0.006)


def test_parse_french_missing_header() -> None:
    with pytest.raises(SourceFormatError, match="Mkt-RF"):
        parse_french_factors("preamble\n,SMB,HML\n197301,1,2\n")


def test_parse_pink_sheet_gold_and_index() -> None:
    gold = pd.Series([65.0, 68.0, 72.0, 80.0], index=IDX)
    total = pd.Series([20.0, 21.0, 22.0, 23.0], index=IDX)
    data = pink_sheet_bytes(gold, total)
    g = parse_pink_sheet(data, "Monthly Prices", "Gold")
    t = parse_pink_sheet(data, "Monthly Indices", "Total Index")
    pd.testing.assert_series_equal(g, gold.rename("Gold"), check_freq=False)
    pd.testing.assert_series_equal(t, total.rename("Total Index"), check_freq=False)


def test_parse_pink_sheet_ignores_double_star_suffix() -> None:
    data = pink_sheet_bytes(pd.Series([1.0], index=IDX[:1]), pd.Series([2.0], index=IDX[:1]))
    s = parse_pink_sheet(data, "Monthly Indices", "Non-energy")
    assert s.iloc[0] == pytest.approx(2.2)


def test_parse_pink_sheet_ellipsis_is_missing() -> None:
    data = pink_sheet_bytes(pd.Series([1.0], index=IDX[:1]), pd.Series([2.0], index=IDX[:1]))
    assert parse_pink_sheet(data, "Monthly Prices", "Crude oil, average").empty


def test_parse_pink_sheet_missing_column_named() -> None:
    data = pink_sheet_bytes(pd.Series([1.0], index=IDX[:1]), pd.Series([2.0], index=IDX[:1]))
    with pytest.raises(SourceFormatError, match="Platinum"):
        parse_pink_sheet(data, "Monthly Prices", "Platinum")


def test_parse_pink_sheet_missing_sheet_named() -> None:
    data = pink_sheet_bytes(pd.Series([1.0], index=IDX[:1]), pd.Series([2.0], index=IDX[:1]))
    with pytest.raises(SourceFormatError, match="Annual Prices"):
        parse_pink_sheet(data, "Annual Prices", "Gold")
