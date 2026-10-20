import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.parsers import (
    SourceFormatError,
    month_end_index,
    month_end_last,
    parse_daily_csv,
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


DAILY_FRED = """observation_date,DGS10
1990-01-02,7.94
1990-01-31,8.21
1990-02-01,8.25
1990-02-27,8.50
1990-02-28,.
"""

GOLDPRICE = """date,close_usd_per_troy_oz
1990-01-02,401.0
1990-01-31,415.0
1990-02-28,407.5
# Source: GoldPrice.com (LBMA fixes + Metals.dev). License: CC BY 4.0
"""


def test_parse_daily_csv_fred_skips_missing() -> None:
    s = parse_daily_csv(
        DAILY_FRED.replace("1990-02-28,.\n1990-02-27,8.50\n", "1990-02-27,8.50\n1990-02-28,.\n"),
        "DGS10",
    )
    assert s.name == "DGS10"
    assert s.index[-1] == pd.Timestamp("1990-02-27")
    assert len(s) == 4


def test_parse_daily_csv_ignores_comment_lines() -> None:
    s = parse_daily_csv(GOLDPRICE, "close_usd_per_troy_oz")
    assert len(s) == 3
    assert s.iloc[-1] == pytest.approx(407.5)


def test_parse_daily_csv_rejects_unsorted_or_duplicate_dates() -> None:
    with pytest.raises(SourceFormatError, match="increasing"):
        parse_daily_csv(DAILY_FRED.replace("1990-01-31", "1990-03-31"), "DGS10")


def test_parse_daily_csv_names_missing_column() -> None:
    with pytest.raises(SourceFormatError, match="DGS10"):
        parse_daily_csv(GOLDPRICE, "DGS10")


def test_parse_daily_csv_rejects_non_numeric_values() -> None:
    with pytest.raises(SourceFormatError, match="non-numeric"):
        parse_daily_csv(GOLDPRICE.replace("415.0", "4l5.0"), "close_usd_per_troy_oz")


def test_month_end_last_takes_last_observation_of_each_month() -> None:
    daily = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.DatetimeIndex(["1990-01-10", "1990-01-31", "1990-02-15", "1990-02-27"]),
        name="x",
    )
    monthly = month_end_last(daily)
    assert list(monthly.index) == [pd.Timestamp("1990-01-31"), pd.Timestamp("1990-02-28")]
    assert monthly.tolist() == [2.0, 4.0]


def test_month_end_last_drops_incomplete_final_month() -> None:
    daily = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["1990-01-31", "1990-02-05"]), name="x")
    assert list(month_end_last(daily).index) == [pd.Timestamp("1990-01-31")]


def test_month_end_last_rejects_stale_interior_month() -> None:
    daily = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.DatetimeIndex(["1990-01-31", "1990-02-10", "1990-03-30"]),
        name="gold",
    )
    with pytest.raises(SourceFormatError, match=r"gold.*1990-02"):
        month_end_last(daily)
