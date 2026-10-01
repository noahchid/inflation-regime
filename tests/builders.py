"""Synthetic data and raw-file builders shared across tests."""

import io
import zipfile

import pandas as pd


def _yyyymm(index: pd.DatetimeIndex) -> list[str]:
    return [f"{ts.year:04d}{ts.month:02d}" for ts in index]


def fred_csv(series_id: str, values: pd.Series, date_header: str = "observation_date") -> str:
    lines = [f"{date_header},{series_id}"]
    for ts, value in values.items():
        first_of_month = pd.Timestamp(year=ts.year, month=ts.month, day=1)
        text = "." if pd.isna(value) else f"{value:.6f}"
        lines.append(f"{first_of_month:%Y-%m-%d},{text}")
    return "\n".join(lines) + "\n"


def french_csv_text(mkt_rf_pct: pd.Series, rf_pct: pd.Series) -> str:
    lines = [
        "This file was created using the 202608 CRSP database.",
        "The 1-month TBill rate data until 202405 are from Ibbotson Associates.",
        "",
        ",Mkt-RF,SMB,HML,RF",
    ]
    for ym, mkt, rf in zip(_yyyymm(mkt_rf_pct.index), mkt_rf_pct, rf_pct, strict=True):
        lines.append(f"{ym},{mkt:7.2f},{0.10:7.2f},{-0.20:7.2f},{rf:7.2f}")
    lines += ["", " Annual Factors: January-December ", ",Mkt-RF,SMB,HML,RF"]
    lines.append("  1990,  -13.90,  -13.55,  -9.80,   7.80")
    return "\r\n".join(lines) + "\r\n"


def french_zip_bytes(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("F-F_Research_Data_Factors.csv", text)
    return buffer.getvalue()


def _pink_dates(index: pd.DatetimeIndex) -> list[str]:
    return [f"{ts.year:04d}M{ts.month:02d}" for ts in index]


def pink_sheet_bytes(gold: pd.Series, total_index: pd.Series) -> bytes:
    """Mimic the World Bank CMO-Historical-Data-Monthly.xlsx layout."""
    title = [
        ["World Bank Commodity Price Data (The Pink Sheet)", None, None],
        ["monthly prices in nominal US dollars, 1960 to present", None, None],
        ["(monthly series are available only in nominal US dollars)", None, None],
        ["Updated on September 02, 2026", None, None],
    ]
    prices_rows = [
        *title,
        [None, "Crude oil, average", "Gold"],
        [None, "($/bbl)", "($/troy oz)"],
    ]
    for date, value in zip(_pink_dates(gold.index), gold, strict=True):
        prices_rows.append([date, "…", float(value)])
    indices_rows = [[r[0], None, None, None] for r in title] + [
        [None, None, None, None],
        [None, "Total Index", "Energy", "Non-energy **"],
        [None, None, None, None],
        [None, None, None, "Agriculture **"],
        [None, None, None, ""],
    ]
    for date, value in zip(_pink_dates(total_index.index), total_index, strict=True):
        indices_rows.append([date, float(value), float(value) * 0.9, float(value) * 1.1])
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(prices_rows).to_excel(
            writer, sheet_name="Monthly Prices", header=False, index=False
        )
        pd.DataFrame(indices_rows).to_excel(
            writer, sheet_name="Monthly Indices", header=False, index=False
        )
    return buffer.getvalue()
