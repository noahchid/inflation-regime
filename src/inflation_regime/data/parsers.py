"""Parsers for the raw source formats. Each returns month-end indexed data."""

import io
import re
import zipfile

import numpy as np
import pandas as pd

FRED_DATE_HEADERS = ("observation_date", "DATE")
FRENCH_HEADER_PREFIX = ",Mkt-RF"
PINK_DATE_PATTERN = r"\d{4}M\d{2}"


class SourceFormatError(ValueError):
    """Raised when a raw source file does not have the expected layout."""


def month_end_index(periods: pd.PeriodIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(periods.to_timestamp() + pd.offsets.MonthEnd(0))


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    date_col = str(df.columns[0])
    if date_col not in FRED_DATE_HEADERS:
        raise SourceFormatError(
            f"unexpected FRED date column {date_col!r}; expected one of {FRED_DATE_HEADERS}"
        )
    if series_id not in df.columns:
        raise SourceFormatError(f"FRED column {series_id!r} not found; got {list(df.columns)}")
    periods = pd.DatetimeIndex(pd.to_datetime(df[date_col])).to_period("M")
    values = df[series_id].astype(float).to_numpy()
    return pd.Series(values, index=month_end_index(periods), name=series_id).dropna()


def read_french_zip(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise SourceFormatError(f"expected one CSV in Ken French zip, found {members}")
        return zf.read(members[0]).decode("latin-1")


def parse_french_factors(text: str) -> pd.DataFrame:
    """Parse the monthly block of F-F_Research_Data_Factors; returns decimals."""
    lines = text.splitlines()
    try:
        start = next(
            i
            for i, line in enumerate(lines)
            if line.replace(" ", "").startswith(FRENCH_HEADER_PREFIX)
        )
    except StopIteration as exc:
        raise SourceFormatError("Ken French header line ',Mkt-RF,...' not found") from exc
    header = [c.strip() for c in lines[start].split(",")]
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        parts = [p.strip() for p in line.split(",")]
        if not re.fullmatch(r"\d{6}", parts[0]):
            break
        rows.append(parts)
    if not rows:
        raise SourceFormatError("no monthly rows found after Ken French header")
    df = pd.DataFrame(rows, columns=["yyyymm", *header[1:]])
    for col in ("Mkt-RF", "RF"):
        if col not in df.columns:
            raise SourceFormatError(f"Ken French column {col!r} not found; got {header}")
    periods = pd.PeriodIndex([f"{v[:4]}-{v[4:]}" for v in df["yyyymm"]], freq="M")
    out = df[["Mkt-RF", "RF"]].astype(float) / 100.0
    out.index = month_end_index(periods)
    return out


def _normalize(label: str) -> str:
    return re.sub(r"\s+", " ", label.replace("*", "")).strip().lower()


def parse_pink_sheet(data: bytes, sheet: str, column: str) -> pd.Series:
    """Extract one named column from a World Bank Pink Sheet monthly sheet."""
    try:
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=None)
    except ValueError as exc:
        raise SourceFormatError(f"Pink Sheet sheet {sheet!r} not found") from exc
    date_mask = df.iloc[:, 0].astype(str).str.fullmatch(PINK_DATE_PATTERN).to_numpy(dtype=bool)
    if not date_mask.any():
        raise SourceFormatError(f"no YYYYMmm date rows in Pink Sheet sheet {sheet!r}")
    first_data_row = int(np.flatnonzero(date_mask)[0])
    header_block = df.iloc[:first_data_row]
    target = _normalize(column)
    matches = [
        j
        for j in range(1, df.shape[1])
        if any(isinstance(v, str) and _normalize(v) == target for v in header_block.iloc[:, j])
    ]
    if len(matches) != 1:
        raise SourceFormatError(
            f"expected exactly one column {column!r} in sheet {sheet!r}, found {len(matches)}"
        )
    rows = df.loc[date_mask]
    periods = pd.PeriodIndex([str(d).replace("M", "-") for d in rows.iloc[:, 0]], freq="M")
    values = pd.to_numeric(rows.iloc[:, matches[0]], errors="coerce").to_numpy(dtype=float)
    return pd.Series(values, index=month_end_index(periods), name=column).dropna()
