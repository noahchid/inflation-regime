"""Synthetic data and raw-file builders shared across tests."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inflation_regime.config import Config
from inflation_regime.data.panel import COLUMNS, RawSources
from inflation_regime.data.snapshot import fetch_source


def _yyyymm(index: pd.DatetimeIndex) -> list[str]:
    return [f"{ts.year:04d}{ts.month:02d}" for ts in index]


def fred_csv(series_id: str, values: pd.Series, date_header: str = "observation_date") -> str:
    lines = [f"{date_header},{series_id}"]
    for ts, value in values.items():
        first_of_month = pd.Timestamp(year=ts.year, month=ts.month, day=1)
        text = "." if pd.isna(value) else f"{value:.6f}"
        lines.append(f"{first_of_month:%Y-%m-%d},{text}")
    return "\n".join(lines) + "\n"


def daily_csv(header: str, monthly: pd.Series, mid_month_factor: float = 1.1) -> str:
    """Daily CSV with a distorted mid-month row and the true value on each month-end."""
    lines = [header]
    for ts, value in monthly.items():
        lines.append(f"{ts.year:04d}-{ts.month:02d}-15,{value * mid_month_factor:.6f}")
        lines.append(f"{ts:%Y-%m-%d},{value:.6f}")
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


REGIME_TRANSITION = np.array([[0.98, 0.02], [0.04, 0.96]])

LOW_MEANS = {
    "inflation": 0.002,
    "cash": 0.003,
    "equity": 0.009,
    "bond": 0.004,
    "gold": 0.001,
    "commodity": 0.001,
}
ELEVATED_MEANS = {
    "inflation": 0.007,
    "cash": 0.005,
    "equity": 0.001,
    "bond": 0.000,
    "gold": 0.012,
    "commodity": 0.010,
}
LOW_VOLS = {
    "inflation": 0.001,
    "cash": 0.0005,
    "equity": 0.04,
    "bond": 0.02,
    "gold": 0.04,
    "commodity": 0.04,
}
ELEVATED_VOLS = {**LOW_VOLS, "inflation": 0.003}


def simulate_markov_chain(
    transition: np.ndarray, n: int, rng: np.random.Generator, start: int = 0
) -> np.ndarray:
    states = np.empty(n, dtype=int)
    states[0] = start
    for t in range(1, n):
        states[t] = rng.choice(transition.shape[0], p=transition[states[t - 1]])
    return states


def make_synthetic_panel(
    n_months: int = 480, seed: int = 0, elevated_means: dict[str, float] | None = None
) -> pd.DataFrame:
    """Two-regime panel with known parameters, in the real panel's column convention."""
    rng = np.random.default_rng(seed)
    states = simulate_markov_chain(REGIME_TRANSITION, n_months, rng)
    high = elevated_means or ELEVATED_MEANS
    means = np.array([[LOW_MEANS[c] for c in COLUMNS], [high[c] for c in COLUMNS]])
    vols = np.array([[LOW_VOLS[c] for c in COLUMNS], [ELEVATED_VOLS[c] for c in COLUMNS]])
    values = means[states] + vols[states] * rng.standard_normal((n_months, len(COLUMNS)))
    index = pd.date_range("1973-01-31", periods=n_months, freq="ME")
    return pd.DataFrame(values, index=index, columns=list(COLUMNS))


def make_raw_sources(n_months: int = 216, seed: int = 0) -> RawSources:
    """Raw-source levels consistent with make_synthetic_panel, starting one month earlier."""
    panel = make_synthetic_panel(n_months, seed)
    rng = np.random.default_rng(seed + 1)
    index = pd.date_range("1972-12-31", periods=n_months + 1, freq="ME")

    def level(base: float, log_returns: pd.Series) -> pd.Series:
        cumulative = np.concatenate([[0.0], np.cumsum(log_returns.to_numpy())])
        return pd.Series(base * np.exp(cumulative), index=index)

    rf = np.expm1(panel["cash"])
    french = pd.DataFrame({"Mkt-RF": np.expm1(panel["equity"]) - rf, "RF": rf}, index=panel.index)
    yield_10y = pd.Series(7.0 + np.cumsum(rng.normal(0.0, 0.1, n_months + 1)), index=index)
    return RawSources(
        cpi=level(40.0, panel["inflation"]),
        yield_10y=yield_10y.clip(lower=1.0),
        french=french,
        gold=level(65.0, panel["gold"]),
        commodity=level(20.0, panel["commodity"]),
    )


def make_config(
    raw_dir: Path, output_dir: Path, n_starts: int = 3, simulation: dict | None = None
) -> Config:
    def src(name: str, filename: str) -> dict[str, str]:
        return {"url": f"https://example.test/{name}", "filename": filename}

    raw: dict = {
        "seed": 7,
        "output_dir": str(output_dir),
        "data": {
            "raw_dir": str(raw_dir),
            "start": "1973-01",
            "cpi": src("cpi", "cpi.csv"),
            "dgs10": src("dgs10", "dgs10.csv"),
            "french": src("french", "french_factors.zip"),
            "gold": src("gold", "gold_daily.csv"),
            "pink_sheet": src("pink_sheet", "pink_sheet_monthly.xlsx"),
        },
        "regimes": {"k_regimes": 2, "n_starts": n_starts},
    }
    if simulation is not None:
        raw["simulation"] = simulation
    return Config.model_validate(raw)


def write_raw_snapshot(raw_dir: Path, raw: RawSources) -> None:
    """Write raw files in their real formats through fetch_source so a manifest exists."""
    payloads = {
        "https://example.test/cpi": fred_csv("CPIAUCSL", raw.cpi).encode(),
        "https://example.test/dgs10": daily_csv("observation_date,DGS10", raw.yield_10y).encode(),
        "https://example.test/gold": (
            daily_csv("date,close_usd_per_troy_oz", raw.gold) + "# Source: test fixture\n"
        ).encode(),
        "https://example.test/french": french_zip_bytes(
            french_csv_text(raw.french["Mkt-RF"] * 100, raw.french["RF"] * 100)
        ),
        "https://example.test/pink_sheet": pink_sheet_bytes(raw.gold, raw.commodity),
    }
    filenames = {
        "cpi": "cpi.csv",
        "dgs10": "dgs10.csv",
        "french": "french_factors.zip",
        "gold": "gold_daily.csv",
        "pink_sheet": "pink_sheet_monthly.xlsx",
    }
    for name, filename in filenames.items():
        url = f"https://example.test/{name}"
        fetch_source(name, url, filename, raw_dir, fetcher=lambda u: payloads[u])


def write_config_yaml(cfg: Config, path: Path) -> Path:
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return path
