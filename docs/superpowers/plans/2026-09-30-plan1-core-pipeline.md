# Plan 1 — Core Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the foundation of the inflation-regime framework: reproducible data snapshot → validated monthly panel → 2-state Markov-switching inflation regimes → regime-weighted (shrunk) moments → long-only max-Sharpe allocations per regime, runnable as `inflation-regime fetch|build|run`.

**Architecture:** `src/`-layout Python package with one responsibility per module: `data/` (snapshot cache, source parsers, bond-return construction, panel build/validation), `regimes/` (Markov-switching fit, threshold definitions, regime moments), `optimize/` (convex tangency solver), `pipeline.py` (wires them together), `cli.py` (typer). All randomness is seeded from config. Tests run offline against synthetic fixtures built in `tests/builders.py`.

**Tech Stack:** Python 3.12, uv, pandas 3, numpy 2, statsmodels 0.14 (`MarkovRegression`), scikit-learn (test oracle for Ledoit-Wolf), cvxpy 1.6, pydantic 2, PyYAML, typer, openpyxl; pytest, hypothesis, ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-09-30-inflation-regime-design.md` (this is Plan 1 of 3; Plan 2 = simulation/resampling/stress tests, Plan 3 = forecasting/backtest/robustness/report).

## Global Constraints

- Python `>=3.12`; dependencies managed only via `uv add`; `uv.lock` committed.
- `src/` layout, package name `inflation_regime`, CLI entry point `inflation-regime`.
- All randomness flows from `Config.seed` via `numpy.random.default_rng`; no global `np.random` state.
- Default `uv run pytest` makes **no network calls**; live-download tests are marked `@pytest.mark.network` and excluded by default.
- Panel convention: monthly, **month-end** `DatetimeIndex`, columns exactly `("inflation", "cash", "equity", "bond", "gold", "commodity")`, values are monthly **log** returns (log CPI change for inflation).
- Sample starts no earlier than `1973-01` (config `data.start`) and ends at the latest month common to all sources.
- Sharpe ratios use returns in excess of `cash` (Ken French `RF`).
- Commodities are a **spot price index proxy** (World Bank Pink Sheet `Total Index`), not an investable return — label it so in any user-facing output.
- `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy` (strict on `src/`), and `uv run pytest` must all pass at the end of every task.
- Every commit message ends with the trailer line: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Source layout drift** (FRED renames its date header, World Bank moves/renames a column, Ken French adds header lines) → a `SourceFormatError` naming the expected column/header, never silent NaNs. Pinned in Task 4.
2. **Interior gaps in a raw source** (a missing month in gold or CPI) → `PanelValidationError` listing the missing months; a log-diff must never silently span two months. Pinned in Task 6.
3. **Sources ending in different months** (the Pink Sheet lags FRED/French by months) → panel ends at the latest common month and the CLI prints the sample end so truncation is visible. Pinned in Tasks 6 and 7.
4. **A regime where no asset beats cash** → that allocation row is reported as infeasible with a status, and the pipeline still completes. Pinned in Task 12.
5. **A regime with too few effective observations** → `ThinRegimeError` naming the regime and its effective sample size rather than a garbage covariance. Pinned in Task 10.

---

## File Map

```
pyproject.toml, .python-version, uv.lock, README.md, .github/workflows/ci.yml
configs/base.yaml
src/inflation_regime/
  __init__.py            # __version__
  config.py              # pydantic Config + load_config
  cli.py                 # typer app: fetch, build, run
  pipeline.py            # run_core, write_core_outputs
  data/__init__.py
  data/snapshot.py       # download cache + manifest + verification
  data/parsers.py        # FRED CSV, Ken French zip/CSV, Pink Sheet xlsx
  data/bonds.py          # par-bond total-return construction
  data/panel.py          # RawSources, build_panel, validate_panel
  regimes/__init__.py
  regimes/markov.py      # fit_markov_switching → RegimeFit
  regimes/thresholds.py  # absolute/relative regimes, count transition matrix
  regimes/moments.py     # weighted Ledoit-Wolf, regime moments, log→simple excess moments
  optimize/__init__.py
  optimize/tangency.py   # max_sharpe_weights, sharpe_ratio
tests/
  __init__.py, builders.py
  test_smoke.py, test_config.py, test_snapshot.py, test_parsers.py, test_bonds.py,
  test_panel.py, test_cli.py, test_markov.py, test_thresholds.py, test_moments.py,
  test_tangency.py, test_pipeline.py
  golden/core_allocations.csv
```

---

### Task 1: Project scaffolding and tooling

**Files:**
- Create: `pyproject.toml`, `.python-version`, `src/inflation_regime/__init__.py`, `tests/__init__.py`, `tests/test_smoke.py`, `.github/workflows/ci.yml`, `README.md`

**Interfaces:**
- Consumes: nothing.
- Produces: installable package `inflation_regime` with `__version__ = "0.1.0"`; pytest configured with `pythonpath = ["."]` so tests can `from tests.builders import ...`; `network` marker registered and excluded by default.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "inflation-regime"
version = "0.1.0"
description = "Inflation regime forecasting and regime-aware portfolio stress testing"
readme = "README.md"
requires-python = ">=3.12"
dependencies = []

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/inflation_regime"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "NPY", "RUF"]

[tool.mypy]
python_version = "3.12"
strict = true
files = ["src"]

[[tool.mypy.overrides]]
module = ["statsmodels.*", "cvxpy.*", "sklearn.*", "scipy.*"]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "-m 'not network' --strict-markers"
markers = ["network: requires internet access (excluded by default)"]
```

- [ ] **Step 2: Pin Python and add dependencies**

Run:
```bash
uv python pin 3.12
uv add numpy pandas scipy statsmodels scikit-learn cvxpy pydantic pyyaml typer openpyxl
uv add --dev pytest pytest-cov hypothesis ruff mypy pandas-stubs types-PyYAML
```
Expected: `.python-version`, `uv.lock`, `.venv/` created; `pyproject.toml` dependencies populated.

- [ ] **Step 3: Write the failing smoke test**

`tests/__init__.py`: empty file.

`tests/test_smoke.py`:
```python
import inflation_regime


def test_version() -> None:
    assert inflation_regime.__version__ == "0.1.0"
```

- [ ] **Step 4: Run it to verify it fails**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: FAIL (`ModuleNotFoundError` or `AttributeError: __version__`).

- [ ] **Step 5: Create the package**

`src/inflation_regime/__init__.py`:
```python
"""Inflation regime forecasting and regime-aware portfolio stress testing."""

__version__ = "0.1.0"
```

Run: `uv sync`

- [ ] **Step 6: Run the smoke test**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: PASS.

- [ ] **Step 7: Add CI and README stub**

`.github/workflows/ci.yml`:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: uv sync --locked
      - run: uv run ruff check .
      - run: uv run ruff format --check .
      - run: uv run mypy
      - run: uv run pytest --cov=inflation_regime --cov-report=term-missing
```

`README.md`:
```markdown
# Inflation Regime Forecasting & Portfolio Stress Testing

Regime-aware asset allocation across low and elevated US inflation regimes, built on a
Markov-switching inflation model, regime-conditional Monte Carlo simulation, and resampled
Sharpe optimization. See `docs/superpowers/specs/` for the design.
```

- [ ] **Step 8: Verify all tooling passes**

Run: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`
Expected: all succeed (run `uv run ruff format .` first if format check complains).

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml .python-version uv.lock README.md .github src tests
git commit -m "chore: scaffold package, tooling, and CI" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Typed configuration

**Files:**
- Create: `src/inflation_regime/config.py`, `configs/base.yaml`, `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `SourceConfig(url: str, filename: str)`
  - `DataConfig(raw_dir: Path = Path("data/raw"), start: str = "1973-01", cpi, gs10, french, pink_sheet: SourceConfig, gold_column: str = "Gold", commodity_column: str = "Total Index")`
  - `RegimeConfig(k_regimes: int = 2 [2..3], n_starts: int = 20 [>=1])`
  - `Config(seed: int = 20260930, output_dir: Path = Path("outputs"), data: DataConfig, regimes: RegimeConfig)`
  - `load_config(path: Path) -> Config`
  - All models are frozen and reject unknown keys.

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:
```python
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from inflation_regime.config import Config, load_config

BASE = Path("configs/base.yaml")


def _base_dict() -> dict:
    return yaml.safe_load(BASE.read_text())


def test_base_config_loads() -> None:
    cfg = load_config(BASE)
    assert cfg.data.start == "1973-01"
    assert cfg.regimes.k_regimes == 2
    assert cfg.data.cpi.url.endswith("id=CPIAUCSL")
    assert cfg.data.commodity_column == "Total Index"


def test_unknown_key_rejected() -> None:
    raw = _base_dict()
    raw["typo_key"] = 1
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_k_regimes_bounds() -> None:
    raw = _base_dict()
    raw["regimes"] = {"k_regimes": 4}
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_bad_start_format_rejected() -> None:
    raw = _base_dict()
    raw["data"]["start"] = "1973/01"
    with pytest.raises(ValidationError):
        Config.model_validate(raw)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.config`).

- [ ] **Step 3: Implement**

`src/inflation_regime/config.py`:
```python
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
```

`configs/base.yaml`:
```yaml
seed: 20260930
output_dir: outputs
data:
  raw_dir: data/raw
  start: "1973-01"
  cpi:
    url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL
    filename: cpi.csv
  gs10:
    url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=GS10
    filename: gs10.csv
  french:
    url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip
    filename: french_factors.zip
  pink_sheet:
    url: https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx
    filename: pink_sheet_monthly.xlsx
  gold_column: Gold
  commodity_column: Total Index
regimes:
  k_regimes: 2
  n_starts: 20
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/config.py configs/base.yaml tests/test_config.py
git commit -m "feat: add typed YAML configuration" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Raw data snapshot cache and manifest

**Files:**
- Create: `src/inflation_regime/data/__init__.py` (empty docstring module), `src/inflation_regime/data/snapshot.py`, `tests/test_snapshot.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class SnapshotError(RuntimeError)`
  - `@dataclass(frozen=True) ManifestEntry(name: str, url: str, filename: str, sha256: str, fetched_at: str)`
  - `Fetcher = Callable[[str], bytes]`; `http_fetch(url: str) -> bytes`
  - `sha256_bytes(data: bytes) -> str`
  - `load_manifest(raw_dir: Path) -> dict[str, ManifestEntry]`
  - `fetch_source(name: str, url: str, filename: str, raw_dir: Path, fetcher: Fetcher = http_fetch, refresh: bool = False) -> ManifestEntry`
  - `verify_snapshot(raw_dir: Path, names: Iterable[str]) -> dict[str, Path]`

- [ ] **Step 1: Write the failing tests**

`tests/test_snapshot.py`:
```python
from pathlib import Path

import pytest

from inflation_regime.data.snapshot import (
    SnapshotError,
    fetch_source,
    load_manifest,
    sha256_bytes,
    verify_snapshot,
)


class CountingFetcher:
    def __init__(self, payload: bytes = b"a,b\n1,2\n") -> None:
        self.payload = payload
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        return self.payload


def test_fetch_writes_file_and_manifest(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    entry = fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    assert (tmp_path / "cpi.csv").read_bytes() == fetcher.payload
    assert entry.sha256 == sha256_bytes(fetcher.payload)
    assert load_manifest(tmp_path)["cpi"] == entry


def test_cached_source_not_refetched(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    assert len(fetcher.calls) == 1


def test_refresh_and_url_change_refetch(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher, refresh=True)
    fetch_source("cpi", "https://x.test/cpi2", "cpi.csv", tmp_path, fetcher=fetcher)
    assert len(fetcher.calls) == 3


def test_empty_download_rejected(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="empty"):
        fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher(b""))


def test_verify_snapshot_ok(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    assert verify_snapshot(tmp_path, ["cpi"]) == {"cpi": tmp_path / "cpi.csv"}


def test_verify_snapshot_detects_tampering(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    (tmp_path / "cpi.csv").write_bytes(b"tampered")
    with pytest.raises(SnapshotError, match="hash mismatch"):
        verify_snapshot(tmp_path, ["cpi"])


def test_verify_snapshot_missing_source(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="inflation-regime fetch"):
        verify_snapshot(tmp_path, ["cpi"])


def test_verify_snapshot_missing_file(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    (tmp_path / "cpi.csv").unlink()
    with pytest.raises(SnapshotError, match="missing"):
        verify_snapshot(tmp_path, ["cpi"])
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_snapshot.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/data/__init__.py`:
```python
"""Data acquisition, parsing, and panel construction."""
```

`src/inflation_regime/data/snapshot.py`:
```python
"""Cache raw source downloads with a SHA-256 manifest so analyses run on frozen data."""

import hashlib
import json
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_NAME = "manifest.json"
USER_AGENT = "inflation-regime/0.1 (academic research)"

Fetcher = Callable[[str], bytes]


class SnapshotError(RuntimeError):
    """Raised when the raw-data snapshot is missing, empty, or has been modified."""


@dataclass(frozen=True)
class ManifestEntry:
    name: str
    url: str
    filename: str
    sha256: str
    fetched_at: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def http_fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def load_manifest(raw_dir: Path) -> dict[str, ManifestEntry]:
    path = raw_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {name: ManifestEntry(**entry) for name, entry in raw.items()}


def _write_manifest(raw_dir: Path, manifest: dict[str, ManifestEntry]) -> None:
    payload = {name: asdict(entry) for name, entry in sorted(manifest.items())}
    (raw_dir / MANIFEST_NAME).write_text(json.dumps(payload, indent=2) + "\n")


def fetch_source(
    name: str,
    url: str,
    filename: str,
    raw_dir: Path,
    fetcher: Fetcher = http_fetch,
    refresh: bool = False,
) -> ManifestEntry:
    """Download `url` into `raw_dir/filename` unless an identical cached copy exists."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    existing = manifest.get(name)
    target = raw_dir / filename
    if existing is not None and not refresh and existing.url == url and target.exists():
        return existing
    data = fetcher(url)
    if not data:
        raise SnapshotError(f"empty download for '{name}' from {url}")
    target.write_bytes(data)
    entry = ManifestEntry(
        name=name,
        url=url,
        filename=filename,
        sha256=sha256_bytes(data),
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    manifest[name] = entry
    _write_manifest(raw_dir, manifest)
    return entry


def verify_snapshot(raw_dir: Path, names: Iterable[str]) -> dict[str, Path]:
    """Return paths for `names`, raising if any is absent or differs from its manifest hash."""
    manifest = load_manifest(raw_dir)
    paths: dict[str, Path] = {}
    for name in names:
        entry = manifest.get(name)
        if entry is None:
            raise SnapshotError(
                f"source '{name}' missing from manifest in {raw_dir}; run `inflation-regime fetch`"
            )
        path = raw_dir / entry.filename
        if not path.exists():
            raise SnapshotError(f"file {path} for source '{name}' is missing")
        if sha256_bytes(path.read_bytes()) != entry.sha256:
            raise SnapshotError(f"hash mismatch for '{name}' ({path}); file changed since fetch")
        paths[name] = path
    return paths
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_snapshot.py -v`
Expected: 8 passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/data tests/test_snapshot.py
git commit -m "feat: add raw data snapshot cache with SHA-256 manifest" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Source parsers and shared test builders

**Files:**
- Create: `src/inflation_regime/data/parsers.py`, `tests/builders.py`, `tests/test_parsers.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (`inflation_regime.data.parsers`):
  - `class SourceFormatError(ValueError)`
  - `month_end_index(periods: pd.PeriodIndex) -> pd.DatetimeIndex`
  - `parse_fred_csv(text: str, series_id: str) -> pd.Series` (month-end index, float, NaN rows dropped, name = series_id)
  - `read_french_zip(data: bytes) -> str`
  - `parse_french_factors(text: str) -> pd.DataFrame` (columns `["Mkt-RF", "RF"]`, **decimals**, month-end index, monthly block only)
  - `parse_pink_sheet(data: bytes, sheet: str, column: str) -> pd.Series` (month-end index, NaN rows dropped)
- Produces (`tests.builders`, used by Tasks 6, 7, 8, 12):
  - `fred_csv(series_id: str, values: pd.Series, date_header: str = "observation_date") -> str`
  - `french_csv_text(mkt_rf_pct: pd.Series, rf_pct: pd.Series) -> str`
  - `french_zip_bytes(text: str) -> bytes`
  - `pink_sheet_bytes(gold: pd.Series, total_index: pd.Series) -> bytes`

Real formats (verified 2026-09-30): FRED fredgraph CSV header is `observation_date,<ID>` (older files used `DATE`), missing values are `.`; Ken French zip holds one CRLF CSV with a variable number of preamble lines, a monthly block starting at the line `,Mkt-RF,SMB,HML,RF` with rows like `202608,   2.56,   0.34,  -3.54,   0.29` (percent), then a blank line and an annual block; the Pink Sheet xlsx has sheets `Monthly Prices` (names in row 4, units row 5, data from row 6) and `Monthly Indices` (names spread over rows 5–8, data from row 9), dates in column 0 as `YYYYMmm`, missing values as `…`, and some names suffixed with `**`.

- [ ] **Step 1: Write the test builders**

`tests/builders.py`:
```python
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
    indices_rows = [
        [r[0], None, None, None] for r in title
    ] + [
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
```

- [ ] **Step 2: Write the failing parser tests**

`tests/test_parsers.py`:
```python
import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.parsers import (
    SourceFormatError,
    month_end_index,
    parse_french_factors,
    parse_fred_csv,
    parse_pink_sheet,
    read_french_zip,
)
from tests.builders import fred_csv, french_csv_text, french_zip_bytes, pink_sheet_bytes

IDX = pd.date_range("1973-01-31", periods=4, freq="ME")


def test_month_end_index() -> None:
    periods = pd.PeriodIndex(["1973-01", "1973-02"], freq="M")
    assert list(month_end_index(periods)) == [pd.Timestamp("1973-01-31"), pd.Timestamp("1973-02-28")]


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
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_parsers.py -v`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.data.parsers`).

- [ ] **Step 4: Implement**

`src/inflation_regime/data/parsers.py`:
```python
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
            i for i, line in enumerate(lines) if line.replace(" ", "").startswith(FRENCH_HEADER_PREFIX)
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
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_parsers.py -v`
Expected: all passed.

- [ ] **Step 6: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/data/parsers.py tests/builders.py tests/test_parsers.py
git commit -m "feat: add parsers for FRED, Ken French, and World Bank Pink Sheet" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: 10-year Treasury total-return construction

**Files:**
- Create: `src/inflation_regime/data/bonds.py`, `tests/test_bonds.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `par_bond_returns(yields_pct: pd.Series, maturity_years: float = 10.0, freq: int = 2) -> pd.Series` — monthly **simple** total returns; first element NaN; raises `ValueError` on non-positive yields.

Method: at month t−1 buy a par bond (coupon = y_{t−1}); at t reprice it at y_t with remaining maturity T = maturity − 1/12 using the annuity formula with `freq` compounding periods per year: `P = (c/y)·(1 − (1+y/f)^(−fT)) + (1+y/f)^(−fT)`; return = `P − 1 + c/12`.

- [ ] **Step 1: Write the failing tests**

`tests/test_bonds.py`:
```python
import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.bonds import par_bond_returns

IDX = pd.date_range("1990-01-31", periods=2, freq="ME")


def _mod_duration(y: float, maturity: float, f: int = 2) -> float:
    return (1.0 / y) * (1.0 - (1.0 + y / f) ** (-f * maturity))


def test_first_return_is_nan() -> None:
    r = par_bond_returns(pd.Series([6.0, 6.0], index=IDX))
    assert np.isnan(r.iloc[0])


def test_unchanged_yield_earns_carry_only() -> None:
    r = par_bond_returns(pd.Series([6.0, 6.0], index=IDX))
    assert r.iloc[1] == pytest.approx(0.06 / 12, abs=1e-12)


def test_rate_shock_matches_duration_with_positive_convexity() -> None:
    r = par_bond_returns(pd.Series([6.0, 7.0], index=IDX)).iloc[1]
    linear = 0.06 / 12 - _mod_duration(0.07, 10 - 1 / 12) * 0.01
    assert linear < r < linear + 0.01  # convexity makes the true return slightly higher


def test_matches_explicit_cash_flow_repricing() -> None:
    # maturity 10 + 1/12 leaves exactly 10 years (20 semiannual coupons) after one month.
    c, y = 0.05, 0.055
    r = par_bond_returns(pd.Series([5.0, 5.5], index=IDX), maturity_years=10 + 1 / 12).iloc[1]
    price = sum((c / 2) / (1 + y / 2) ** k for k in range(1, 21)) + 1 / (1 + y / 2) ** 20
    assert r == pytest.approx(price - 1 + c / 12, abs=1e-12)


def test_nonpositive_yield_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        par_bond_returns(pd.Series([1.0, 0.0], index=IDX))
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_bonds.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/data/bonds.py`:
```python
"""Constant-maturity Treasury total returns from yields (par-bond repricing)."""

import numpy as np
import pandas as pd


def par_bond_returns(
    yields_pct: pd.Series, maturity_years: float = 10.0, freq: int = 2
) -> pd.Series:
    """Monthly simple total return of rolling a par bond bought each month at the prior yield.

    Buy a par bond at y_{t-1} (coupon = y_{t-1}); one month later reprice it at y_t with
    `maturity_years - 1/12` years remaining. Return = price change + one month of coupon.
    """
    if (yields_pct.dropna() <= 0).any():
        raise ValueError("yields must be strictly positive for par-bond repricing")
    y_prev = yields_pct.shift(1) / 100.0
    y_now = yields_pct / 100.0
    remaining = maturity_years - 1.0 / 12.0
    discount = (1.0 + y_now / freq) ** (-freq * remaining)
    price = (y_prev / y_now) * (1.0 - discount) + discount
    returns = price - 1.0 + y_prev / 12.0
    return pd.Series(np.asarray(returns, dtype=float), index=yields_pct.index, name="bond")
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_bonds.py -v`
Expected: 5 passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/data/bonds.py tests/test_bonds.py
git commit -m "feat: construct 10Y Treasury total returns via par-bond repricing" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Panel construction and validation

**Files:**
- Create: `src/inflation_regime/data/panel.py`, `tests/test_panel.py`
- Modify: `tests/builders.py` (append synthetic panel/raw builders)

**Interfaces:**
- Consumes: `verify_snapshot` (Task 3); `parse_fred_csv`, `read_french_zip`, `parse_french_factors`, `parse_pink_sheet`, `month_end_index` (Task 4); `par_bond_returns` (Task 5); `DataConfig` (Task 2).
- Produces (`inflation_regime.data.panel`):
  - `COLUMNS = ("inflation", "cash", "equity", "bond", "gold", "commodity")`
  - `RETURN_COLUMNS = ("cash", "equity", "bond", "gold", "commodity")`
  - `RISKY_ASSETS = ("equity", "bond", "gold", "commodity")`
  - `SOURCE_NAMES = ("cpi", "gs10", "french", "pink_sheet")`
  - `MIN_MONTHS = 120`
  - `class PanelValidationError(ValueError)`
  - `@dataclass(frozen=True) RawSources(cpi: pd.Series, gs10: pd.Series, french: pd.DataFrame, gold: pd.Series, commodity: pd.Series)`
  - `missing_months(index: pd.DatetimeIndex) -> list[str]`
  - `load_raw_sources(cfg: DataConfig) -> RawSources`
  - `build_panel(raw: RawSources, start: str) -> pd.DataFrame`
  - `validate_panel(panel: pd.DataFrame) -> None`
- Produces (`tests.builders`, appended): `REGIME_TRANSITION`, `LOW_MEANS`, `ELEVATED_MEANS`, `simulate_markov_chain(transition, n, rng, start=0) -> np.ndarray`, `make_synthetic_panel(n_months=480, seed=0, elevated_means=None) -> pd.DataFrame`, `make_raw_sources(n_months=216, seed=0) -> RawSources`.

- [ ] **Step 1: Append synthetic builders to `tests/builders.py`**

Add these imports at the top of `tests/builders.py` (merge with existing imports):
```python
import numpy as np

from inflation_regime.data.panel import COLUMNS, RawSources
```

Append:
```python
REGIME_TRANSITION = np.array([[0.98, 0.02], [0.04, 0.96]])

LOW_MEANS = {
    "inflation": 0.002, "cash": 0.003, "equity": 0.009,
    "bond": 0.004, "gold": 0.001, "commodity": 0.001,
}
ELEVATED_MEANS = {
    "inflation": 0.007, "cash": 0.005, "equity": 0.001,
    "bond": 0.000, "gold": 0.012, "commodity": 0.010,
}
LOW_VOLS = {
    "inflation": 0.001, "cash": 0.0005, "equity": 0.04,
    "bond": 0.02, "gold": 0.04, "commodity": 0.04,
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
    french = pd.DataFrame(
        {"Mkt-RF": np.expm1(panel["equity"]) - rf, "RF": rf}, index=panel.index
    )
    gs10 = pd.Series(7.0 + np.cumsum(rng.normal(0.0, 0.1, n_months + 1)), index=index)
    return RawSources(
        cpi=level(40.0, panel["inflation"]),
        gs10=gs10.clip(lower=1.0),
        french=french,
        gold=level(65.0, panel["gold"]),
        commodity=level(20.0, panel["commodity"]),
    )
```

- [ ] **Step 2: Write the failing panel tests**

`tests/test_panel.py`:
```python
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
        cpi=raw.cpi, gs10=raw.gs10, french=raw.french, gold=raw.gold,
        commodity=raw.commodity.iloc[:-6],
    )
    panel = build_panel(shorter, "1973-01")
    assert panel.index[-1] == shorter.commodity.index[-1]


def test_interior_gap_in_raw_source_is_rejected() -> None:
    raw = make_raw_sources()
    gap = pd.Timestamp("1980-06-30")
    gappy = RawSources(
        cpi=raw.cpi, gs10=raw.gs10, french=raw.french,
        gold=raw.gold.drop(gap), commodity=raw.commodity,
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
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_panel.py -v`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.data.panel`).

- [ ] **Step 4: Implement**

`src/inflation_regime/data/panel.py`:
```python
"""Build and validate the monthly log-return panel from raw sources."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from inflation_regime.config import DataConfig
from inflation_regime.data.bonds import par_bond_returns
from inflation_regime.data.parsers import (
    month_end_index,
    parse_french_factors,
    parse_fred_csv,
    parse_pink_sheet,
    read_french_zip,
)
from inflation_regime.data.snapshot import verify_snapshot

COLUMNS = ("inflation", "cash", "equity", "bond", "gold", "commodity")
RETURN_COLUMNS = ("cash", "equity", "bond", "gold", "commodity")
RISKY_ASSETS = ("equity", "bond", "gold", "commodity")
SOURCE_NAMES = ("cpi", "gs10", "french", "pink_sheet")
MIN_MONTHS = 120
MAX_ABS_SIMPLE_RETURN = 0.5
MAX_ABS_MONTHLY_INFLATION = 0.05


class PanelValidationError(ValueError):
    """Raised when the panel or a raw input violates integrity checks."""


@dataclass(frozen=True)
class RawSources:
    cpi: pd.Series
    gs10: pd.Series
    french: pd.DataFrame
    gold: pd.Series
    commodity: pd.Series


def missing_months(index: pd.DatetimeIndex) -> list[str]:
    actual = index.to_period("M")
    expected = pd.period_range(actual.min(), actual.max(), freq="M")
    return [str(p) for p in expected.difference(actual)]


def load_raw_sources(cfg: DataConfig) -> RawSources:
    paths = verify_snapshot(cfg.raw_dir, SOURCE_NAMES)
    pink = paths["pink_sheet"].read_bytes()
    return RawSources(
        cpi=parse_fred_csv(paths["cpi"].read_text(), "CPIAUCSL"),
        gs10=parse_fred_csv(paths["gs10"].read_text(), "GS10"),
        french=parse_french_factors(read_french_zip(paths["french"].read_bytes())),
        gold=parse_pink_sheet(pink, "Monthly Prices", cfg.gold_column),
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
        ("gs10", raw.gs10.index),
        ("french", raw.french.index),
        ("gold", raw.gold.index),
        ("commodity", raw.commodity.index),
    ):
        _require_contiguous(name, index, base_ts)
    parts = {
        "inflation": np.log(raw.cpi).diff(),
        "cash": np.log1p(raw.french["RF"]),
        "equity": np.log1p(raw.french["Mkt-RF"] + raw.french["RF"]),
        "bond": np.log1p(par_bond_returns(raw.gs10)),
        "gold": np.log(raw.gold).diff(),
        "commodity": np.log(raw.commodity).diff(),
    }
    panel = pd.concat(parts, axis=1, join="inner").dropna()
    panel = panel.loc[panel.index >= start_ts]
    validate_panel(panel)
    return panel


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
    simple = np.expm1(panel[list(RETURN_COLUMNS)])
    bad = simple.abs() > MAX_ABS_SIMPLE_RETURN
    if bad.to_numpy().any():
        col = str(bad.any().idxmax())
        when = bad[col].idxmax()
        raise PanelValidationError(
            f"implausible monthly return in '{col}' at {when:%Y-%m}: {simple.loc[when, col]:.3f}"
        )
    inflation = np.expm1(panel["inflation"]).abs()
    if (inflation > MAX_ABS_MONTHLY_INFLATION).any():
        when = inflation.idxmax()
        raise PanelValidationError(f"implausible monthly inflation at {when:%Y-%m}")
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_panel.py -v`
Expected: all passed.

- [ ] **Step 6: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/data/panel.py tests/builders.py tests/test_panel.py
git commit -m "feat: build and validate monthly log-return panel" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: CLI `fetch` and `build` commands

**Files:**
- Create: `src/inflation_regime/cli.py`, `tests/test_cli.py`
- Modify: `pyproject.toml` (add `[project.scripts]`), `tests/builders.py` (append snapshot writers)

**Interfaces:**
- Consumes: `load_config`, `Config` (Task 2); `fetch_source` (Task 3); `SOURCE_NAMES`, `load_raw_sources`, `build_panel` (Task 6); builders `fred_csv`, `french_csv_text`, `french_zip_bytes`, `pink_sheet_bytes`, `make_raw_sources`.
- Produces:
  - `inflation_regime.cli.app: typer.Typer` with commands `fetch(config: Path, refresh: bool)` and `build(config: Path)`. `build` writes `<output_dir>/panel.csv` and prints `panel: N months, YYYY-MM to YYYY-MM -> path`.
  - `tests.builders.make_config(raw_dir: Path, output_dir: Path, n_starts: int = 3) -> Config`
  - `tests.builders.write_raw_snapshot(raw_dir: Path, raw: RawSources) -> None`
  - `tests.builders.write_config_yaml(cfg: Config, path: Path) -> Path`

- [ ] **Step 1: Append snapshot/config builders to `tests/builders.py`**

Add imports at the top (merge with existing):
```python
from pathlib import Path

import yaml

from inflation_regime.config import Config
from inflation_regime.data.snapshot import fetch_source
```

Append:
```python
def make_config(raw_dir: Path, output_dir: Path, n_starts: int = 3) -> Config:
    def src(name: str, filename: str) -> dict[str, str]:
        return {"url": f"https://example.test/{name}", "filename": filename}

    return Config.model_validate(
        {
            "seed": 7,
            "output_dir": str(output_dir),
            "data": {
                "raw_dir": str(raw_dir),
                "start": "1973-01",
                "cpi": src("cpi", "cpi.csv"),
                "gs10": src("gs10", "gs10.csv"),
                "french": src("french", "french_factors.zip"),
                "pink_sheet": src("pink_sheet", "pink_sheet_monthly.xlsx"),
            },
            "regimes": {"k_regimes": 2, "n_starts": n_starts},
        }
    )


def write_raw_snapshot(raw_dir: Path, raw: RawSources) -> None:
    """Write raw files in their real formats through fetch_source so a manifest exists."""
    payloads = {
        "https://example.test/cpi": fred_csv("CPIAUCSL", raw.cpi).encode(),
        "https://example.test/gs10": fred_csv("GS10", raw.gs10).encode(),
        "https://example.test/french": french_zip_bytes(
            french_csv_text(raw.french["Mkt-RF"] * 100, raw.french["RF"] * 100)
        ),
        "https://example.test/pink_sheet": pink_sheet_bytes(raw.gold, raw.commodity),
    }
    filenames = {
        "cpi": "cpi.csv",
        "gs10": "gs10.csv",
        "french": "french_factors.zip",
        "pink_sheet": "pink_sheet_monthly.xlsx",
    }
    for name, filename in filenames.items():
        url = f"https://example.test/{name}"
        fetch_source(name, url, filename, raw_dir, fetcher=lambda u: payloads[u])


def write_config_yaml(cfg: Config, path: Path) -> Path:
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return path
```

Note: `french_csv_text` writes percent to 2 decimals (the real file's precision), so values read back from the snapshot differ slightly from the in-memory `make_raw_sources` values. Tests that go through files must not assert exact equality with in-memory values.

- [ ] **Step 2: Write the failing CLI tests**

`tests/test_cli.py`:
```python
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import load_config
from inflation_regime.data.panel import COLUMNS, build_panel, load_raw_sources
from tests.builders import make_config, make_raw_sources, write_config_yaml, write_raw_snapshot

runner = CliRunner()


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    return write_config_yaml(cfg, tmp_path / "config.yaml")


def test_build_writes_panel_and_reports_range(config_path: Path) -> None:
    result = runner.invoke(app, ["build", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "1973-01 to 1990-12" in result.output
    panel = pd.read_csv(config_path.parent / "out" / "panel.csv", index_col=0)
    assert tuple(panel.columns) == COLUMNS


def test_build_fails_cleanly_without_snapshot(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "empty_raw", tmp_path / "out")
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = runner.invoke(app, ["build", "--config", str(path)])
    assert result.exit_code != 0
    assert "inflation-regime fetch" in str(result.exception)


@pytest.mark.network
def test_live_fetch_and_build(tmp_path: Path) -> None:
    base = load_config(Path("configs/base.yaml"))
    cfg = base.model_copy(
        update={"data": base.data.model_copy(update={"raw_dir": tmp_path / "raw"})}
    )
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = runner.invoke(app, ["fetch", "--config", str(path)])
    assert result.exit_code == 0, result.output
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    assert panel.index[0] == pd.Timestamp("1973-01-31")
    assert len(panel) > 600
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.cli`).

- [ ] **Step 4: Implement the CLI and register the entry point**

`src/inflation_regime/cli.py`:
```python
"""Command-line entry point: `inflation-regime fetch|build|run`."""

from pathlib import Path
from typing import Annotated

import typer

from inflation_regime.config import load_config
from inflation_regime.data.panel import SOURCE_NAMES, build_panel, load_raw_sources
from inflation_regime.data.snapshot import fetch_source

app = typer.Typer(no_args_is_help=True, add_completion=False)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config.")]
DEFAULT_CONFIG = Path("configs/base.yaml")


@app.command()
def fetch(
    config: ConfigOption = DEFAULT_CONFIG,
    refresh: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download raw sources into the snapshot directory."""
    cfg = load_config(config)
    for name in SOURCE_NAMES:
        source = getattr(cfg.data, name)
        entry = fetch_source(name, source.url, source.filename, cfg.data.raw_dir, refresh=refresh)
        typer.echo(f"{name}: {entry.filename} sha256={entry.sha256[:12]} fetched={entry.fetched_at}")


@app.command()
def build(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Build and validate the monthly panel from the snapshot; write it to output_dir."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.output_dir / "panel.csv"
    panel.to_csv(out)
    typer.echo(
        f"panel: {len(panel)} months, {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} -> {out}"
    )
```

Add to `pyproject.toml` after the `[project]` table:
```toml
[project.scripts]
inflation-regime = "inflation_regime.cli:app"
```

Run: `uv sync`

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 2 passed, 1 deselected (network).

- [ ] **Step 6: Run the live smoke test once and capture the real snapshot**

Run: `uv run pytest -m network tests/test_cli.py -v`
Expected: PASS. If a source URL has moved (the World Bank URL contains a dated path segment), update `configs/base.yaml` with the current URL from https://www.worldbank.org/en/research/commodity-markets and re-run.

Then create the committed snapshot:
Run: `uv run inflation-regime fetch && uv run inflation-regime build`
Expected: four `name: file sha256=...` lines, then `panel: N months, 1973-01 to YYYY-MM -> outputs/panel.csv`. Note the end month (likely limited by the Pink Sheet).

- [ ] **Step 7: Lint/type-check and commit (including the snapshot)**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/cli.py pyproject.toml uv.lock tests/builders.py tests/test_cli.py data/raw
git commit -m "feat: add fetch/build CLI and commit raw data snapshot" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Markov-switching inflation regime model

**Files:**
- Create: `src/inflation_regime/regimes/__init__.py`, `src/inflation_regime/regimes/markov.py`, `tests/test_markov.py`

**Interfaces:**
- Consumes: builders `simulate_markov_chain` (tests only).
- Produces (`inflation_regime.regimes.markov`):
  - `REGIME_LABELS: dict[int, tuple[str, ...]] = {2: ("low", "elevated"), 3: ("low", "moderate", "high")}`
  - `class RegimeIdentificationWarning(UserWarning)`
  - `@dataclass(frozen=True) RegimeFit(labels, smoothed: pd.DataFrame, filtered: pd.DataFrame, transition: np.ndarray, means: np.ndarray, variances: np.ndarray, llf: float, aic: float, bic: float, raw_params: pd.Series, raw_cov: pd.DataFrame, state_order: tuple[int, ...])` with `expected_durations -> np.ndarray` (property) and `current_probabilities() -> np.ndarray`.
    - `transition[i, j] = P(s_{t+1} = j | s_t = i)` (row-stochastic), ordered by `labels`.
    - `smoothed`/`filtered` columns are `labels`; regimes ordered by ascending mean.
    - `state_order[k]` is the statsmodels regime index of our regime k (needed by Plan 2 to map `raw_cov`).
  - `annualized_inflation_pct(log_inflation: pd.Series) -> pd.Series` (= 1200 × monthly log inflation)
  - `fit_markov_switching(inflation_pct: pd.Series, k_regimes: int = 2, n_starts: int = 20, seed: int = 0) -> RegimeFit`

statsmodels facts (verified with 0.14.6): `MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)` has `param_names == ['p[0->0]', 'p[1->0]', 'const[0]', 'const[1]', 'sigma2[0]', 'sigma2[1]']` where `p[j->i] = P(s_t=i | s_{t-1}=j)`; `res.regime_transition` has shape `(k, k, 1)` with `[i, j] = P(s_t=i | s_{t-1}=j)` (column-stochastic — transpose it); `res.smoothed_marginal_probabilities` / `res.filtered_marginal_probabilities` are DataFrames with integer columns.

- [ ] **Step 1: Write the failing tests**

`tests/test_markov.py`:
```python
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from inflation_regime.regimes.markov import (
    RegimeFit,
    annualized_inflation_pct,
    fit_markov_switching,
)
from tests.builders import simulate_markov_chain

TRUE_P = np.array([[0.98, 0.02], [0.04, 0.96]])
TRUE_MEANS = np.array([2.0, 8.0])
TRUE_SDS = np.array([1.0, 3.0])


def _synthetic(n: int, seed: int, start: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(TRUE_P, n, rng, start=start)
    y = TRUE_MEANS[s] + TRUE_SDS[s] * rng.standard_normal(n)
    return pd.Series(y, index=pd.date_range("1900-01-31", periods=n, freq="ME"))


@pytest.fixture(scope="module")
def big_fit() -> RegimeFit:
    return fit_markov_switching(_synthetic(3000, seed=1), n_starts=5, seed=0)


def _se(fit: RegimeFit, name: str) -> float:
    return float(np.sqrt(fit.raw_cov.loc[name, name]))


def test_recovers_means_and_variances_within_4_se(big_fit: RegimeFit) -> None:
    for k in range(2):
        s = big_fit.state_order[k]
        assert abs(big_fit.means[k] - TRUE_MEANS[k]) < 4 * _se(big_fit, f"const[{s}]")
        assert abs(big_fit.variances[k] - TRUE_SDS[k] ** 2) < 4 * _se(big_fit, f"sigma2[{s}]")


def test_recovers_transition_within_4_se(big_fit: RegimeFit) -> None:
    for k in range(2):
        s = big_fit.state_order[k]
        se = _se(big_fit, f"p[{s}->0]")  # for k=2, P(stay in s) shares the SE of p[s->0]
        assert abs(big_fit.transition[k, k] - TRUE_P[k, k]) < 4 * se


def test_transition_is_row_stochastic(big_fit: RegimeFit) -> None:
    np.testing.assert_allclose(big_fit.transition.sum(axis=1), 1.0, atol=1e-10)


def test_probabilities_are_valid(big_fit: RegimeFit) -> None:
    for probs in (big_fit.smoothed, big_fit.filtered):
        assert list(probs.columns) == ["low", "elevated"]
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(big_fit.current_probabilities(), big_fit.filtered.iloc[-1])


def test_regimes_ordered_by_mean_even_if_series_starts_elevated() -> None:
    fit = fit_markov_switching(_synthetic(1200, seed=3, start=1), n_starts=3, seed=0)
    assert fit.means[0] < fit.means[1]
    assert fit.labels == ("low", "elevated")


def test_expected_durations(big_fit: RegimeFit) -> None:
    np.testing.assert_allclose(
        big_fit.expected_durations, 1.0 / (1.0 - np.diag(big_fit.transition))
    )


def test_deterministic_given_seed() -> None:
    y = _synthetic(600, seed=5)
    a = fit_markov_switching(y, n_starts=3, seed=11)
    b = fit_markov_switching(y, n_starts=3, seed=11)
    assert a.llf == b.llf
    np.testing.assert_array_equal(a.means, b.means)


def test_failed_starts_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    original = MarkovRegression.fit
    calls = {"n": 0}

    def flaky(self: MarkovRegression, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MarkovRegression, "fit", flaky)
    fit = fit_markov_switching(_synthetic(600, seed=5), n_starts=3, seed=0)
    assert np.isfinite(fit.llf)


def test_all_starts_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(self: MarkovRegression, *args: object, **kwargs: object) -> object:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(MarkovRegression, "fit", broken)
    with pytest.raises(RuntimeError, match="all 3 starts"):
        fit_markov_switching(_synthetic(300, seed=5), n_starts=3, seed=0)


def test_annualized_inflation_pct() -> None:
    s = pd.Series([0.0025])
    assert annualized_inflation_pct(s).iloc[0] == pytest.approx(3.0)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_markov.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/regimes/__init__.py`:
```python
"""Inflation regime identification and regime-conditional moments."""
```

`src/inflation_regime/regimes/markov.py`:
```python
"""Markov-switching model of monthly inflation with switching mean and variance."""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

REGIME_LABELS: dict[int, tuple[str, ...]] = {
    2: ("low", "elevated"),
    3: ("low", "moderate", "high"),
}
# Fits within this log-likelihood of the best whose sorted means differ by more than this
# many percentage points indicate a poorly identified model.
_LLF_TIE = 1.0
_MEAN_DISAGREEMENT_PCT = 0.5


class RegimeIdentificationWarning(UserWarning):
    """Near-optimal fits disagree materially about the regime means."""


@dataclass(frozen=True)
class RegimeFit:
    labels: tuple[str, ...]
    smoothed: pd.DataFrame
    filtered: pd.DataFrame
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    llf: float
    aic: float
    bic: float
    raw_params: pd.Series
    raw_cov: pd.DataFrame
    state_order: tuple[int, ...]

    @property
    def expected_durations(self) -> np.ndarray:
        return np.asarray(1.0 / (1.0 - np.diag(self.transition)))

    def current_probabilities(self) -> np.ndarray:
        return self.filtered.iloc[-1].to_numpy(dtype=float)


def annualized_inflation_pct(log_inflation: pd.Series) -> pd.Series:
    return 1200.0 * log_inflation


def _random_start(
    param_names: list[str], y: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    transition = np.empty((k, k))
    for i in range(k):
        stay = rng.uniform(0.80, 0.99)
        transition[i] = np.insert(rng.dirichlet(np.ones(k - 1)) * (1.0 - stay), i, stay)
    candidates = np.quantile(y, np.linspace(0.05, 0.95, 19))
    consts = np.sort(rng.choice(candidates, size=k, replace=False))
    variance = float(np.var(y))
    values: dict[str, float] = {}
    for name in param_names:
        if name.startswith("p["):
            j, i = (int(x) for x in name[2:-1].split("->"))
            values[name] = float(transition[j, i])
        elif name.startswith("const["):
            values[name] = float(consts[int(name[6:-1])])
        elif name.startswith("sigma2["):
            values[name] = variance * rng.uniform(0.1, 1.5)
        else:
            raise ValueError(f"unexpected Markov-switching parameter {name!r}")
    return np.array([values[n] for n in param_names])


def _sorted_means(res: Any, k: int) -> np.ndarray:
    params = pd.Series(np.asarray(res.params), index=res.model.param_names)
    return np.sort([params[f"const[{i}]"] for i in range(k)])


def _check_identification(results: list[Any], k: int) -> None:
    best = results[0]
    best_means = _sorted_means(best, k)
    for other in results[1:]:
        if best.llf - other.llf >= _LLF_TIE:
            break
        gap = np.max(np.abs(_sorted_means(other, k) - best_means))
        if gap > _MEAN_DISAGREEMENT_PCT:
            warnings.warn(
                f"near-optimal Markov-switching fits disagree on regime means by {gap:.2f} pp",
                RegimeIdentificationWarning,
                stacklevel=3,
            )
            return


def _to_regime_fit(res: Any, k: int) -> RegimeFit:
    names = list(res.model.param_names)
    params = pd.Series(np.asarray(res.params), index=names)
    consts = np.array([params[f"const[{i}]"] for i in range(k)])
    order = [int(i) for i in np.argsort(consts)]
    labels = REGIME_LABELS[k]
    column_stochastic = np.asarray(res.regime_transition)[:, :, 0]
    transition = column_stochastic.T[np.ix_(order, order)]

    def reorder(probs: pd.DataFrame) -> pd.DataFrame:
        values = np.asarray(probs)[:, order]
        return pd.DataFrame(values, index=probs.index, columns=list(labels))

    return RegimeFit(
        labels=labels,
        smoothed=reorder(res.smoothed_marginal_probabilities),
        filtered=reorder(res.filtered_marginal_probabilities),
        transition=transition,
        means=consts[order],
        variances=np.array([params[f"sigma2[{i}]"] for i in order]),
        llf=float(res.llf),
        aic=float(res.aic),
        bic=float(res.bic),
        raw_params=params,
        raw_cov=pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names),
        state_order=tuple(order),
    )


def fit_markov_switching(
    inflation_pct: pd.Series, k_regimes: int = 2, n_starts: int = 20, seed: int = 0
) -> RegimeFit:
    """Fit from multiple starting points and keep the maximum-likelihood solution."""
    if k_regimes not in REGIME_LABELS:
        raise ValueError(f"k_regimes must be one of {sorted(REGIME_LABELS)}")
    y = inflation_pct.astype(float)
    model = MarkovRegression(y, k_regimes=k_regimes, trend="c", switching_variance=True)
    rng = np.random.default_rng(seed)
    names = list(model.param_names)
    starts = [np.asarray(model.start_params)] + [
        _random_start(names, y.to_numpy(), k_regimes, rng) for _ in range(n_starts - 1)
    ]
    results: list[Any] = []
    for start in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.fit(start_params=start, disp=False, maxiter=1000)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.isfinite(res.llf):
            results.append(res)
    if not results:
        raise RuntimeError(f"Markov-switching fit failed for all {n_starts} starts")
    results.sort(key=lambda r: float(r.llf), reverse=True)
    _check_identification(results, k_regimes)
    return _to_regime_fit(results[0], k_regimes)
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_markov.py -v`
Expected: all passed. If `test_recovers_transition_within_4_se` fails, print `big_fit.raw_cov` and confirm the SE name mapping before changing tolerances — do not loosen the 4-SE bound.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/regimes tests/test_markov.py
git commit -m "feat: add multi-start Markov-switching inflation regime model" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Threshold regime definitions

**Files:**
- Create: `src/inflation_regime/regimes/thresholds.py`, `tests/test_thresholds.py`

**Interfaces:**
- Consumes: `REGIME_LABELS` (Task 8).
- Produces (`inflation_regime.regimes.thresholds`):
  - `yoy_inflation_pct(log_inflation: pd.Series) -> pd.Series` (100·(exp(12-month log sum) − 1); first 11 months dropped)
  - `absolute_regime(yoy_pct: pd.Series, threshold: float = 4.0) -> pd.Series` (int: 1 = elevated, 0 = low)
  - `relative_regime(yoy_pct: pd.Series, window_years: int = 10, margin: float = 0.0) -> pd.Series` (elevated if yoy > mean of the **previous** `window_years*12` yoy values + margin; warm-up dropped)
  - `labels_to_probabilities(labels: pd.Series, k: int = 2) -> pd.DataFrame` (one-hot, columns = `REGIME_LABELS[k]`)
  - `count_transition_matrix(labels: pd.Series, k: int = 2, prior: float = 0.0) -> np.ndarray` (row-stochastic; `ValueError` if a state is never left)

- [ ] **Step 1: Write the failing tests**

`tests/test_thresholds.py`:
```python
import numpy as np
import pandas as pd
import pytest

from inflation_regime.regimes.thresholds import (
    absolute_regime,
    count_transition_matrix,
    labels_to_probabilities,
    relative_regime,
    yoy_inflation_pct,
)


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1973-01-31", periods=n, freq="ME")


def test_yoy_inflation_pct() -> None:
    s = pd.Series(np.full(24, 0.0025), index=_idx(24))
    yoy = yoy_inflation_pct(s)
    assert len(yoy) == 13
    assert yoy.iloc[0] == pytest.approx(100 * (np.exp(0.03) - 1))


def test_absolute_regime() -> None:
    yoy = pd.Series([2.0, 4.0, 4.1, 9.0], index=_idx(4))
    assert absolute_regime(yoy, threshold=4.0).tolist() == [0, 0, 1, 1]


def test_relative_regime_uses_only_past_values() -> None:
    yoy = pd.Series([2.0] * 24 + [3.0, 1.0], index=_idx(26))
    labels = relative_regime(yoy, window_years=2)
    assert labels.index[0] == yoy.index[24]
    assert labels.tolist() == [1, 0]
    # Look-ahead guard: changing the future leaves earlier labels untouched.
    future_changed = yoy.copy()
    future_changed.iloc[25] = 50.0
    assert relative_regime(future_changed, window_years=2).iloc[0] == 1


def test_relative_regime_margin() -> None:
    yoy = pd.Series([2.0] * 12 + [2.4], index=_idx(13))
    assert relative_regime(yoy, window_years=1, margin=0.5).tolist() == [0]
    assert relative_regime(yoy, window_years=1, margin=0.3).tolist() == [1]


def test_labels_to_probabilities() -> None:
    labels = pd.Series([0, 1, 1], index=_idx(3))
    probs = labels_to_probabilities(labels)
    assert list(probs.columns) == ["low", "elevated"]
    assert probs.to_numpy().tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]


def test_count_transition_matrix() -> None:
    labels = pd.Series([0, 0, 1, 1, 1, 0], index=_idx(6))
    np.testing.assert_allclose(
        count_transition_matrix(labels), [[0.5, 0.5], [1 / 3, 2 / 3]]
    )
    np.testing.assert_allclose(
        count_transition_matrix(labels, prior=1.0), [[0.5, 0.5], [2 / 5, 3 / 5]]
    )


def test_count_transition_matrix_never_left_state() -> None:
    with pytest.raises(ValueError, match="elevated"):
        count_transition_matrix(pd.Series([0, 0, 0, 1], index=_idx(4)))
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_thresholds.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/regimes/thresholds.py`:
```python
"""Threshold-based regime definitions used as robustness checks against the MS model."""

import numpy as np
import pandas as pd

from inflation_regime.regimes.markov import REGIME_LABELS


def yoy_inflation_pct(log_inflation: pd.Series) -> pd.Series:
    return (100.0 * np.expm1(log_inflation.rolling(12).sum())).dropna()


def absolute_regime(yoy_pct: pd.Series, threshold: float = 4.0) -> pd.Series:
    return (yoy_pct > threshold).astype(int)


def relative_regime(yoy_pct: pd.Series, window_years: int = 10, margin: float = 0.0) -> pd.Series:
    """Elevated when YoY inflation exceeds its trailing mean (excluding the current month)."""
    baseline = yoy_pct.rolling(window_years * 12).mean().shift(1)
    valid = baseline.notna()
    return (yoy_pct[valid] > baseline[valid] + margin).astype(int)


def labels_to_probabilities(labels: pd.Series, k: int = 2) -> pd.DataFrame:
    names = REGIME_LABELS[k]
    one_hot = np.eye(k)[labels.to_numpy(dtype=int)]
    return pd.DataFrame(one_hot, index=labels.index, columns=list(names))


def count_transition_matrix(labels: pd.Series, k: int = 2, prior: float = 0.0) -> np.ndarray:
    """Row-stochastic transition matrix from consecutive-label counts plus a uniform prior."""
    states = labels.to_numpy(dtype=int)
    counts = np.zeros((k, k))
    np.add.at(counts, (states[:-1], states[1:]), 1.0)
    counts += prior
    totals = counts.sum(axis=1)
    for i, total in enumerate(totals):
        if total == 0:
            raise ValueError(f"regime '{REGIME_LABELS[k][i]}' is never left; cannot estimate row")
    return np.asarray(counts / totals[:, None])
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_thresholds.py -v`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/regimes/thresholds.py tests/test_thresholds.py
git commit -m "feat: add absolute and relative threshold regime definitions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Regime-weighted moments with Ledoit-Wolf shrinkage

**Files:**
- Create: `src/inflation_regime/regimes/moments.py`, `tests/test_moments.py`

**Interfaces:**
- Consumes: `COLUMNS` (Task 6) in tests; builders `make_synthetic_panel`.
- Produces (`inflation_regime.regimes.moments`):
  - `MIN_OBS_PER_VARIABLE = 3`
  - `class ThinRegimeError(ValueError)`
  - `@dataclass(frozen=True) RegimeMoments(labels: tuple[str, ...], columns: tuple[str, ...], log_mean: np.ndarray (k, n), log_cov: np.ndarray (k, n, n), effective_n: np.ndarray (k,))` with `for_regime(label: str) -> tuple[np.ndarray, np.ndarray]`
  - `effective_sample_size(weights: np.ndarray) -> float` (Kish: (Σw)²/Σw²)
  - `weighted_mean_cov(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]`
  - `weighted_ledoit_wolf(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]`
  - `regime_moments(panel: pd.DataFrame, probs: pd.DataFrame, shrink: bool = True) -> RegimeMoments`
  - `unconditional_moments(panel: pd.DataFrame, shrink: bool = True) -> RegimeMoments` (single label `"all"`)
  - `simple_excess_moments(log_mean: np.ndarray, log_cov: np.ndarray, columns: Sequence[str], assets: Sequence[str], cash: str = "cash") -> tuple[np.ndarray, np.ndarray]`

Method notes:
- Weighted Ledoit-Wolf (2004) generalizes `1/n` to normalized weights `w`: `S = Σ wₜ zₜzₜᵀ`, `m = tr(S)/p`, `d² = ‖S − mI‖²_F`, `b² = min(Σ wₜ² ‖zₜzₜᵀ − S‖²_F, d²)`, `Σ̂ = (b²/d²)·mI + (1 − b²/d²)·S`. With equal weights it equals `sklearn.covariance.ledoit_wolf` exactly (verified).
- It is applied to **standardized** data and rescaled (`D Σ̂_z D`), i.e. it shrinks correlations toward zero without dragging tiny-variance series (inflation, cash) toward equity-sized variances.
- Simple-return moments use the lognormal identities `E[G] = exp(μ + σ²/2)`, `Cov(Gᵢ,Gⱼ) = E[Gᵢ]E[Gⱼ](exp(Σᵢⱼ) − 1)`; excess returns are the linear map `Rᵢ − R_cash`.

- [ ] **Step 1: Write the failing tests**

`tests/test_moments.py`:
```python
import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf

from inflation_regime.regimes.moments import (
    ThinRegimeError,
    effective_sample_size,
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
    weighted_ledoit_wolf,
    weighted_mean_cov,
)
from tests.builders import make_synthetic_panel


def _data(n: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 4)) @ np.array(
        [[1.0, 0.3, 0.0, 0.0], [0.0, 2.0, 0.5, 0.0], [0.0, 0.0, 3.0, 0.2], [0.0, 0.0, 0.0, 0.5]]
    )


def test_effective_sample_size() -> None:
    assert effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    assert effective_sample_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_weighted_ledoit_wolf_equal_weights_matches_sklearn_on_standardized_data() -> None:
    X = _data()
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / sd
    expected = ledoit_wolf(Z)[0] * np.outer(sd, sd)
    mean, cov = weighted_ledoit_wolf(X, np.ones(len(X)))
    np.testing.assert_allclose(mean, X.mean(axis=0))
    np.testing.assert_allclose(cov, expected, atol=1e-12)


def test_weighted_ledoit_wolf_preserves_variances_and_shrinks_correlations() -> None:
    X = _data()
    _, raw = weighted_mean_cov(X, np.ones(len(X)))
    _, shrunk = weighted_ledoit_wolf(X, np.ones(len(X)))
    np.testing.assert_allclose(np.diag(shrunk), np.diag(raw), rtol=1e-12)
    raw_corr = raw / np.sqrt(np.outer(np.diag(raw), np.diag(raw)))
    shrunk_corr = shrunk / np.sqrt(np.outer(np.diag(shrunk), np.diag(shrunk)))
    off = ~np.eye(4, dtype=bool)
    assert np.all(np.abs(shrunk_corr[off]) <= np.abs(raw_corr[off]) + 1e-12)
    assert np.all(np.linalg.eigvalsh(shrunk) > 0)


def test_zero_weight_rows_are_ignored() -> None:
    X = _data()
    w = np.ones(len(X))
    w[:50] = 0.0
    mean_a, cov_a = weighted_ledoit_wolf(X, w)
    mean_b, cov_b = weighted_ledoit_wolf(X[50:], np.ones(len(X) - 50))
    np.testing.assert_allclose(mean_a, mean_b)
    np.testing.assert_allclose(cov_a, cov_b, atol=1e-12)


def test_regime_moments_with_hard_labels_equal_subset_moments() -> None:
    panel = make_synthetic_panel(400)
    elevated = panel["inflation"] > panel["inflation"].median()
    probs = pd.DataFrame(
        {"low": (~elevated).astype(float), "elevated": elevated.astype(float)}
    )
    m = regime_moments(panel, probs, shrink=False)
    subset = panel[elevated].to_numpy()
    mean, cov = m.for_regime("elevated")
    np.testing.assert_allclose(mean, subset.mean(axis=0))
    np.testing.assert_allclose(cov, np.cov(subset, rowvar=False, ddof=0))
    assert m.effective_n[1] == pytest.approx(elevated.sum())
    assert m.columns == tuple(panel.columns)


def test_thin_regime_raises_with_name() -> None:
    panel = make_synthetic_panel(400)
    w = np.zeros(len(panel))
    w[:10] = 1.0
    probs = pd.DataFrame({"low": 1.0 - w, "elevated": w}, index=panel.index)
    with pytest.raises(ThinRegimeError, match=r"elevated.*10\.0"):
        regime_moments(panel, probs)


def test_unconditional_moments_label() -> None:
    m = unconditional_moments(make_synthetic_panel(240))
    assert m.labels == ("all",)
    assert m.log_cov.shape == (1, 6, 6)


def test_simple_excess_moments_match_monte_carlo() -> None:
    columns = ("cash", "equity", "gold")
    mu = np.array([0.003, 0.008, 0.004])
    cov = np.array([[1e-6, 0.0, 0.0], [0.0, 0.0020, 0.0004], [0.0, 0.0004, 0.0016]])
    rng = np.random.default_rng(0)
    draws = np.expm1(rng.multivariate_normal(mu, cov, size=2_000_000))
    excess = draws[:, 1:] - draws[:, [0]]
    mean, ex_cov = simple_excess_moments(mu, cov, columns, ["equity", "gold"])
    se_mean = excess.std(axis=0) / np.sqrt(len(excess))
    assert np.all(np.abs(mean - excess.mean(axis=0)) < 4 * se_mean)
    np.testing.assert_allclose(ex_cov, np.cov(excess, rowvar=False), rtol=0.01)


def test_simple_excess_moments_zero_variance() -> None:
    columns = ("cash", "equity")
    mean, cov = simple_excess_moments(
        np.array([0.01, 0.02]), np.zeros((2, 2)), columns, ["equity"]
    )
    assert mean[0] == pytest.approx(np.expm1(0.02) - np.expm1(0.01))
    assert cov[0, 0] == pytest.approx(0.0)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_moments.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/regimes/moments.py`:
```python
"""Probability-weighted regime moments, Ledoit-Wolf shrinkage, and log→simple conversion."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_OBS_PER_VARIABLE = 3


class ThinRegimeError(ValueError):
    """A regime has too few effective observations to estimate its covariance."""


@dataclass(frozen=True)
class RegimeMoments:
    labels: tuple[str, ...]
    columns: tuple[str, ...]
    log_mean: np.ndarray
    log_cov: np.ndarray
    effective_n: np.ndarray

    def for_regime(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        k = self.labels.index(label)
        return self.log_mean[k], self.log_cov[k]


def effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / np.sum(w**2))


def _normalized(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    w = np.asarray(weights, dtype=float)
    if X.ndim != 2 or w.shape != (X.shape[0],):
        raise ValueError("X must be (n, p) and weights must be (n,)")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return X, w / w.sum()


def weighted_mean_cov(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X, w = _normalized(X, weights)
    mean = w @ X
    centered = X - mean
    return mean, (centered * w[:, None]).T @ centered


def _ledoit_wolf_core(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    S = (Z * w[:, None]).T @ Z
    p = S.shape[0]
    target_scale = np.trace(S) / p
    d2 = float(np.sum((S - target_scale * np.eye(p)) ** 2))
    if d2 == 0.0:
        return S
    deviations = np.einsum("ti,tj->tij", Z, Z) - S
    b2 = min(float(np.sum(w**2 * np.sum(deviations**2, axis=(1, 2)))), d2)
    shrinkage = b2 / d2
    return np.asarray(shrinkage * target_scale * np.eye(p) + (1.0 - shrinkage) * S)


def weighted_ledoit_wolf(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and Ledoit-Wolf covariance, shrinking correlations (standardized data)."""
    X, w = _normalized(X, weights)
    mean = w @ X
    centered = X - mean
    sd = np.sqrt(w @ centered**2)
    if np.any(sd == 0):
        raise ValueError("cannot shrink a covariance with a zero-variance column")
    shrunk = _ledoit_wolf_core(centered / sd, w)
    return mean, shrunk * np.outer(sd, sd)


def regime_moments(panel: pd.DataFrame, probs: pd.DataFrame, shrink: bool = True) -> RegimeMoments:
    common = panel.index.intersection(probs.index)
    if len(common) == 0:
        raise ValueError("panel and regime probabilities share no dates")
    X = panel.loc[common].to_numpy(dtype=float)
    n_vars = X.shape[1]
    means, covs, n_effs = [], [], []
    for label in probs.columns:
        w = probs.loc[common, label].to_numpy(dtype=float)
        n_eff = effective_sample_size(w) if w.sum() > 0 else 0.0
        if n_eff < MIN_OBS_PER_VARIABLE * n_vars:
            raise ThinRegimeError(
                f"regime '{label}' has {n_eff:.1f} effective months; "
                f"need at least {MIN_OBS_PER_VARIABLE * n_vars}"
            )
        mean, cov = weighted_ledoit_wolf(X, w) if shrink else weighted_mean_cov(X, w)
        means.append(mean)
        covs.append(cov)
        n_effs.append(n_eff)
    return RegimeMoments(
        labels=tuple(str(c) for c in probs.columns),
        columns=tuple(str(c) for c in panel.columns),
        log_mean=np.array(means),
        log_cov=np.array(covs),
        effective_n=np.array(n_effs),
    )


def unconditional_moments(panel: pd.DataFrame, shrink: bool = True) -> RegimeMoments:
    probs = pd.DataFrame({"all": np.ones(len(panel))}, index=panel.index)
    return regime_moments(panel, probs, shrink=shrink)


def simple_excess_moments(
    log_mean: np.ndarray,
    log_cov: np.ndarray,
    columns: Sequence[str],
    assets: Sequence[str],
    cash: str = "cash",
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of simple returns in excess of cash, assuming joint lognormality."""
    gross_mean = np.exp(log_mean + np.diag(log_cov) / 2.0)
    simple_cov = np.outer(gross_mean, gross_mean) * np.expm1(log_cov)
    cols = list(columns)
    A = np.zeros((len(assets), len(cols)))
    for row, asset in enumerate(assets):
        A[row, cols.index(asset)] = 1.0
    A[:, cols.index(cash)] -= 1.0
    return A @ (gross_mean - 1.0), A @ simple_cov @ A.T
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_moments.py -v`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/regimes/moments.py tests/test_moments.py
git commit -m "feat: add probability-weighted regime moments with Ledoit-Wolf shrinkage" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Long-only max-Sharpe optimizer

**Files:**
- Create: `src/inflation_regime/optimize/__init__.py`, `src/inflation_regime/optimize/tangency.py`, `tests/test_tangency.py`

**Interfaces:**
- Consumes: nothing.
- Produces (`inflation_regime.optimize.tangency`):
  - `class InfeasibleTangencyError(ValueError)`
  - `max_sharpe_weights(mu_excess: np.ndarray, cov: np.ndarray, max_weight: float | None = None) -> np.ndarray` (non-negative, sums to 1)
  - `sharpe_ratio(weights: np.ndarray, mu_excess: np.ndarray, cov: np.ndarray) -> float` (per-period, not annualized)

Method: minimize `yᵀΣy` s.t. `μᵀy = 1`, `y ≥ 0` (and `y ≤ max_weight·Σy` if capped); `w = y/Σy`. This convex program's optimum is the global long-only max-Sharpe portfolio. Infeasible exactly when no asset has positive expected excess return.

- [ ] **Step 1: Write the failing tests**

`tests/test_tangency.py`:
```python
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from inflation_regime.optimize.tangency import (
    InfeasibleTangencyError,
    max_sharpe_weights,
    sharpe_ratio,
)

MU = np.array([0.006, 0.003, 0.004])
COV = np.array([[0.0020, 0.0002, 0.0001], [0.0002, 0.0004, 0.0000], [0.0001, 0.0000, 0.0016]])


def test_matches_closed_form_when_interior() -> None:
    raw = np.linalg.solve(COV, MU)
    assert np.all(raw > 0)
    np.testing.assert_allclose(max_sharpe_weights(MU, COV), raw / raw.sum(), atol=1e-6)


def test_negative_asset_gets_zero_weight() -> None:
    mu = np.array([0.006, -0.002])
    cov = np.diag([0.002, 0.001])
    np.testing.assert_allclose(max_sharpe_weights(mu, cov), [1.0, 0.0], atol=1e-6)


def test_infeasible_when_no_positive_excess_return() -> None:
    with pytest.raises(InfeasibleTangencyError):
        max_sharpe_weights(np.array([-0.001, 0.0]), np.diag([0.001, 0.001]))


def test_max_weight_cap_respected() -> None:
    w = max_sharpe_weights(MU, COV, max_weight=0.4)
    assert w.max() <= 0.4 + 1e-6
    assert w.sum() == pytest.approx(1.0)


def test_scale_invariance() -> None:
    np.testing.assert_allclose(
        max_sharpe_weights(MU * 12, COV * 144), max_sharpe_weights(MU, COV), atol=1e-6
    )


def test_sharpe_ratio() -> None:
    w = np.array([1.0, 0.0, 0.0])
    assert sharpe_ratio(w, MU, COV) == pytest.approx(0.006 / np.sqrt(0.002))


@st.composite
def problems(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(min_value=2, max_value=5))
    floats = st.floats(min_value=-0.05, max_value=0.05, allow_nan=False)
    A = draw(arrays(np.float64, (n, n), elements=floats))
    cov = A @ A.T + 1e-4 * np.eye(n)
    mu = draw(arrays(np.float64, (n,), elements=st.floats(min_value=-0.01, max_value=0.02)))
    mu[draw(st.integers(min_value=0, max_value=n - 1))] = draw(
        st.floats(min_value=1e-3, max_value=0.02)
    )
    return mu, cov


@settings(max_examples=50, deadline=None)
@given(problems())
def test_weights_valid_and_beat_simple_portfolios(problem: tuple[np.ndarray, np.ndarray]) -> None:
    mu, cov = problem
    w = max_sharpe_weights(mu, cov)
    assert np.all(w >= -1e-8)
    assert w.sum() == pytest.approx(1.0)
    best = sharpe_ratio(w, mu, cov)
    n = len(mu)
    # 1e-5 slack covers interior-point solver tolerance; true optimality violations are far larger.
    assert best >= sharpe_ratio(np.full(n, 1.0 / n), mu, cov) - 1e-5
    for i in np.flatnonzero(mu > 0):
        assert best >= sharpe_ratio(np.eye(n)[i], mu, cov) - 1e-5
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_tangency.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/inflation_regime/optimize/__init__.py`:
```python
"""Portfolio optimization."""
```

`src/inflation_regime/optimize/tangency.py`:
```python
"""Long-only maximum-Sharpe (tangency) portfolio via its convex reformulation."""

import cvxpy as cp
import numpy as np

_SOLVED = ("optimal", "optimal_inaccurate")


class InfeasibleTangencyError(ValueError):
    """No asset has a positive expected excess return, so no long-only portfolio has Sharpe > 0."""


def max_sharpe_weights(
    mu_excess: np.ndarray, cov: np.ndarray, max_weight: float | None = None
) -> np.ndarray:
    mu = np.asarray(mu_excess, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    if not np.any(mu > 0):
        raise InfeasibleTangencyError("no asset has a positive expected excess return")
    y = cp.Variable(len(mu))
    constraints = [mu @ y == 1, y >= 0]
    if max_weight is not None:
        constraints.append(y <= max_weight * cp.sum(y))
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(sigma))), constraints)
    problem.solve()
    if problem.status not in _SOLVED or y.value is None:
        raise RuntimeError(f"tangency optimization failed with status {problem.status!r}")
    weights = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
    return weights / weights.sum()


def sharpe_ratio(weights: np.ndarray, mu_excess: np.ndarray, cov: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w @ mu_excess / np.sqrt(w @ cov @ w))
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_tangency.py -v`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
git add src/inflation_regime/optimize tests/test_tangency.py
git commit -m "feat: add long-only max-Sharpe optimizer" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Core pipeline, `run` command, and golden test

**Files:**
- Create: `src/inflation_regime/pipeline.py`, `tests/test_pipeline.py`, `tests/golden/core_allocations.csv` (generated)
- Modify: `src/inflation_regime/cli.py` (add `run`), `README.md` (quickstart)

**Interfaces:**
- Consumes: `Config` (Task 2); `RISKY_ASSETS`, `load_raw_sources`, `build_panel` (Task 6); `fit_markov_switching`, `annualized_inflation_pct`, `RegimeFit` (Task 8); `regime_moments`, `unconditional_moments`, `simple_excess_moments` (Task 10); `max_sharpe_weights`, `InfeasibleTangencyError` (Task 11).
- Produces (`inflation_regime.pipeline`):
  - `@dataclass(frozen=True) CoreResults(panel: pd.DataFrame, regime_fit: RegimeFit, allocations: pd.DataFrame, regime_summary: pd.DataFrame)`
    - `allocations`: index `[*regime_fit.labels, "static"]`, columns `[*RISKY_ASSETS, "status"]`; weights NaN and `status` = `"infeasible: no asset beats cash"` when a regime has no positive excess return, else `status` = `"optimal"`.
    - `regime_summary`: index `regime_fit.labels`, columns `["mean_inflation_pct", "sd_inflation_pct", "expected_duration_months", "effective_months", "current_probability"]`.
  - `run_core(panel: pd.DataFrame, cfg: Config) -> CoreResults`
  - `write_core_outputs(results: CoreResults, out_dir: Path) -> list[Path]` (writes `allocations.csv`, `regime_summary.csv`, `regime_probabilities.csv`, `panel.csv`)
  - CLI `run(config: Path)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_pipeline.py`:
```python
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.pipeline import CoreResults, run_core, write_core_outputs
from tests.builders import (
    ELEVATED_MEANS,
    make_config,
    make_raw_sources,
    make_synthetic_panel,
    write_config_yaml,
    write_raw_snapshot,
)

GOLDEN = Path("tests/golden/core_allocations.csv")


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> CoreResults:
    tmp = tmp_path_factory.mktemp("core")
    cfg = make_config(tmp / "raw", tmp / "out")
    return run_core(make_synthetic_panel(480, seed=7), cfg)


def test_allocation_shape_and_validity(results: CoreResults) -> None:
    alloc = results.allocations
    assert list(alloc.index) == ["low", "elevated", "static"]
    assert list(alloc.columns) == [*RISKY_ASSETS, "status"]
    weights = alloc[list(RISKY_ASSETS)].to_numpy(dtype=float)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
    assert np.all(weights >= -1e-8)
    assert (alloc["status"] == "optimal").all()


def test_regimes_shift_allocation_in_expected_direction(results: CoreResults) -> None:
    alloc = results.allocations
    assert alloc.loc["elevated", "gold"] > alloc.loc["low", "gold"]
    assert alloc.loc["low", "equity"] > alloc.loc["elevated", "equity"]


def test_regime_summary(results: CoreResults) -> None:
    summary = results.regime_summary
    assert list(summary.index) == ["low", "elevated"]
    assert summary.loc["low", "mean_inflation_pct"] < summary.loc["elevated", "mean_inflation_pct"]
    assert summary["current_probability"].sum() == pytest.approx(1.0)


def test_infeasible_regime_reported_not_raised(tmp_path: Path) -> None:
    losing = {**ELEVATED_MEANS, "cash": 0.02, "equity": -0.01, "bond": -0.01,
              "gold": -0.005, "commodity": -0.005}
    panel = make_synthetic_panel(480, seed=7, elevated_means=losing)
    out = run_core(panel, make_config(tmp_path / "raw", tmp_path / "out"))
    row = out.allocations.loc["elevated"]
    assert row["status"].startswith("infeasible")
    assert row[list(RISKY_ASSETS)].isna().all()
    assert out.allocations.loc["low", "status"] == "optimal"


def test_write_core_outputs(results: CoreResults, tmp_path: Path) -> None:
    paths = write_core_outputs(results, tmp_path)
    assert {p.name for p in paths} == {
        "allocations.csv", "regime_summary.csv", "regime_probabilities.csv", "panel.csv",
    }
    assert all(p.exists() for p in paths)


def test_golden_allocations(results: CoreResults) -> None:
    current = results.allocations[list(RISKY_ASSETS)].astype(float)
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        current.to_csv(GOLDEN, float_format="%.8f")
    assert GOLDEN.exists(), "golden file missing; run with UPDATE_GOLDEN=1 and review it"
    expected = pd.read_csv(GOLDEN, index_col=0)
    pd.testing.assert_frame_equal(current, expected, atol=1e-4, check_names=False)


def test_cli_run(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = CliRunner().invoke(app, ["run", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "allocations.csv").exists()
    assert "elevated" in result.output
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.pipeline`).

- [ ] **Step 3: Implement the pipeline**

`src/inflation_regime/pipeline.py`:
```python
"""Wire data → regimes → moments → optimizer into regime-conditional allocations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.optimize.tangency import InfeasibleTangencyError, max_sharpe_weights
from inflation_regime.regimes.markov import (
    RegimeFit,
    annualized_inflation_pct,
    fit_markov_switching,
)
from inflation_regime.regimes.moments import (
    RegimeMoments,
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
)

INFEASIBLE_STATUS = "infeasible: no asset beats cash"


@dataclass(frozen=True)
class CoreResults:
    panel: pd.DataFrame
    regime_fit: RegimeFit
    allocations: pd.DataFrame
    regime_summary: pd.DataFrame


def _allocation_row(moments: RegimeMoments, label: str) -> dict[str, float | str]:
    log_mean, log_cov = moments.for_regime(label)
    mu, cov = simple_excess_moments(log_mean, log_cov, moments.columns, RISKY_ASSETS)
    try:
        weights = max_sharpe_weights(mu, cov)
    except InfeasibleTangencyError:
        return {**{a: np.nan for a in RISKY_ASSETS}, "status": INFEASIBLE_STATUS}
    return {**dict(zip(RISKY_ASSETS, weights.tolist(), strict=True)), "status": "optimal"}


def run_core(panel: pd.DataFrame, cfg: Config) -> CoreResults:
    fit = fit_markov_switching(
        annualized_inflation_pct(panel["inflation"]),
        k_regimes=cfg.regimes.k_regimes,
        n_starts=cfg.regimes.n_starts,
        seed=cfg.seed,
    )
    conditional = regime_moments(panel, fit.smoothed)
    static = unconditional_moments(panel)
    rows = {label: _allocation_row(conditional, label) for label in fit.labels}
    rows["static"] = _allocation_row(static, "all")
    allocations = pd.DataFrame.from_dict(rows, orient="index")[[*RISKY_ASSETS, "status"]]
    summary = pd.DataFrame(
        {
            "mean_inflation_pct": fit.means,
            "sd_inflation_pct": np.sqrt(fit.variances),
            "expected_duration_months": fit.expected_durations,
            "effective_months": conditional.effective_n,
            "current_probability": fit.current_probabilities(),
        },
        index=list(fit.labels),
    )
    return CoreResults(panel=panel, regime_fit=fit, allocations=allocations, regime_summary=summary)


def write_core_outputs(results: CoreResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "allocations.csv": results.allocations,
        "regime_summary.csv": results.regime_summary,
        "regime_probabilities.csv": results.regime_fit.smoothed,
        "panel.csv": results.panel,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        table.to_csv(path)
        paths.append(path)
    return paths
```

- [ ] **Step 4: Add the `run` command**

Append to `src/inflation_regime/cli.py` (add `from inflation_regime.pipeline import run_core, write_core_outputs` to the imports):
```python
@app.command()
def run(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Fit regimes and compute regime-conditional max-Sharpe allocations."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    results = run_core(panel, cfg)
    write_core_outputs(results, cfg.output_dir)
    typer.echo(
        f"sample: {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} ({len(panel)} months)"
    )
    typer.echo("regimes:\n" + results.regime_summary.round(3).to_string())
    typer.echo("allocations (commodity = spot index proxy):\n" + results.allocations.to_string())
```

- [ ] **Step 5: Generate and review the golden file**

Run: `UPDATE_GOLDEN=1 uv run pytest tests/test_pipeline.py::test_golden_allocations -v`
Then: `cat tests/golden/core_allocations.csv`
Expected: rows `low`, `elevated`, `static`; each row sums to 1; `elevated` has more `gold`/`commodity` and less `equity` than `low`. If not, stop and investigate before committing — the golden file must encode correct behavior, not just current behavior.

- [ ] **Step 6: Run the full suite**

Run: `uv run pytest -v`
Expected: all passed (network tests deselected).

- [ ] **Step 7: Run on real data**

Run: `uv run inflation-regime run`
Expected: sample range printed, a regime table where `elevated` mean inflation is clearly above `low`, and three allocation rows. Sanity check: elevated regime months should include 1973–82 and 2021–23 — inspect with:
`uv run python -c "import pandas as pd; p=pd.read_csv('outputs/regime_probabilities.csv',index_col=0,parse_dates=True); e=p['elevated']>0.5; print(e.groupby(e.index.year).mean().round(2).to_string())"`
Record anything surprising in the commit message body; do not tune the model to force expected episodes.

- [ ] **Step 8: Update the README quickstart**

Append to `README.md`:
````markdown
## Quickstart

```bash
uv sync
uv run inflation-regime fetch   # download raw sources into data/raw (cached, hashed)
uv run inflation-regime build   # build + validate the monthly panel
uv run inflation-regime run     # regimes + regime-conditional max-Sharpe allocations
uv run pytest                   # offline test suite
```

Commodities use the World Bank Pink Sheet spot price index — a proxy, not an investable
total return.
````

- [ ] **Step 9: Lint/type-check and commit**

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
git add src/inflation_regime/pipeline.py src/inflation_regime/cli.py tests/test_pipeline.py tests/golden README.md
git commit -m "feat: add core pipeline producing regime-conditional allocations" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
