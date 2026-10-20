# Plan 4 — Figures & Generated Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `outputs/*.csv` into the project's public face:
- Nine charts in validated light and dark versions.
- `docs/REPORT.md`, rendered from a Jinja template, whose every number and claim is computed from the outputs. It features the backtest and links to `docs/BACKTEST.md`.
- A regenerated summary block in `README.md`.
- An `inflation-regime all` command that runs the whole pipeline end to end.

**Architecture:** a new `report/` package:
- `style.py`: palette tokens, matplotlib themes, light/dark saving.
- `figures.py`: one pure function per chart, `(data, theme) -> Figure`.
- `context.py`: loads the outputs and computes every table, statistic and sentence.
- `templates/REPORT.md.j2`: layout only.
- `build.py`: figures + report + README block.

The report reads only the CSVs, so it is decoupled from the pipeline and reproducible from a frozen `outputs/`.

**Tech Stack:** matplotlib (Agg), jinja2, pandas, numpy; Plans 1–3 modules; pytest.

**Spec:** `docs/superpowers/specs/2026-09-30-inflation-regime-design.md`. This plan implements §10 (outputs and write-up) and success criterion 5: the write-up's numbers are generated from code, never hand-copied.

**Carry-forward (project memory "Plan 4 carry-forward"):** every disclosure listed there appears in the report's Limitations section, and the key results come from the CSVs.

## Global Constraints

- All Plan 1–3 Global Constraints still apply: Python ≥3.12, uv, ruff/mypy strict/pytest green after every task, no network in tests, `set -o pipefail`, commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, and the commodity series labeled as a spot-index proxy everywhere a person reads it.
- Branch `feat/plan4-report`, created from `feat/plan3-analytics`. Open a stacked PR against `feat/plan3-analytics` at the end.
- **Charts follow the dataviz method.**
  - Palette slots in fixed order, validated in both modes:
    - Light: `#2a78d6, #eb6834, #1baf7a, #eda100, #e87ba4`.
    - Dark: `#3987e5, #d95926, #199e70, #c98500, #d55181`.
  - Each asset always has the same color: equity = slot 1, bond = slot 2, gold = slot 3, commodity = slot 4. Strategies use slots 1–5 in `STRATEGY_ORDER`.
  - One y-axis per panel, never dual-axis.
  - Thin marks: lines ≈2 px; hairline solid grids; areas at ~10% opacity.
  - A legend whenever there are ≥2 series. Text uses ink tokens, never series colors.
  - A Markdown table beside every chart in the report (the relief for the light-mode contrast WARN).
- Every chart is saved as `docs/figures/<name>.png` (light) and `docs/figures/<name>-dark.png` (dark) at 200 dpi. The report embeds them with `<picture>` so GitHub shows the dark version to dark-theme readers.
- **No hand-written numbers.**
  - Every number in `docs/REPORT.md` and the README block comes from the outputs or the config.
  - Every interpretive claim is computed and states its count, for example "holds under 15 of 16 definitions". The template holds layout and fixed methodology prose only.

## Review Focus

1. **A missing output file.** `build_report` raises `ReportInputError` naming the file and the command that produces it (for example "run `inflation-regime backtest`"), instead of a pandas `FileNotFoundError` mid-render. Pinned in Task 4.
2. **Generated claims that would be false for other data.** For example, "holds under all definitions" is computed with explicit counts; the tests alter the data and check that the sentence changes. Pinned in Task 4.
3. **README markers missing or duplicated.** A missing block is appended once. Duplicated markers raise. Rendering twice is idempotent. Pinned in Task 4.
4. **Dark-mode legibility.** Dark images use the dark surface and ink tokens, so no black-on-black text. Pinned by pixel checks in Task 1 and by viewing the rendered images in Task 5.
5. **Partial results.** Robustness definitions with `failed:` status are left out of the robustness chart and listed in the text. Model lists come from the data, not hard-coded names. Pinned in Tasks 3 and 4.

---

## File Map

```
src/inflation_regime/
  pipeline.py                      # + regime_probabilities_variants.csv (modify)
  report/__init__.py
  report/style.py                  # Theme, LIGHT, DARK, asset/strategy colors, rc, save_figure
  report/figures.py                # nine figure functions
  report/context.py                # Outputs loader, ReportInputError, stats, sentences, tables
  report/templates/REPORT.md.j2    # report layout
  report/build.py                  # build_report, update_readme_block
  cli.py                           # + report, all (modify)
docs/REPORT.md, docs/figures/*.png # generated, committed
README.md                          # summary block between markers (modify)
tests/
  test_style.py, test_figures.py, test_context.py, test_build.py (create)
  test_pipeline.py (modify)
```

---

### Task 1: Dependencies, variant probabilities output, and the chart style

**Files:**
- Modify: `pyproject.toml`/`uv.lock` (via `uv add`), `src/inflation_regime/pipeline.py`, `tests/test_pipeline.py`
- Create: `src/inflation_regime/report/__init__.py`, `src/inflation_regime/report/style.py`, `tests/test_style.py`

**Interfaces:**
- Produces:
  - `write_core_outputs` also writes `regime_probabilities_variants.csv`: month index, one column per variant (`full`, `mean_only`, `variance_only`) holding P(elevated).
  - `report.style`:
    - `Theme` (frozen dataclass with `name, surface, ink, ink_secondary, muted, grid, axis, series: tuple[str, ...]`).
    - `LIGHT`, `DARK`, `THEMES = (LIGHT, DARK)`.
    - `ASSET_ORDER = ("equity", "bond", "gold", "commodity")`, `ASSET_LABELS`.
    - `STRATEGY_ORDER = ("regime_full", "regime_mean_only", "static_optimum", "60_40", "equal_weight")`, `STRATEGY_LABELS`.
    - `asset_color(theme, asset) -> str`, `strategy_color(theme, strategy) -> str`.
    - `rc_params(theme) -> dict[str, Any]`.
    - `save_figure(build: Callable[[Theme], Figure], directory: Path, name: str) -> list[Path]`, which renders once per theme and writes `<name>.png` and `<name>-dark.png`.

- [ ] **Step 1: Create the branch and add dependencies**

```bash
git checkout feat/plan3-analytics && git checkout -b feat/plan4-report
uv add matplotlib jinja2
```
(If this plan was committed on `feat/plan4-report` already, only run `uv add`.)

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_pipeline.py`:
```python
def test_variant_probabilities_written(results: CoreResults, tmp_path: Path) -> None:
    write_core_outputs(results, tmp_path)
    frame = pd.read_csv(tmp_path / "regime_probabilities_variants.csv", index_col=0)
    assert list(frame.columns) == ["full", "mean_only", "variance_only"]
    assert frame["full"].between(0, 1).all()
```
and add `"regime_probabilities_variants.csv"` to the expected file-name set in `test_write_core_outputs`.

`tests/test_style.py`:
```python
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pytest

from inflation_regime.report.style import (
    ASSET_ORDER,
    DARK,
    LIGHT,
    asset_color,
    rc_params,
    save_figure,
    strategy_color,
)


def test_validated_palettes_in_fixed_order() -> None:
    assert LIGHT.series[:5] == ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
    assert DARK.series[:5] == ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181")
    assert [asset_color(LIGHT, a) for a in ASSET_ORDER] == list(LIGHT.series[:4])
    assert strategy_color(DARK, "60_40") == DARK.series[3]


def test_colors_follow_the_entity() -> None:
    assert asset_color(LIGHT, "commodity") == "#eda100"
    with pytest.raises(KeyError):
        asset_color(LIGHT, "bitcoin")


def test_rc_params_are_recessive_and_solid() -> None:
    rc = rc_params(LIGHT)
    assert rc["grid.linestyle"] == "-"
    assert rc["axes.spines.top"] is False and rc["axes.spines.right"] is False
    assert rc["figure.facecolor"] == LIGHT.surface
    assert rc["text.color"] == LIGHT.ink


def _hex_to_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def test_save_figure_writes_light_and_dark(tmp_path: Path) -> None:
    def build(theme):  # type: ignore[no-untyped-def]
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1], color=theme.series[0])
        ax.set_title("t")
        return fig

    paths = save_figure(build, tmp_path, "demo")
    assert [p.name for p in paths] == ["demo.png", "demo-dark.png"]
    for path, theme in zip(paths, (LIGHT, DARK), strict=True):
        corner = mpimg.imread(path)[2, 2, :3]
        np.testing.assert_allclose(corner, _hex_to_rgb(theme.surface), atol=0.02)
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_style.py tests/test_pipeline.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.report`; missing `regime_probabilities_variants.csv`).

- [ ] **Step 4: Implement**

In `src/inflation_regime/pipeline.py` `write_core_outputs`, add to `tables`:
```python
        "regime_probabilities_variants.csv": pd.DataFrame(
            {name: fit.smoothed["elevated"] for name, fit in results.variant_fits.items()}
        ),
```

`src/inflation_regime/report/__init__.py`:
```python
"""Figures and the generated report."""
```

`src/inflation_regime/report/style.py`:
```python
"""Chart tokens and themes (validated reference palette; light and dark selected)."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink_secondary: str
    muted: str
    grid: str
    axis: str
    series: tuple[str, ...]


LIGHT = Theme(
    name="light",
    surface="#fcfcfb",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"),
)
DARK = Theme(
    name="dark",
    surface="#1a1a19",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"),
)
THEMES = (LIGHT, DARK)

ASSET_ORDER = ("equity", "bond", "gold", "commodity")
ASSET_LABELS = {
    "equity": "US equities",
    "bond": "10Y Treasuries",
    "gold": "Gold",
    "commodity": "Commodities (spot proxy)",
}
STRATEGY_ORDER = ("regime_full", "regime_mean_only", "static_optimum", "60_40", "equal_weight")
STRATEGY_LABELS = {
    "regime_full": "Regime-aware (full MS)",
    "regime_mean_only": "Regime-aware (mean-only MS)",
    "static_optimum": "Static optimum",
    "60_40": "60/40",
    "equal_weight": "Equal weight",
}
LINE_WIDTH = 1.6
AREA_ALPHA = 0.10


def asset_color(theme: Theme, asset: str) -> str:
    if asset not in ASSET_ORDER:
        raise KeyError(asset)
    return theme.series[ASSET_ORDER.index(asset)]


def strategy_color(theme: Theme, strategy: str) -> str:
    if strategy not in STRATEGY_ORDER:
        raise KeyError(strategy)
    return theme.series[STRATEGY_ORDER.index(strategy)]


def rc_params(theme: Theme) -> dict[str, Any]:
    return {
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "axes.edgecolor": theme.axis,
        "axes.labelcolor": theme.ink_secondary,
        "axes.titlecolor": theme.ink,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme.grid,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "xtick.color": theme.muted,
        "ytick.color": theme.muted,
        "xtick.labelcolor": theme.ink_secondary,
        "ytick.labelcolor": theme.ink_secondary,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": theme.ink,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": theme.ink_secondary,
        "lines.linewidth": LINE_WIDTH,
        "lines.solid_capstyle": "round",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    }


def save_figure(build: Callable[[Theme], Figure], directory: Path, name: str) -> list[Path]:
    """Render `build` once per theme; `<name>.png` is light, `<name>-dark.png` is dark."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme in THEMES:
        suffix = "" if theme.name == "light" else "-dark"
        path = directory / f"{name}{suffix}.png"
        with plt.rc_context(rc_params(theme)):
            fig = build(theme)
            fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths
```

- [ ] **Step 5: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add pyproject.toml uv.lock src/inflation_regime/pipeline.py src/inflation_regime/report tests/test_style.py tests/test_pipeline.py
git commit -m "feat: add chart style tokens and variant regime probabilities output" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
If mypy reports missing stubs for matplotlib, it ships its own types; add an override only for genuinely untyped modules.

---

### Task 2: Regime, allocation, and simulation figures

**Files:**
- Create: `src/inflation_regime/report/figures.py`, `tests/test_figures.py`

**Interfaces:**
- Consumes: `report.style` (Task 1).
- Produces (`report.figures`), each returning a `matplotlib.figure.Figure`:
  - `regime_timeline(yoy: pd.Series, probs: pd.DataFrame, theme) -> Figure`. Two stacked panels sharing x:
    - Top: YoY CPI (%), with a hairline at 0.
    - Bottom: P(elevated) per column of `probs`. Column 0 also gets a 10% area.
  - `regime_returns(stats: pd.DataFrame, theme) -> Figure`. `stats` is indexed by asset, with columns `low_mean, low_se, elevated_mean, elevated_se` (annualized real %). The chart is a horizontal dot plot with ±2 SE whiskers and a hairline at 0.
  - `allocations_by_regime(point: pd.DataFrame, intervals: pd.DataFrame, theme) -> Figure`:
    - `point` has index `(model, question)` and asset columns.
    - `intervals` has index `(model, question, asset)` and `lower`/`upper` columns.
    - One panel per model, with grouped columns per question and asset-colored bars plus interval whiskers.
  - `fan_chart(fans: pd.DataFrame, portfolios: Sequence[str], theme) -> Figure`. `fans` is indexed by `portfolio, month` with columns `q05..q95`. One panel per portfolio, sharing y, with 5–95 and 25–75 bands, the median, and a hairline at 1.0.

- [ ] **Step 1: Write the failing tests**

`tests/test_figures.py`:
```python
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from inflation_regime.report.figures import (
    allocations_by_regime,
    fan_chart,
    regime_returns,
    regime_timeline,
)
from inflation_regime.report.style import LIGHT, asset_color, rc_params

ASSETS = ["equity", "bond", "gold", "commodity"]


@pytest.fixture(autouse=True)
def _close() -> None:
    yield
    plt.close("all")


def _no_dual_axes(fig: plt.Figure) -> None:
    bounds = [tuple(np.round(ax.get_position().bounds, 4)) for ax in fig.axes]
    assert len(bounds) == len(set(bounds)), "two axes share a position (dual axis)"


def _same(a: object, b: str) -> bool:
    return mcolors.to_hex(a) == mcolors.to_hex(b)


def test_regime_timeline() -> None:
    idx = pd.date_range("1990-01-31", periods=60, freq="ME")
    yoy = pd.Series(np.linspace(1, 6, 60), index=idx)
    probs = pd.DataFrame({"full": np.linspace(0, 1, 60), "mean_only": np.linspace(1, 0, 60)}, idx)
    with plt.rc_context(rc_params(LIGHT)):
        fig = regime_timeline(yoy, probs, LIGHT)
    assert len(fig.axes) == 2
    _no_dual_axes(fig)
    bottom = fig.axes[1]
    assert bottom.get_legend() is not None
    assert bottom.get_ylim() == (0.0, 1.0)
    assert _same(bottom.get_lines()[0].get_color(), LIGHT.series[0])


def test_regime_returns() -> None:
    stats = pd.DataFrame(
        {"low_mean": [5.0, 2.0, 1.0, 0.5], "low_se": [1.0] * 4,
         "elevated_mean": [-1.0, -3.0, 6.0, 4.0], "elevated_se": [2.0] * 4},
        index=ASSETS,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = regime_returns(stats, LIGHT)
    ax = fig.axes[0]
    assert ax.get_legend() is not None
    assert [t.get_text() for t in ax.get_yticklabels()][0] == "US equities"


def _alloc_frames(models: list[str], assets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    questions = ["low", "elevated", "static", "horizon"]
    point = pd.DataFrame(
        np.full((len(models) * 4, len(assets)), 1 / len(assets)),
        index=pd.MultiIndex.from_product([models, questions], names=["model", "question"]),
        columns=assets,
    )
    idx = pd.MultiIndex.from_product([models, questions, assets], names=["model", "question", "asset"])
    intervals = pd.DataFrame({"lower": 0.1, "upper": 0.4}, index=idx)
    return point, intervals


def test_allocations_by_regime_colors_follow_assets() -> None:
    point, intervals = _alloc_frames(["full", "mean_only"], ["equity", "bond", "gold"])
    with plt.rc_context(rc_params(LIGHT)):
        fig = allocations_by_regime(point, intervals, LIGHT)
    assert len(fig.axes) == 2
    _no_dual_axes(fig)
    colors = {mcolors.to_hex(p.get_facecolor()) for p in fig.axes[0].patches}
    assert colors == {asset_color(LIGHT, a) for a in ["equity", "bond", "gold"]}
    assert fig.legends or fig.axes[0].get_legend() is not None


def test_fan_chart() -> None:
    months = np.arange(1, 61)
    rows = []
    for portfolio in ("horizon", "60_40"):
        for m in months:
            rows.append({"portfolio": portfolio, "month": m, "q05": 0.9, "q25": 1.0,
                         "q50": 1.0 + m / 600, "q75": 1.1, "q95": 1.3})
    fans = pd.DataFrame(rows).set_index(["portfolio", "month"])
    with plt.rc_context(rc_params(LIGHT)):
        fig = fan_chart(fans, ["horizon", "60_40"], LIGHT)
    assert len(fig.axes) == 2
    _no_dual_axes(fig)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_figures.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.report.figures`).

- [ ] **Step 3: Implement**

`src/inflation_regime/report/figures.py`:
```python
"""Report figures: pure functions (data, theme) -> Figure. Call inside rc_context(theme)."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from inflation_regime.report.style import (
    AREA_ALPHA,
    ASSET_LABELS,
    ASSET_ORDER,
    LINE_WIDTH,
    STRATEGY_LABELS,
    Theme,
    asset_color,
)

MODEL_LABELS = {
    "full": "Full MS (mean + variance switch)",
    "mean_only": "Mean-only MS",
    "variance_only": "Variance-only MS",
}
QUESTION_LABELS = {
    "low": "Low regime",
    "elevated": "Elevated regime",
    "static": "Static (no regimes)",
    "horizon": "5-year horizon",
}
PERCENT = mticker.PercentFormatter(xmax=1.0, decimals=0)
PORTFOLIO_LABELS = {
    **STRATEGY_LABELS,
    "horizon": "Horizon-optimal",
    "low": "Low-regime",
    "elevated": "Elevated-regime",
    "static": "Static",
}


def _assets_in(columns: Sequence[str]) -> list[str]:
    return [a for a in ASSET_ORDER if a in columns]


def regime_timeline(yoy: pd.Series, probs: pd.DataFrame, theme: Theme) -> Figure:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12}
    )
    top.plot(yoy.index, yoy.to_numpy(), color=theme.series[0], linewidth=LINE_WIDTH)
    top.axhline(0.0, color=theme.axis, linewidth=0.8)
    top.set_ylabel("Year-over-year CPI inflation (%)")
    top.set_title("US inflation and the probability of the elevated regime")
    first = str(probs.columns[0])
    bottom.fill_between(
        probs.index, 0.0, probs[first].to_numpy(), color=theme.series[0], alpha=AREA_ALPHA, linewidth=0
    )
    for i, column in enumerate(probs.columns):
        bottom.plot(
            probs.index,
            probs[column].to_numpy(),
            color=theme.series[i],
            linewidth=LINE_WIDTH if i == 0 else 1.2,
            label=MODEL_LABELS.get(str(column), str(column)),
        )
    bottom.set_ylim(0.0, 1.0)
    bottom.yaxis.set_major_formatter(PERCENT)
    bottom.set_ylabel("P(elevated regime)")
    bottom.legend(loc="upper left", ncols=len(probs.columns))
    return fig


def regime_returns(stats: pd.DataFrame, theme: Theme) -> Figure:
    assets = _assets_in(list(stats.index))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(assets))[::-1]
    for offset, (regime, label, slot) in zip(
        (0.15, -0.15),
        (("low", "Low regime", 0), ("elevated", "Elevated regime", 1)),
        strict=True,
    ):
        means = stats.loc[assets, f"{regime}_mean"].to_numpy(dtype=float)
        errors = 2.0 * stats.loc[assets, f"{regime}_se"].to_numpy(dtype=float)
        ax.errorbar(
            means, y + offset, xerr=errors, fmt="o", color=theme.series[slot], ecolor=theme.series[slot],
            elinewidth=1.2, markersize=6, markeredgecolor=theme.surface, markeredgewidth=1.5,
            capsize=0, label=label,
        )
    ax.axvline(0.0, color=theme.axis, linewidth=0.8)
    ax.set_yticks(y, [ASSET_LABELS[a] for a in assets])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Annualized real return (%), mean ± 2 standard errors")
    ax.set_title("Asset returns by inflation regime (full MS model)")
    ax.legend(loc="lower right")
    return fig


def allocations_by_regime(point: pd.DataFrame, intervals: pd.DataFrame, theme: Theme) -> Figure:
    models = list(dict.fromkeys(point.index.get_level_values("model")))
    assets = _assets_in(list(point.columns))
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.2 * len(models), 3.8), sharey=True, squeeze=False
    )
    width = 0.8 / len(assets)
    for ax, model in zip(axes[0], models, strict=True):
        questions = list(point.loc[model].index)
        x = np.arange(len(questions))
        for j, asset in enumerate(assets):
            heights = point.loc[model, asset].reindex(questions).to_numpy(dtype=float)
            lows = np.array([intervals.loc[(model, q, asset), "lower"] for q in questions], dtype=float)
            highs = np.array([intervals.loc[(model, q, asset), "upper"] for q in questions], dtype=float)
            positions = x - 0.4 + width * (j + 0.5)
            ax.bar(
                positions, heights, width=width * 0.88, color=asset_color(theme, asset),
                label=ASSET_LABELS[asset], linewidth=0,
            )
            ax.vlines(positions, lows, highs, color=theme.ink_secondary, linewidth=0.9)
        ax.set_xticks(x, [QUESTION_LABELS.get(q, q) for q in questions])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.set_title(MODEL_LABELS.get(model, model))
    axes[0][0].set_ylabel("Portfolio weight (bars: point estimate; lines: 90% resampled interval)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=len(assets), bbox_to_anchor=(0.5, 1.06))
    return fig


def fan_chart(fans: pd.DataFrame, portfolios: Sequence[str], theme: Theme) -> Figure:
    fig, axes = plt.subplots(1, len(portfolios), figsize=(5.2 * len(portfolios), 3.6), sharey=True, squeeze=False)
    for ax, portfolio in zip(axes[0], portfolios, strict=True):
        frame = fans.loc[portfolio]
        years = frame.index.to_numpy(dtype=float) / 12.0
        color = theme.series[0]
        ax.fill_between(years, frame["q05"], frame["q95"], color=color, alpha=AREA_ALPHA, linewidth=0)
        ax.fill_between(years, frame["q25"], frame["q75"], color=color, alpha=2.2 * AREA_ALPHA, linewidth=0)
        ax.plot(years, frame["q50"], color=color, linewidth=LINE_WIDTH)
        ax.axhline(1.0, color=theme.axis, linewidth=0.8)
        ax.set_title(PORTFOLIO_LABELS.get(portfolio, portfolio))
        ax.set_xlabel("Years ahead")
    axes[0][0].set_ylabel("Real wealth (start = 1): median, 25–75% and 5–95% bands")
    return fig
```

- [ ] **Step 4: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest tests/test_figures.py -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/report/figures.py tests/test_figures.py
git commit -m "feat: add regime, allocation, and fan-chart figures" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Expected: all passed.

---

### Task 3: Forecast, backtest, and robustness figures

**Files:**
- Modify: `src/inflation_regime/report/figures.py`, `tests/test_figures.py`

**Interfaces:**
- Produces:
  - `forecast_accuracy(accuracy: pd.DataFrame, theme) -> Figure`. `accuracy` is indexed by `(horizon, model)` and has an `rmse` column. The chart groups columns by horizon, with ARIMA = slot 1 and MS = slot 2.
  - `pit_histograms(pit: pd.DataFrame, theme) -> Figure`. `pit` is indexed by `(horizon, model, bin)` with a `count` column. It draws a models × horizons grid of bars, each with a hairline at the uniform expectation.
  - `backtest_chart(returns: pd.DataFrame, theme) -> Figure`. Two panels sharing x:
    - Top: growth of 1 (log scale) for each strategy in `STRATEGY_ORDER`, with a legend.
    - Bottom: drawdown (%) for `regime_full` and `60_40`.
  - `robustness_allocations(weights: pd.DataFrame, theme) -> Figure`. `weights` is indexed by definition with asset columns (ok rows only). The chart is 100% stacked horizontal bars, with surface-colored 1.5 pt gaps between segments.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_figures.py`:
```python
from inflation_regime.report.figures import (  # noqa: E402
    backtest_chart,
    forecast_accuracy,
    pit_histograms,
    robustness_allocations,
)
from inflation_regime.report.style import strategy_color  # noqa: E402


def test_forecast_accuracy() -> None:
    acc = pd.DataFrame(
        {"rmse": [3.0, 3.5, 3.6, 3.8]},
        index=pd.MultiIndex.from_product([[1, 12], ["arima", "ms"]], names=["horizon", "model"]),
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = forecast_accuracy(acc, LIGHT)
    ax = fig.axes[0]
    assert ax.get_legend() is not None
    assert {mcolors.to_hex(p.get_facecolor()) for p in ax.patches} == {
        mcolors.to_hex(LIGHT.series[0]), mcolors.to_hex(LIGHT.series[1])
    }


def test_pit_histograms_grid() -> None:
    idx = pd.MultiIndex.from_product([[1, 12, 60], ["arima", "ms"], range(10)], names=["horizon", "model", "bin"])
    pit = pd.DataFrame({"count": 10}, index=idx)
    with plt.rc_context(rc_params(LIGHT)):
        fig = pit_histograms(pit, LIGHT)
    assert len(fig.axes) == 6
    _no_dual_axes(fig)


def test_backtest_chart() -> None:
    idx = pd.date_range("1990-02-28", periods=120, freq="ME")
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(
        {s: 0.005 + 0.03 * rng.standard_normal(120) for s in
         ("regime_full", "regime_mean_only", "static_optimum", "60_40", "equal_weight")},
        index=idx,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = backtest_chart(returns, LIGHT)
    top, bottom = fig.axes
    _no_dual_axes(fig)
    assert top.get_yscale() == "log"
    assert top.get_legend() is not None and len(top.get_lines()) == 5
    assert _same(top.get_lines()[3].get_color(), strategy_color(LIGHT, "60_40"))
    assert bottom.get_ylim()[1] <= 0.0 + 1e-9


def test_robustness_allocations() -> None:
    weights = pd.DataFrame(
        [[0.4, 0.4, 0.15, 0.05], [0.35, 0.4, 0.2, 0.05]],
        index=["ms_full", "absolute_4pct"], columns=ASSETS,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = robustness_allocations(weights, LIGHT)
    ax = fig.axes[0]
    assert len(ax.patches) == 8
    assert [t.get_text() for t in ax.get_yticklabels()] == ["absolute_4pct", "ms_full"]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_figures.py -q`
Expected: FAIL (`ImportError: cannot import name 'backtest_chart'`).

- [ ] **Step 3: Implement — append to `figures.py`**

Add `from inflation_regime.report.style import STRATEGY_ORDER, strategy_color` to the imports, then append:
```python
FORECAST_LABELS = {"arima": "ARIMA (baseline)", "ms": "Markov-switching mixture"}


def forecast_accuracy(accuracy: pd.DataFrame, theme: Theme) -> Figure:
    horizons = list(dict.fromkeys(accuracy.index.get_level_values("horizon")))
    models = [m for m in ("arima", "ms") if m in accuracy.index.get_level_values("model")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(horizons))
    width = 0.8 / len(models)
    for j, model in enumerate(models):
        values = [float(accuracy.loc[(h, model), "rmse"]) for h in horizons]
        ax.bar(
            x - 0.4 + width * (j + 0.5), values, width=width * 0.88,
            color=theme.series[j], label=FORECAST_LABELS[model], linewidth=0,
        )
    ax.set_xticks(x, [f"{h} month{'s' if h > 1 else ''} ahead" for h in horizons])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("RMSE (annualized inflation, pp)")
    ax.set_title("Out-of-sample forecast error by horizon (lower is better)")
    ax.legend(loc="upper left")
    return fig


def pit_histograms(pit: pd.DataFrame, theme: Theme) -> Figure:
    horizons = list(dict.fromkeys(pit.index.get_level_values("horizon")))
    models = [m for m in ("arima", "ms") if m in pit.index.get_level_values("model")]
    fig, axes = plt.subplots(
        len(models), len(horizons), figsize=(3.2 * len(horizons), 2.4 * len(models)),
        sharex=True, squeeze=False,
    )
    for i, model in enumerate(models):
        for j, h in enumerate(horizons):
            ax = axes[i][j]
            counts = pit.loc[(h, model), "count"].to_numpy(dtype=float)
            bins = len(counts)
            centers = (np.arange(bins) + 0.5) / bins
            ax.bar(centers, counts, width=0.9 / bins, color=theme.series[i], linewidth=0)
            ax.axhline(counts.sum() / bins, color=theme.ink_secondary, linewidth=0.8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{FORECAST_LABELS[model]}, {h}m", fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("PIT value")
    fig.suptitle(
        "Calibration: PIT histograms (flat = calibrated; line = uniform expectation)",
        x=0.01, ha="left", color=theme.ink, fontsize=11,
    )
    fig.tight_layout()
    return fig


def backtest_chart(returns: pd.DataFrame, theme: Theme) -> Figure:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12}
    )
    strategies = [s for s in STRATEGY_ORDER if s in returns.columns]
    for strategy in strategies:
        growth = (1.0 + returns[strategy]).cumprod()
        top.plot(
            growth.index, growth.to_numpy(), color=strategy_color(theme, strategy),
            linewidth=LINE_WIDTH if strategy in ("regime_full", "60_40") else 1.1,
            label=STRATEGY_LABELS[strategy],
        )
    top.set_yscale("log")
    top.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
    top.set_ylabel("Growth of 1 (log scale)")
    top.set_title("Walk-forward backtest: growth of 1 and drawdowns")
    top.legend(loc="upper left", ncols=2)
    for strategy in ("regime_full", "60_40"):
        if strategy not in returns.columns:
            continue
        wealth = (1.0 + returns[strategy]).cumprod()
        drawdown = wealth / wealth.cummax().clip(lower=1.0) - 1.0
        color = strategy_color(theme, strategy)
        bottom.fill_between(drawdown.index, drawdown.to_numpy(), 0.0, color=color, alpha=AREA_ALPHA, linewidth=0)
        bottom.plot(drawdown.index, drawdown.to_numpy(), color=color, linewidth=1.2, label=STRATEGY_LABELS[strategy])
    bottom.set_ylim(top=0.0)
    bottom.yaxis.set_major_formatter(PERCENT)
    bottom.set_ylabel("Drawdown")
    bottom.legend(loc="lower left", ncols=2)
    return fig


def robustness_allocations(weights: pd.DataFrame, theme: Theme) -> Figure:
    assets = _assets_in(list(weights.columns))
    definitions = list(weights.index)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(definitions) + 1.4))
    left = np.zeros(len(definitions))
    for asset in assets:
        values = weights.loc[definitions, asset].to_numpy(dtype=float)
        ax.barh(
            definitions, values, left=left, height=0.62, color=asset_color(theme, asset),
            edgecolor=theme.surface, linewidth=1.5, label=ASSET_LABELS[asset],
        )
        left += values
    ax.set_xlim(0.0, 1.0)
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("5-year horizon-optimal weight")
    ax.set_title("Horizon-optimal portfolio under each regime definition")
    ax.legend(loc="upper center", ncols=len(assets), bbox_to_anchor=(0.5, -0.12 - 0.6 / len(definitions)))
    return fig
```

- [ ] **Step 4: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest tests/test_figures.py -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/report/figures.py tests/test_figures.py
git commit -m "feat: add forecast, backtest, and robustness figures" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Report context, template, README block, and `build_report`

**Files:**
- Create: `src/inflation_regime/report/context.py`, `src/inflation_regime/report/templates/REPORT.md.j2`, `src/inflation_regime/report/build.py`, `tests/test_context.py`, `tests/test_build.py`

**Interfaces:**
- Consumes:
  - Tasks 1–3.
  - `markdown_table` and `one_decimal` from `inflation_regime.backtest_report`.
  - `Config`.
  - Output CSVs (the column layouts listed in this plan's header context; see Plans 1–3).
- Produces (`report.context`):
  - `class ReportInputError(FileNotFoundError)`
  - `OUTPUT_PRODUCERS: dict[str, str]`, mapping each required CSV to the command that writes it.
  - `@dataclass(frozen=True) Outputs`: one `pd.DataFrame` attribute per CSV. Commodity names are mapped back to `commodity`.
  - `load_outputs(out_dir: Path) -> Outputs`
  - `regime_return_stats(panel: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame`: annualized real-return mean and SE (%) per asset and regime. Probability-weighted, with SE = sd / √(Kish n_eff).
  - `summary_sentences(outputs: Outputs) -> list[str]`: the 4 headline sentences, shared by the README and the report.
  - `build_context(outputs: Outputs, cfg: Config) -> dict[str, Any]`
- Produces (`report.build`):
  - `README_START = "<!-- report:summary:start -->"`, `README_END = "<!-- report:summary:end -->"`
  - `update_readme_block(text: str, block: str) -> str`: replaces the block between the markers. If the markers are missing it appends them after the first paragraph that follows the title. Duplicated markers raise `ValueError`.
  - `FIGURES: tuple[str, ...]`: the nine figure names.
  - `build_report(out_dir: Path, docs_dir: Path, readme: Path, cfg: Config) -> list[Path]`

- [ ] **Step 1: Write the failing tests**

`tests/test_context.py`:
```python
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inflation_regime.report.context import (
    OUTPUT_PRODUCERS,
    ReportInputError,
    load_outputs,
    regime_return_stats,
    summary_sentences,
)
from tests.report_fixtures import build_outputs


@pytest.fixture(scope="module")
def outputs_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_outputs(tmp_path_factory.mktemp("outputs"))


def test_missing_output_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(ReportInputError, match=r"backtest_summary\.csv.*inflation-regime backtest"):
        load_outputs(tmp_path)


def test_every_required_output_has_a_producer(outputs_dir: Path) -> None:
    for name in OUTPUT_PRODUCERS:
        assert (outputs_dir / name).exists(), name


def test_commodity_name_is_normalized(outputs_dir: Path) -> None:
    out = load_outputs(outputs_dir)
    assert "commodity" in out.horizon_allocations.columns
    assert "commodity" in set(out.resampled_allocations.index.get_level_values("asset"))


def test_regime_return_stats_match_hand_computation() -> None:
    idx = pd.date_range("2000-01-31", periods=6, freq="ME")
    panel = pd.DataFrame(
        {"inflation": [0.0] * 6, "cash": [0.0] * 6, "equity": [0.01, 0.03, 0.02, -0.01, -0.02, 0.0],
         "bond": 0.0, "gold": 0.0, "commodity": 0.0},
        index=idx,
    )
    probs = pd.DataFrame({"low": [1, 1, 1, 0, 0, 0.0], "elevated": [0, 0, 0, 1, 1, 1.0]}, index=idx)
    stats = regime_return_stats(panel, probs)
    assert stats.loc["equity", "low_mean"] == pytest.approx(100 * 12 * 0.02)
    sd = np.std([0.01, 0.03, 0.02])
    assert stats.loc["equity", "low_se"] == pytest.approx(100 * 12 * sd / np.sqrt(3))
    assert stats.loc["equity", "elevated_mean"] == pytest.approx(100 * 12 * -0.01)


def test_summary_sentences_are_computed(outputs_dir: Path) -> None:
    out = load_outputs(outputs_dir)
    sentences = summary_sentences(out)
    assert len(sentences) == 4
    bt = out.backtest_summary
    assert f"{bt.loc['regime_full', 'sharpe']:.2f}" in sentences[2]
    ok = out.robustness_regimes[out.robustness_regimes["status"] == "ok"]
    assert f"of {len(ok)} regime definitions" in sentences[1]


def test_robustness_claim_changes_with_data(outputs_dir: Path) -> None:
    out = load_outputs(outputs_dir)
    regimes = out.robustness_regimes.copy()
    ok = regimes["status"] == "ok"
    regimes.loc[ok, ["top_equity", "top_bond"]] = 0.5  # no definition tilts to real assets
    altered = out.__class__(**{**out.__dict__, "robustness_regimes": regimes})
    assert f"0 of {int(ok.sum())} regime definitions" in summary_sentences(altered)[1]
```

`tests/report_fixtures.py` (shared builder; runs the real pipeline on synthetic data with tiny settings):
```python
"""Build a complete outputs/ directory from synthetic data for report tests."""

from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.backtest import run_backtest, write_backtest_outputs
from inflation_regime.config import Config
from inflation_regime.forecast.walkforward import (
    evaluate_forecasts,
    walk_forward_forecasts,
    write_forecast_outputs,
)
from inflation_regime.pipeline import run_core, write_core_outputs
from inflation_regime.regimes.markov import annualized_inflation_pct
from inflation_regime.robustness import run_robustness, write_robustness_outputs
from inflation_regime.stress import run_horizon_analysis, write_horizon_outputs
from tests.builders import make_config, make_synthetic_panel


def tiny_config(tmp: Path) -> Config:
    raw = make_config(
        tmp / "raw",
        tmp,
        simulation={
            "n_paths": 100, "horizon_months": 12, "n_resamples": 10, "switch_month": 6,
            "replay_start": "1975-01", "replay_end": "1980-12",
        },
    ).model_dump(mode="json")
    raw["forecast"] = {"first_origin": "2005-01", "horizons": [1, 12], "max_arma_order": 1, "n_starts": 2}
    raw["backtest"] = {"first_decision": "2000-01", "hold_months": 36, "n_starts": 2, "n_bootstrap": 200}
    raw["robustness"] = {
        "n_paths": 100, "n_resamples": 10, "absolute_thresholds": [5.0],
        "relative_windows_years": [2], "relative_margins": [0.0], "block_lengths": [3.0],
        "episodes": [["1975-01", "1980-12"]],
    }
    return Config.model_validate(raw)


def build_outputs(out_dir: Path) -> Path:
    cfg = tiny_config(out_dir)
    panel = make_synthetic_panel(480, seed=7)
    core = run_core(panel, cfg)
    write_core_outputs(core, out_dir)
    write_horizon_outputs(run_horizon_analysis(core, cfg), out_dir)
    y = annualized_inflation_pct(panel["inflation"])
    forecasts = walk_forward_forecasts(y, cfg.forecast, cfg.seed)
    write_forecast_outputs(forecasts, evaluate_forecasts(forecasts, cfg.forecast.horizons, 5), out_dir)
    write_backtest_outputs(run_backtest(panel, cfg), out_dir)
    cpi = pd.Series(100.0 * np.exp(panel["inflation"].cumsum()), index=panel.index)
    write_robustness_outputs(run_robustness(core, cpi, cfg), out_dir)
    return out_dir
```

`tests/test_build.py`:
```python
import re
from pathlib import Path

import pytest

from inflation_regime.report.build import (
    FIGURES,
    README_END,
    README_START,
    build_report,
    update_readme_block,
)
from tests.report_fixtures import build_outputs, tiny_config

SECTIONS = [
    "## Summary", "## Question and data", "## Inflation regimes", "## Forecasting inflation",
    "## Simulation design", "## Allocations and their uncertainty", "## Stress tests",
    "## Walk-forward backtest", "## Robustness", "## Limitations", "## Reproduce",
]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[Path]]:
    tmp = tmp_path_factory.mktemp("report")
    out_dir = build_outputs(tmp / "outputs")
    readme = tmp / "README.md"
    readme.write_text("# Project\n\nIntro paragraph.\n\n## Quickstart\n\nsteps\n")
    paths = build_report(out_dir, tmp / "docs", readme, tiny_config(tmp / "outputs"))
    return tmp, readme, paths


def test_report_sections_and_no_missing_values(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, _, _ = built
    text = (tmp / "docs" / "REPORT.md").read_text()
    positions = [text.index(h) for h in SECTIONS]
    assert positions == sorted(positions)
    assert not re.search(r"\bnan\b|\bNone\b|\{\{|\}\}", text)
    assert "BACKTEST.md" in text


def test_every_figure_in_both_themes_and_embedded(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, _, _ = built
    text = (tmp / "docs" / "REPORT.md").read_text()
    for name in FIGURES:
        assert (tmp / "docs" / "figures" / f"{name}.png").exists()
        assert (tmp / "docs" / "figures" / f"{name}-dark.png").exists()
        assert f'srcset="figures/{name}-dark.png"' in text
        assert f'src="figures/{name}.png"' in text


def test_readme_block_inserted_once_and_idempotent(built: tuple[Path, Path, list[Path]]) -> None:
    tmp, readme, _ = built
    first = readme.read_text()
    assert first.count(README_START) == 1 and first.count(README_END) == 1
    assert first.index(README_START) < first.index("## Quickstart")
    build_report(tmp / "outputs", tmp / "docs", readme, tiny_config(tmp / "outputs"))
    assert readme.read_text() == first


def test_update_readme_block_rejects_duplicated_markers() -> None:
    text = f"# T\n\n{README_START}\na\n{README_END}\n{README_START}\nb\n{README_END}\n"
    with pytest.raises(ValueError, match="markers"):
        update_readme_block(text, "x")
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_context.py tests/test_build.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.report.context`).

- [ ] **Step 3: Implement `context.py`**

`src/inflation_regime/report/context.py`:
```python
"""Load pipeline outputs and compute every number, table, and sentence the report shows."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inflation_regime.backtest_report import markdown_table, one_decimal
from inflation_regime.config import Config
from inflation_regime.regimes.moments import effective_sample_size
from inflation_regime.report.style import ASSET_LABELS, ASSET_ORDER, STRATEGY_LABELS

PROXY = "commodity_spot_proxy"
OUTPUT_PRODUCERS: dict[str, str] = {
    "panel.csv": "inflation-regime simulate",
    "regime_summary.csv": "inflation-regime simulate",
    "regime_probabilities_variants.csv": "inflation-regime simulate",
    "regime_variants.csv": "inflation-regime simulate",
    "vol_driven_months.csv": "inflation-regime simulate",
    "horizon_allocations.csv": "inflation-regime simulate",
    "resampled_allocations.csv": "inflation-regime simulate",
    "regime_difference.csv": "inflation-regime simulate",
    "stress_metrics.csv": "inflation-regime simulate",
    "fan_charts.csv": "inflation-regime simulate",
    "uncertainty_decomposition.csv": "inflation-regime simulate",
    "student_t_df.csv": "inflation-regime simulate",
    "run_diagnostics.csv": "inflation-regime simulate",
    "forecast_accuracy.csv": "inflation-regime forecast",
    "forecast_dm.csv": "inflation-regime forecast",
    "forecast_pit.csv": "inflation-regime forecast",
    "backtest_returns.csv": "inflation-regime backtest",
    "backtest_summary.csv": "inflation-regime backtest",
    "backtest_sharpe_tests.csv": "inflation-regime backtest",
    "backtest_period_performance.csv": "inflation-regime backtest",
    "backtest_weights.csv": "inflation-regime backtest",
    "robustness_regimes.csv": "inflation-regime robustness",
    "robustness_sensitivity.csv": "inflation-regime robustness",
}
_INDEX: dict[str, list[int] | int] = {
    "regime_summary.csv": 0, "regime_probabilities_variants.csv": 0, "regime_variants.csv": 0,
    "vol_driven_months.csv": 0, "panel.csv": 0, "horizon_allocations.csv": [0, 1],
    "resampled_allocations.csv": [0, 1, 2], "regime_difference.csv": [0, 1],
    "stress_metrics.csv": [0, 1, 2, 3], "fan_charts.csv": [0, 1, 2, 3],
    "uncertainty_decomposition.csv": [0, 1], "student_t_df.csv": 0, "run_diagnostics.csv": 0,
    "forecast_accuracy.csv": [0, 1], "forecast_dm.csv": 0, "forecast_pit.csv": [0, 1, 2],
    "backtest_returns.csv": 0, "backtest_summary.csv": 0, "backtest_sharpe_tests.csv": [0, 1],
    "backtest_period_performance.csv": [0, 1], "backtest_weights.csv": [0, 1],
    "robustness_regimes.csv": 0, "robustness_sensitivity.csv": [0, 1],
}
_DATED = {"panel.csv", "regime_probabilities_variants.csv", "vol_driven_months.csv", "backtest_returns.csv"}


class ReportInputError(FileNotFoundError):
    """A pipeline output the report needs is missing."""


@dataclass(frozen=True)
class Outputs:
    panel: pd.DataFrame
    regime_summary: pd.DataFrame
    regime_probabilities_variants: pd.DataFrame
    regime_variants: pd.DataFrame
    vol_driven_months: pd.DataFrame
    horizon_allocations: pd.DataFrame
    resampled_allocations: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty_decomposition: pd.DataFrame
    student_t_df: pd.DataFrame
    run_diagnostics: pd.DataFrame
    forecast_accuracy: pd.DataFrame
    forecast_dm: pd.DataFrame
    forecast_pit: pd.DataFrame
    backtest_returns: pd.DataFrame
    backtest_summary: pd.DataFrame
    backtest_sharpe_tests: pd.DataFrame
    backtest_period_performance: pd.DataFrame
    backtest_weights: pd.DataFrame
    robustness_regimes: pd.DataFrame
    robustness_sensitivity: pd.DataFrame


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns=lambda c: str(c).replace(PROXY, "commodity"))
    return out.rename(index={PROXY: "commodity"})


def load_outputs(out_dir: Path) -> Outputs:
    frames: dict[str, pd.DataFrame] = {}
    for name, command in OUTPUT_PRODUCERS.items():
        path = out_dir / name
        if not path.exists():
            raise ReportInputError(f"{path} is missing; run `{command}` first")
        frame = pd.read_csv(path, index_col=_INDEX[name], parse_dates=name in _DATED)
        frames[name.removesuffix(".csv")] = _normalize(frame)
    return Outputs(**frames)


def regime_return_stats(panel: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    common = panel.index.intersection(probs.index)
    rows: dict[str, dict[str, float]] = {}
    for asset in ASSET_ORDER:
        real = (panel.loc[common, asset] - panel.loc[common, "inflation"]).to_numpy(dtype=float)
        row: dict[str, float] = {}
        for regime in ("low", "elevated"):
            w = probs.loc[common, regime].to_numpy(dtype=float)
            mean = float(np.average(real, weights=w))
            sd = float(np.sqrt(np.average((real - mean) ** 2, weights=w)))
            row[f"{regime}_mean"] = 100 * 12 * mean
            row[f"{regime}_se"] = 100 * 12 * sd / np.sqrt(effective_sample_size(w))
        rows[asset] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def _pct(x: float) -> str:
    return f"{one_decimal(100 * x)}%"


def _weights_text(row: pd.Series) -> str:
    return ", ".join(f"{ASSET_LABELS[a].lower()} {_pct(float(row[a]))}" for a in ASSET_ORDER if a in row)


def summary_sentences(outputs: Outputs) -> list[str]:
    panel = outputs.panel
    summary = outputs.regime_summary
    variants = outputs.regime_variants
    elevated_months = int((outputs.regime_probabilities_variants["full"] > 0.5).sum())
    vol_driven = len(outputs.vol_driven_months)
    s1 = (
        f"Over {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m}, a 2-state Markov-switching model "
        f"splits US inflation into a low regime (mean {one_decimal(summary.loc['low', 'mean_inflation_pct'])}%) "
        f"and an elevated regime (mean {one_decimal(summary.loc['elevated', 'mean_inflation_pct'])}%), "
        f"and the elevated state is partly a volatility regime: {vol_driven} of its "
        f"{elevated_months} months are elevated only because of volatility (BIC "
        f"{variants.loc['full', 'bic']:.0f} for mean + variance switching vs "
        f"{variants.loc['mean_only', 'bic']:.0f} for mean-only)."
    )
    ok = outputs.robustness_regimes[outputs.robustness_regimes["status"] == "ok"]
    real_tilt = int(((ok["top_equity"] + ok["top_bond"]) < 0.5).sum())
    elevated = outputs.horizon_allocations.loc[("full", "elevated")]
    horizon = outputs.horizon_allocations.loc[("full", "horizon")]
    s2 = (
        f"In the elevated regime the optimizer moves into real assets ({_weights_text(elevated)}); "
        f"real assets take most of the elevated-regime portfolio under {real_tilt} of {len(ok)} "
        f"regime definitions tested, while the realistic 5-year mix stays close to regime-blind "
        f"({_weights_text(horizon)})."
    )
    bt = outputs.backtest_summary
    test = outputs.backtest_sharpe_tests.loc[("regime_full", "60_40")]
    s3 = (
        f"Out of sample ({outputs.backtest_returns.index[0]:%Y} to {outputs.backtest_returns.index[-1]:%Y}), "
        f"the regime-aware strategy's Sharpe ratio was {bt.loc['regime_full', 'sharpe']:.2f} against "
        f"{bt.loc['60_40', 'sharpe']:.2f} for 60/40 (p = {test['p_value']:.2f}), with a maximum "
        f"drawdown of {_pct(bt.loc['regime_full', 'max_drawdown'])} against "
        f"{_pct(bt.loc['60_40', 'max_drawdown'])} and a real return of "
        f"{_pct(bt.loc['regime_full', 'ann_real_return'])} against {_pct(bt.loc['60_40', 'ann_real_return'])}."
    )
    dm = outputs.forecast_dm
    arima_wins = [int(h) for h in dm.index if dm.loc[h, "more_accurate"] == "arima"]
    ms_wins = [int(h) for h in dm.index if dm.loc[h, "more_accurate"] == "ms"]
    s4 = (
        f"As a forecaster the Markov-switching model does not beat ARIMA: ARIMA is significantly "
        f"more accurate at {len(arima_wins)} of {len(dm)} horizons "
        f"({', '.join(f'{h}m' for h in arima_wins) or 'none'}), the Markov-switching model at "
        f"{len(ms_wins)}."
    )
    return [s1, s2, s3, s4]


def _figure(name: str, alt: str) -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="figures/{name}-dark.png">\n'
        f'  <img alt="{alt}" src="figures/{name}.png">\n'
        "</picture>"
    )


def _asset_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].rename(columns=lambda c: ASSET_LABELS.get(c, c))


def build_context(outputs: Outputs, cfg: Config) -> dict[str, Any]:
    o = outputs
    ok = o.robustness_regimes[o.robustness_regimes["status"] == "ok"]
    failed = o.robustness_regimes[o.robustness_regimes["status"] != "ok"]
    assets = [a for a in ASSET_ORDER if a in o.horizon_allocations.columns]
    stress_rows = o.stress_metrics.loc[
        [i for i in o.stress_metrics.index if i[0] == "full" and i[1] == "parametric"
         and i[2] in ("model", "all_elevated")]
    ][["ann_real_return_median", "sharpe", "cvar95_real_horizon_return", "prob_real_loss"]]
    replay = o.stress_metrics.loc[
        [i for i in o.stress_metrics.index if i[0] == "full" and i[2] == "replay_1970s"]
    ][["ann_real_return_median", "sharpe", "cvar95_real_horizon_return", "prob_real_loss"]]
    episode_cols = [c for c in o.robustness_regimes.columns if c.startswith("share_top_")]
    return {
        "summary": summary_sentences(o),
        "sample_start": f"{o.panel.index[0]:%Y-%m}",
        "sample_end": f"{o.panel.index[-1]:%Y-%m}",
        "n_months": len(o.panel),
        "imputed_months": ", ".join(cfg.data.cpi_impute_months) or "none",
        "seed": cfg.seed,
        "sim": cfg.simulation,
        "bt": cfg.backtest,
        "forecast": cfg.forecast,
        "fig": {name: _figure(name, alt) for name, alt in (
            ("regime_timeline", "Inflation and the probability of the elevated regime"),
            ("regime_returns", "Asset real returns by regime"),
            ("allocations_by_regime", "Portfolio weights by regime with resampled intervals"),
            ("fan_chart", "Five-year real wealth fan charts"),
            ("forecast_accuracy", "Forecast RMSE by horizon"),
            ("pit_histograms", "PIT histograms"),
            ("backtest", "Backtest growth and drawdowns"),
            ("robustness_allocations", "Horizon portfolio under each regime definition"),
            ("uncertainty", "Five-year outcome spread with and without parameter uncertainty"),
        )},
        "regime_summary_table": markdown_table(o.regime_summary),
        "regime_variants_table": markdown_table(o.regime_variants[["llf", "bic", "mean_low_pct", "mean_elevated_pct", "sd_low_pct", "sd_elevated_pct", "elevated_share"]]),
        "regime_returns_table": markdown_table(regime_return_stats(o.panel, pd.DataFrame({"low": 1 - o.regime_probabilities_variants["full"], "elevated": o.regime_probabilities_variants["full"]}))),
        "vol_driven": len(o.vol_driven_months),
        "episode_table": markdown_table(o.robustness_regimes.loc[ok.index, episode_cols]),
        "forecast_accuracy_table": markdown_table(o.forecast_accuracy),
        "forecast_dm_table": markdown_table(o.forecast_dm),
        "df_table": markdown_table(o.student_t_df),
        "uncertainty_table": markdown_table(o.uncertainty_decomposition),
        "diagnostics_table": markdown_table(o.run_diagnostics),
        "horizon_table": markdown_table(_asset_frame(o.horizon_allocations, [*assets, "status"])),
        "difference_table": markdown_table(o.regime_difference),
        "stress_table": markdown_table(stress_rows),
        "replay_table": markdown_table(replay),
        "backtest_table": markdown_table(o.backtest_summary.rename(index=STRATEGY_LABELS)),
        "backtest_tests_table": markdown_table(o.backtest_sharpe_tests),
        "robustness_table": markdown_table(
            o.robustness_regimes.loc[ok.index, ["elevated_share", "current_top_prob", *[f"horizon_{a}" for a in assets], "regime_dependent_assets"]]
        ),
        "sensitivity_table": markdown_table(o.robustness_sensitivity[[f"horizon_{a}" for a in assets] + ["real_return_median", "sharpe", "prob_real_loss"]]),
        "failed_definitions": ", ".join(f"`{d}`" for d in failed.index) or "none",
        "n_definitions": len(o.robustness_regimes),
        "n_ok": len(ok),
    }
```

Every long line will be wrapped by `ruff format`. If it leaves a line over 100 characters, split the expression into a local variable.

- [ ] **Step 4: Implement the template**

`src/inflation_regime/report/templates/REPORT.md.j2` (layout plus fixed methodology prose; every number is a context variable):
```jinja
# Inflation Regimes and Portfolio Allocation

Generated by `inflation-regime report` from `outputs/*.csv` — do not edit by hand.
Sample: **{{ sample_start }} to {{ sample_end }}** ({{ n_months }} months). Seed {{ seed }}.

## Summary

{% for sentence in summary %}- {{ sentence }}
{% endfor %}

## Question and data

What mix of US equities, 10-year Treasuries, gold, and commodities is Sharpe-optimal when
inflation is low versus elevated, and over a realistic 5-year horizon starting today — and
are the differences larger than estimation noise?

| Series | Source | Sampling |
|---|---|---|
| CPI-U (seasonally adjusted) | FRED `CPIAUCSL` | monthly |
| US equities, 1-month T-bill | Ken French Data Library | month-end returns |
| 10Y Treasury | FRED `DGS10` → par-bond total return | last trading day of month |
| Gold | Daily LBMA fixes via GoldPrice.com (CC BY 4.0) | last fix of month |
| Commodities (proxy) | World Bank Pink Sheet `Total Index` | monthly-average spot index |

Months with unpublished CPI, filled by geometric interpolation: {{ imputed_months }}.

## Inflation regimes

A 2-state Markov-switching model of monthly annualized CPI inflation, with switching mean
and variance, fitted from multiple random starts.

{{ fig.regime_timeline }}

{{ regime_summary_table }}

Nested variants show what the regimes key on (lower BIC is better):

{{ regime_variants_table }}

{{ vol_driven }} months are elevated under the full model but not under the mean-only model —
the elevated state partly measures inflation *volatility*.

Share of months each definition places in its top regime during the reference episodes:

{{ episode_table }}

{{ fig.regime_returns }}

Annualized real returns (%) by regime, probability-weighted, with standard errors:

{{ regime_returns_table }}

## Forecasting inflation

Walk-forward from {{ forecast.first_origin }}: ARIMA (order by AIC) against the
Markov-switching mixture, re-estimated annually and re-filtered monthly on data available at
each origin. Diebold-Mariano uses the rectangular long-run variance with the
Harvey-Leybourne-Newbold correction (positive = Markov-switching more accurate).

{{ fig.forecast_accuracy }}

{{ forecast_accuracy_table }}

{{ forecast_dm_table }}

{{ fig.pit_histograms }}

## Simulation design

{{ sim.n_paths }} paths × {{ sim.horizon_months }} months per regime model. Paths start from
today's filtered regime probabilities; each path draws its own transition matrix and regime
moments ({{ sim.n_resamples }} block-bootstrap re-estimates, mean block {{ sim.block_length }}
months). Returns come from a regime-conditional multivariate Student-t (one pooled degrees of
freedom) and, as a check, a regime-conditional historical block bootstrap.

{{ df_table }}

{{ fig.uncertainty }}

{{ uncertainty_table }}

{{ diagnostics_table }}

## Allocations and their uncertainty

{{ fig.allocations_by_regime }}

Point allocations (long-only maximum Sharpe):

{{ horizon_table }}

Elevated minus low weight, with the 90% bootstrap interval; an asset is regime-dependent only
when the interval excludes zero:

{{ difference_table }}

## Stress tests

{{ fig.fan_chart }}

Five-year outcomes under the model scenario and a persistent elevated regime (full model,
Student-t engine):

{{ stress_table }}

1970s historical replay (bootstrap engine):

{{ replay_table }}

## Walk-forward backtest

The backtest is documented in full — protocol, look-ahead safeguards, statistics, decision
log, and limitations — in **[BACKTEST.md](BACKTEST.md)**. Decisions every
{{ bt.hold_months }} months from {{ bt.first_decision }}, with a {{ bt.signal_lag_months }}-month
CPI release lag.

{{ fig.backtest }}

{{ backtest_table }}

{{ backtest_tests_table }}

## Robustness

{{ n_ok }} of {{ n_definitions }} regime definitions estimated successfully (failed:
{{ failed_definitions }}).

{{ fig.robustness_allocations }}

{{ robustness_table }}

Simulation-setting sensitivity for the primary model (common random numbers):

{{ sensitivity_table }}

## Limitations

- Resampling re-estimates regime moments but does not refit the Markov-switching model per
  resample; regime-difference intervals condition on the point fit and are likely too narrow.
- Commodities are a monthly-average spot price index, not an investable return.
- The Markov-switching "elevated" regime partly tracks inflation volatility, not only level.
- Forecast PIT tests assume independence although multi-step forecasts overlap; predictive
  spreads exclude parameter uncertainty; months with interpolated CPI enter the forecasts.
- Volatility and Sharpe in the simulations pool paths and months (including parameter
  dispersion); the effective bootstrap block is shorter than configured because blocks end at
  regime boundaries.
- The backtest uses the latest CPI vintage (the release lag covers timing, not revisions),
  ignores transaction costs, reports nominal drawdowns, and the model family was chosen with
  full-sample knowledge. See [BACKTEST.md](BACKTEST.md) for its full limitations.

## Reproduce

```bash
uv sync
uv run inflation-regime fetch   # only if data/raw is missing
uv run inflation-regime all     # simulate, forecast, backtest, robustness, report
```
```

- [ ] **Step 5: Implement `build.py`**

`src/inflation_regime/report/build.py`:
```python
"""Render figures, docs/REPORT.md, and the README summary block from pipeline outputs."""

import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from matplotlib.figure import Figure

from inflation_regime.config import Config
from inflation_regime.report import figures
from inflation_regime.report.context import Outputs, build_context, load_outputs, regime_return_stats
from inflation_regime.report.style import Theme, save_figure

README_START = "<!-- report:summary:start -->"
README_END = "<!-- report:summary:end -->"
TEMPLATES = Path(__file__).parent / "templates"
FIGURES = (
    "regime_timeline", "regime_returns", "allocations_by_regime", "fan_chart",
    "forecast_accuracy", "pit_histograms", "backtest", "robustness_allocations", "uncertainty",
)


def update_readme_block(text: str, block: str) -> str:
    starts, ends = text.count(README_START), text.count(README_END)
    if starts > 1 or ends > 1 or starts != ends:
        raise ValueError("README summary markers are duplicated or unbalanced")
    section = f"{README_START}\n{block.strip()}\n{README_END}"
    if starts == 1:
        before = text[: text.index(README_START)]
        after = text[text.index(README_END) + len(README_END) :]
        return before + section + after
    paragraphs = text.split("\n\n")
    insert_at = 2 if len(paragraphs) > 2 else len(paragraphs)
    return "\n\n".join([*paragraphs[:insert_at], section, *paragraphs[insert_at:]])


def _uncertainty_figure(frame: pd.DataFrame) -> Callable[[Theme], Figure]:
    def build(theme: Theme) -> Figure:
        import matplotlib.pyplot as plt

        models = list(dict.fromkeys(frame.index.get_level_values("model")))
        settings = ["shocks_only", "with_parameter_uncertainty"]
        fig, ax = plt.subplots(figsize=(7, 1.0 + 0.6 * len(models) * 2))
        y = 0
        ticks, labels = [], []
        for model in models:
            for j, setting in enumerate(settings):
                if (model, setting) not in frame.index:
                    continue
                row = frame.loc[(model, setting)]
                ax.hlines(y, row["p05"], row["p95"], color=theme.series[j], linewidth=3)
                ax.plot(row["p50"], y, "o", color=theme.series[j], markersize=6,
                        markeredgecolor=theme.surface, markeredgewidth=1.5)
                ticks.append(y)
                labels.append(f"{model}: {setting.replace('_', ' ')}")
                y += 1
            y += 0.5
        ax.set_yticks(ticks, labels)
        ax.grid(axis="y", visible=False)
        ax.axvline(1.0, color=theme.axis, linewidth=0.8)
        ax.set_xlabel("5-year real wealth: 5th–95th percentile and median")
        ax.set_title("How much of the outcome spread is parameter uncertainty?")
        return fig

    return build


def _figure_builders(o: Outputs) -> dict[str, Callable[[Theme], Figure]]:
    yoy = 100.0 * o.panel["inflation"].rolling(12).sum().map(math.expm1)
    probs = o.regime_probabilities_variants[[c for c in ("full", "mean_only") if c in o.regime_probabilities_variants]]
    stats = regime_return_stats(
        o.panel,
        pd.DataFrame({"low": 1 - probs["full"], "elevated": probs["full"]}),
    )
    point = o.horizon_allocations.drop(columns="status")
    intervals = o.resampled_allocations[["lower", "upper"]]
    fans = o.fan_charts.xs(("full", "parametric"), level=("model", "engine"))
    ok = o.robustness_regimes[o.robustness_regimes["status"] == "ok"]
    robust = ok[[c for c in ok.columns if c.startswith("horizon_")]].rename(
        columns=lambda c: c.removeprefix("horizon_")
    )
    return {
        "regime_timeline": lambda t: figures.regime_timeline(yoy.dropna(), probs, t),
        "regime_returns": lambda t: figures.regime_returns(stats, t),
        "allocations_by_regime": lambda t: figures.allocations_by_regime(point, intervals, t),
        "fan_chart": lambda t: figures.fan_chart(fans, ["horizon", "60_40"], t),
        "forecast_accuracy": lambda t: figures.forecast_accuracy(o.forecast_accuracy, t),
        "pit_histograms": lambda t: figures.pit_histograms(o.forecast_pit, t),
        "backtest": lambda t: figures.backtest_chart(o.backtest_returns, t),
        "robustness_allocations": lambda t: figures.robustness_allocations(robust, t),
        "uncertainty": _uncertainty_figure(o.uncertainty_decomposition),
    }


def build_report(out_dir: Path, docs_dir: Path, readme: Path, cfg: Config) -> list[Path]:
    outputs = load_outputs(out_dir)
    figure_dir = docs_dir / "figures"
    paths: list[Path] = []
    for name, build in _figure_builders(outputs).items():
        paths.extend(save_figure(build, figure_dir, name))
    context = build_context(outputs, cfg)
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )
    report = docs_dir / "REPORT.md"
    report.write_text(env.get_template("REPORT.md.j2").render(**context))
    paths.append(report)
    block = "\n".join(f"- {s}" for s in context["summary"])
    block += "\n\nFull write-up: [docs/REPORT.md](docs/REPORT.md) · backtest: [docs/BACKTEST.md](docs/BACKTEST.md)"
    readme.write_text(update_readme_block(readme.read_text(), block))
    paths.append(readme)
    return paths
```

- [ ] **Step 6: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_context.py tests/test_build.py -q 2>&1 | tail -3`
Expected: all passed. `build_outputs` runs the full pipeline on synthetic data with tiny settings, which takes tens of seconds.

- [ ] **Step 7: Lint, type-check, commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
git add src/inflation_regime/report tests/test_context.py tests/test_build.py tests/report_fixtures.py
git commit -m "feat: render docs/REPORT.md and the README summary from pipeline outputs" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: `report` and `all` commands, real render, visual review

**Files:**
- Modify: `src/inflation_regime/cli.py`, `README.md`
- Create (generated): `docs/REPORT.md`, `docs/figures/*.png`

**Interfaces:**
- Consumes: `build_report` (Task 4), the existing `simulate`, `forecast`, `backtest` and `robustness` commands.
- Produces:
  - CLI `report(config, docs: Path = Path("docs"), readme: Path = Path("README.md"))`.
  - CLI `all(config)`: runs simulate → forecast → backtest → robustness → report, in that order, using the default report locations.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_build.py`:
```python
def test_cli_report_and_missing_outputs(tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from inflation_regime.cli import app

    out_dir = build_outputs(tmp_path / "outputs")
    cfg = tiny_config(out_dir)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    readme = tmp_path / "README.md"
    readme.write_text("# P\n\nIntro.\n")
    args = ["report", "--config", str(path), "--docs", str(tmp_path / "docs"), "--readme", str(readme)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "docs" / "REPORT.md").exists()
    (out_dir / "forecast_dm.csv").unlink()
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "inflation-regime forecast" in str(result.exception)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_build.py -q -k cli`
Expected: FAIL (no `report` command).

- [ ] **Step 3: Implement**

Append to `src/inflation_regime/cli.py` (with import `from inflation_regime.report.build import build_report`):
```python
@app.command()
def report(
    config: ConfigOption = DEFAULT_CONFIG,
    docs: Annotated[Path, typer.Option(help="Docs directory for REPORT.md and figures.")] = Path("docs"),
    readme: Annotated[Path, typer.Option(help="README with the summary markers.")] = Path("README.md"),
) -> None:
    """Render figures, docs/REPORT.md, and the README summary from outputs/."""
    cfg = load_config(config)
    paths = build_report(cfg.output_dir, docs, readme, cfg)
    typer.echo(f"wrote {len(paths)} files; report -> {docs / 'REPORT.md'}")


@app.command(name="all")
def run_all(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Run the full pipeline: simulate, forecast, backtest, robustness, then report."""
    simulate(config)
    forecast(config)
    backtest(config, Path("docs/BACKTEST.md"))
    robustness(config)
    report(config, Path("docs"), Path("README.md"))
```

In `README.md`, add the Quickstart line after the `robustness` line:
```bash
uv run inflation-regime all         # everything above, then figures + docs/REPORT.md
```

- [ ] **Step 4: Run tests, lint, type-check**

```bash
set -o pipefail; uv run pytest -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
```

- [ ] **Step 5: Render on real data and look at every figure**

Run: `uv run inflation-regime report` (the outputs from Plans 2–3 are current; use `uv run inflation-regime all` if any are stale).

Then open **every** figure in both themes (`docs/figures/*.png` and `*-dark.png`) and check each against the dataviz anti-patterns:
- No label collisions or clipped text.
- Legends are present and readable.
- Dark images show light ink on the dark surface.
- Bars have gaps.
- No dual axes.
- The robustness chart's rows are legible.

Read `docs/REPORT.md` and the README block as a reviewer would: every sentence must be true for these numbers. Fix rendering problems in `figures.py` or the template, never by editing generated files.

- [ ] **Step 6: Commit**

```bash
git add src/inflation_regime/cli.py README.md docs/REPORT.md docs/figures tests/test_build.py
git commit -m "feat: add report and all commands; render docs/REPORT.md and figures" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
