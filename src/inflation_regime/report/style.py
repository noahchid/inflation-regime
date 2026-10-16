"""Chart tokens and themes (validated reference palette; light and dark selected)."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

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
        with plt.rc_context(cast(Any, rc_params(theme))):
            fig = build(theme)
            fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths
