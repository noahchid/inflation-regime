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
        probs.index,
        0.0,
        probs[first].to_numpy(),
        color=theme.series[0],
        alpha=AREA_ALPHA,
        linewidth=0,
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
            means,
            y + offset,
            xerr=errors,
            fmt="o",
            color=theme.series[slot],
            ecolor=theme.series[slot],
            elinewidth=1.2,
            markersize=6,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
            capsize=0,
            label=label,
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
            lows = np.array(
                [intervals.loc[(model, q, asset), "lower"] for q in questions], dtype=float
            )
            highs = np.array(
                [intervals.loc[(model, q, asset), "upper"] for q in questions], dtype=float
            )
            positions = x - 0.4 + width * (j + 0.5)
            ax.bar(
                positions,
                heights,
                width=width * 0.88,
                color=asset_color(theme, asset),
                label=ASSET_LABELS[asset],
                linewidth=0,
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
    fig, axes = plt.subplots(
        1, len(portfolios), figsize=(5.2 * len(portfolios), 3.6), sharey=True, squeeze=False
    )
    for ax, portfolio in zip(axes[0], portfolios, strict=True):
        frame = fans.loc[portfolio]
        years = frame.index.to_numpy(dtype=float) / 12.0
        color = theme.series[0]
        ax.fill_between(
            years, frame["q05"], frame["q95"], color=color, alpha=AREA_ALPHA, linewidth=0
        )
        ax.fill_between(
            years, frame["q25"], frame["q75"], color=color, alpha=2.2 * AREA_ALPHA, linewidth=0
        )
        ax.plot(years, frame["q50"], color=color, linewidth=LINE_WIDTH)
        ax.axhline(1.0, color=theme.axis, linewidth=0.8)
        ax.set_title(PORTFOLIO_LABELS.get(portfolio, portfolio))
        ax.set_xlabel("Years ahead")
    axes[0][0].set_ylabel("Real wealth (start = 1): median, 25–75% and 5–95% bands")
    return fig
