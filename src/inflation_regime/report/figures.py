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
    STRATEGY_ORDER,
    Theme,
    asset_color,
    strategy_color,
)

MODEL_LABELS = {
    "full": "Full MS (mean + variance switch)",
    "mean_only": "Mean-only MS",
    "variance_only": "Variance-only MS",
}
QUESTION_LABELS = {
    "low": "Low\nregime",
    "elevated": "Elevated\nregime",
    "static": "Static\n(no regimes)",
    "horizon": "5-year\nhorizon",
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
    # A single reference series in ink, so blue keeps one meaning (the full MS probability).
    top.plot(yoy.index, yoy.to_numpy(), color=theme.ink_secondary, linewidth=LINE_WIDTH)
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
    bottom.legend(loc="upper left", bbox_to_anchor=(0.0, -0.16), ncols=len(probs.columns))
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
    ax.set_xlabel("Annualized mean log real return (%), ± 2 standard errors")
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
    axes[0][0].set_ylabel("Portfolio weight")
    fig.text(
        0.01,
        -0.06,
        "Bars: point estimates. Lines: 90% resampled intervals.",
        color=theme.muted,
        fontsize=8,
        ha="left",
    )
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
    axes[0][0].set_ylabel("Real wealth (start = 1)")
    fig.text(
        0.01,
        -0.06,
        "Line: median path. Bands: 25–75% and 5–95% of simulated paths.",
        color=theme.muted,
        fontsize=8,
        ha="left",
    )
    return fig


FORECAST_LABELS = {"arima": "ARIMA (baseline)", "ms": "Markov-switching mixture"}


def forecast_accuracy(accuracy: pd.DataFrame, theme: Theme) -> Figure:
    horizons = list(dict.fromkeys(accuracy.index.get_level_values("horizon")))
    models = [m for m in ("arima", "ms") if m in accuracy.index.get_level_values("model")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(horizons))
    group = 0.45  # keep bars thin; the band's leftover is air
    width = group / len(models)
    for j, model in enumerate(models):
        values = [float(accuracy.loc[(h, model), "rmse"]) for h in horizons]
        ax.bar(
            x - group / 2 + width * (j + 0.5),
            values,
            width=width * 0.88,
            color=theme.series[j],
            label=FORECAST_LABELS[model],
            linewidth=0,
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
        len(models),
        len(horizons),
        figsize=(3.2 * len(horizons), 2.4 * len(models)),
        sharex=True,
        squeeze=False,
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
        x=0.01,
        ha="left",
        color=theme.ink,
        fontsize=11,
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
            growth.index,
            growth.to_numpy(),
            color=strategy_color(theme, strategy),
            linewidth=LINE_WIDTH if strategy in ("regime_full", "60_40") else 1.1,
            label=STRATEGY_LABELS[strategy],
        )
    top.set_yscale("log")
    top.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    top.yaxis.set_minor_locator(mticker.NullLocator())
    top.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    top.set_xlim(returns.index[0], returns.index[-1])
    top.set_ylabel("Growth of 1 (log scale)")
    top.set_title("Walk-forward backtest: growth of 1 and drawdowns")
    top.legend(loc="upper left", ncols=2)
    for strategy in ("regime_full", "60_40"):
        if strategy not in returns.columns:
            continue
        wealth = (1.0 + returns[strategy]).cumprod()
        drawdown = wealth / wealth.cummax().clip(lower=1.0) - 1.0
        color = strategy_color(theme, strategy)
        bottom.fill_between(
            drawdown.index, drawdown.to_numpy(), 0.0, color=color, alpha=AREA_ALPHA, linewidth=0
        )
        bottom.plot(
            drawdown.index,
            drawdown.to_numpy(),
            color=color,
            linewidth=1.2,
            label=STRATEGY_LABELS[strategy],
        )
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
            definitions,
            values,
            left=left,
            height=0.62,
            color=asset_color(theme, asset),
            edgecolor=theme.surface,
            linewidth=1.5,
            label=ASSET_LABELS[asset],
        )
        left += values
    ax.set_xlim(0.0, 1.0)
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("5-year horizon-optimal weight")
    ax.set_title("Horizon-optimal portfolio under each regime definition", pad=28)
    ax.legend(loc="lower left", ncols=len(assets), bbox_to_anchor=(0.0, 1.0))
    return fig
