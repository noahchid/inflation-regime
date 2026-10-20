"""Render figures, docs/REPORT.md, and the README summary block from pipeline outputs."""

import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from matplotlib.figure import Figure

from inflation_regime.config import Config
from inflation_regime.report import figures
from inflation_regime.report.context import (
    NO_DEFINITIONS,
    Outputs,
    build_context,
    check_config,
    load_outputs,
    regime_return_stats,
)
from inflation_regime.report.style import Theme, save_figure

README_START = "<!-- report:summary:start -->"
README_END = "<!-- report:summary:end -->"
TEMPLATES = Path(__file__).parent / "templates"
FIGURES = (
    "regime_timeline",
    "regime_returns",
    "allocations_by_regime",
    "fan_chart",
    "forecast_accuracy",
    "pit_histograms",
    "backtest",
    "robustness_allocations",
    "uncertainty",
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
        y = 0.0
        ticks, labels = [], []
        for model in models:
            for j, setting in enumerate(settings):
                if (model, setting) not in frame.index:
                    continue
                row = frame.loc[(model, setting)]
                ax.hlines(y, row["p05"], row["p95"], color=theme.series[j], linewidth=3)
                ax.plot(
                    row["p50"],
                    y,
                    "o",
                    color=theme.series[j],
                    markersize=6,
                    markeredgecolor=theme.surface,
                    markeredgewidth=1.5,
                )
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


def _message_figure(message: str, theme: Theme) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 1.2))
    ax.axis("off")
    ax.text(0.0, 0.5, message, color=theme.ink_secondary, fontsize=10, va="center")
    return fig


def _figure_builders(o: Outputs) -> dict[str, Callable[[Theme], Figure]]:
    yoy = 100.0 * o.panel["inflation"].rolling(12).sum().map(math.expm1)
    probs = o.regime_probabilities_variants[
        [c for c in ("full", "mean_only") if c in o.regime_probabilities_variants]
    ]
    stats = regime_return_stats(
        o.panel,
        pd.DataFrame({"low": 1 - probs["full"], "elevated": probs["full"]}),
    )
    point = o.horizon_allocations.drop(columns="status")
    intervals = o.resampled_allocations[["lower", "upper"]]
    fans = pd.DataFrame(o.fan_charts.xs(("full", "parametric"), level=("model", "engine")))
    ok = o.robustness_regimes[o.robustness_regimes["status"] == "ok"]
    robust = ok[[c for c in ok.columns if c.startswith("horizon_")]].rename(
        columns=lambda c: c.removeprefix("horizon_")
    )

    def robustness_figure(theme: Theme) -> Figure:
        if robust.empty:
            return _message_figure(NO_DEFINITIONS, theme)
        return figures.robustness_allocations(robust, theme)

    return {
        "regime_timeline": lambda t: figures.regime_timeline(yoy.dropna(), probs, t),
        "regime_returns": lambda t: figures.regime_returns(stats, t),
        "allocations_by_regime": lambda t: figures.allocations_by_regime(point, intervals, t),
        "fan_chart": lambda t: figures.fan_chart(fans, ["horizon", "60_40"], t),
        "forecast_accuracy": lambda t: figures.forecast_accuracy(o.forecast_accuracy, t),
        "pit_histograms": lambda t: figures.pit_histograms(o.forecast_pit, t),
        "backtest": lambda t: figures.backtest_chart(o.backtest_returns, t),
        "robustness_allocations": robustness_figure,
        "uncertainty": _uncertainty_figure(o.uncertainty_decomposition),
    }


def build_report(out_dir: Path, docs_dir: Path, readme: Path, cfg: Config) -> list[Path]:
    outputs = load_outputs(out_dir)
    check_config(outputs, cfg)
    # Build every number first, so a failure never leaves new figures beside a stale report.
    context = build_context(outputs, cfg)
    figure_dir = docs_dir / "figures"
    paths: list[Path] = []
    for name, build in _figure_builders(outputs).items():
        paths.extend(save_figure(build, figure_dir, name))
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
    block += (
        "\n\nFull write-up: [docs/REPORT.md](docs/REPORT.md) · "
        "backtest: [docs/BACKTEST.md](docs/BACKTEST.md)"
    )
    readme.write_text(update_readme_block(readme.read_text(), block))
    paths.append(readme)
    return paths
