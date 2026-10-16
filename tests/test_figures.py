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
        {
            "low_mean": [5.0, 2.0, 1.0, 0.5],
            "low_se": [1.0] * 4,
            "elevated_mean": [-1.0, -3.0, 6.0, 4.0],
            "elevated_se": [2.0] * 4,
        },
        index=ASSETS,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = regime_returns(stats, LIGHT)
    ax = fig.axes[0]
    assert ax.get_legend() is not None
    assert ax.get_yticklabels()[0].get_text() == "US equities"


def _alloc_frames(models: list[str], assets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    questions = ["low", "elevated", "static", "horizon"]
    point = pd.DataFrame(
        np.full((len(models) * 4, len(assets)), 1 / len(assets)),
        index=pd.MultiIndex.from_product([models, questions], names=["model", "question"]),
        columns=assets,
    )
    idx = pd.MultiIndex.from_product(
        [models, questions, assets], names=["model", "question", "asset"]
    )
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
            rows.append(
                {
                    "portfolio": portfolio,
                    "month": m,
                    "q05": 0.9,
                    "q25": 1.0,
                    "q50": 1.0 + m / 600,
                    "q75": 1.1,
                    "q95": 1.3,
                }
            )
    fans = pd.DataFrame(rows).set_index(["portfolio", "month"])
    with plt.rc_context(rc_params(LIGHT)):
        fig = fan_chart(fans, ["horizon", "60_40"], LIGHT)
    assert len(fig.axes) == 2
    _no_dual_axes(fig)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()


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
        mcolors.to_hex(LIGHT.series[0]),
        mcolors.to_hex(LIGHT.series[1]),
    }


def test_pit_histograms_grid() -> None:
    idx = pd.MultiIndex.from_product(
        [[1, 12, 60], ["arima", "ms"], range(10)], names=["horizon", "model", "bin"]
    )
    pit = pd.DataFrame({"count": 10}, index=idx)
    with plt.rc_context(rc_params(LIGHT)):
        fig = pit_histograms(pit, LIGHT)
    assert len(fig.axes) == 6
    _no_dual_axes(fig)


def test_backtest_chart() -> None:
    idx = pd.date_range("1990-02-28", periods=120, freq="ME")
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(
        {
            s: 0.005 + 0.03 * rng.standard_normal(120)
            for s in ("regime_full", "regime_mean_only", "static_optimum", "60_40", "equal_weight")
        },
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
        index=["ms_full", "absolute_4pct"],
        columns=ASSETS,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = robustness_allocations(weights, LIGHT)
    ax = fig.axes[0]
    assert len(ax.patches) == 8
    assert [t.get_text() for t in ax.get_yticklabels()] == ["absolute_4pct", "ms_full"]


def test_layout_rules_from_visual_review() -> None:
    idx = pd.date_range("1990-01-31", periods=60, freq="ME")
    probs = pd.DataFrame({"full": np.linspace(0, 1, 60), "mean_only": np.linspace(1, 0, 60)}, idx)
    with plt.rc_context(rc_params(LIGHT)):
        timeline = regime_timeline(pd.Series(np.ones(60), index=idx), probs, LIGHT)
        legend = timeline.axes[1].get_legend()
        timeline.canvas.draw()
        box = legend.get_window_extent().transformed(timeline.axes[1].transAxes.inverted())
        assert box.y1 <= 0.0, "legend must sit outside the probability panel"

        point, intervals = _alloc_frames(["full"], ASSETS)
        alloc = allocations_by_regime(point, intervals, LIGHT)
        labels = [t.get_text() for t in alloc.axes[0].get_xticklabels()]
        assert all("\n" in label for label in labels)
        assert len(alloc.axes[0].get_ylabel()) <= 30

        acc = pd.DataFrame(
            {"rmse": [3.0, 3.5, 3.6, 3.8]},
            index=pd.MultiIndex.from_product(
                [[1, 12], ["arima", "ms"]], names=["horizon", "model"]
            ),
        )
        bars = forecast_accuracy(acc, LIGHT).axes[0].patches
        assert max(p.get_width() for p in bars) <= 0.25

        returns = pd.DataFrame(
            {s: np.full(240, 0.01) for s in ("regime_full", "60_40")},
            index=pd.date_range("1990-02-28", periods=240, freq="ME"),
        )
        top = backtest_chart(returns, LIGHT).axes[0]
        assert {2.0, 5.0} <= set(np.round(top.get_yticks(), 6))
        assert top.get_xlim()[1] <= top.xaxis.convert_units(returns.index[-1]) + 1e-6


def test_timeline_inflation_line_does_not_reuse_a_series_color() -> None:
    idx = pd.date_range("1990-01-31", periods=24, freq="ME")
    probs = pd.DataFrame({"full": np.linspace(0, 1, 24)}, idx)
    with plt.rc_context(rc_params(LIGHT)):
        fig = regime_timeline(pd.Series(np.ones(24), index=idx), probs, LIGHT)
    assert _same(fig.axes[0].get_lines()[0].get_color(), LIGHT.ink_secondary)


def test_regime_returns_axis_says_log_returns() -> None:
    stats = pd.DataFrame(
        {
            "low_mean": [1.0] * 4,
            "low_se": [1.0] * 4,
            "elevated_mean": [1.0] * 4,
            "elevated_se": [1.0] * 4,
        },
        index=ASSETS,
    )
    with plt.rc_context(rc_params(LIGHT)):
        fig = regime_returns(stats, LIGHT)
    assert "log" in fig.axes[0].get_xlabel().lower()
