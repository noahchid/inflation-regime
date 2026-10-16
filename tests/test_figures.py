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
