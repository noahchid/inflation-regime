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
