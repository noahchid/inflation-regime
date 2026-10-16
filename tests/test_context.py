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
        {
            "inflation": [0.0] * 6,
            "cash": [0.0] * 6,
            "equity": [0.01, 0.03, 0.02, -0.01, -0.02, 0.0],
            "bond": 0.0,
            "gold": 0.0,
            "commodity": 0.0,
        },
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


def test_summary_wording_and_computed_horizon_claim(outputs_dir: Path) -> None:
    out = load_outputs(outputs_dir)
    s2 = summary_sentences(out)[1]
    assert "us equities" not in s2 and "10y treasuries" not in s2
    horizon = out.horizon_allocations.loc[("full", "horizon")]
    static = out.horizon_allocations.loc[("full", "static")]
    assets = ["equity", "bond", "gold", "commodity"]
    gap = max(abs(float(horizon[a]) - float(static[a])) for a in assets)
    assert f"largest weight difference {100 * gap:.1f} pp" in s2


def test_forecast_sentence_says_none_rather_than_zero(outputs_dir: Path) -> None:
    out = load_outputs(outputs_dir)
    dm = out.forecast_dm.copy()
    dm["more_accurate"] = "neither"
    altered = out.__class__(**{**out.__dict__, "forecast_dm": dm})
    s4 = summary_sentences(altered)[3]
    assert " at 0" not in s4
    assert s4.startswith("Neither forecaster is significantly more accurate")
