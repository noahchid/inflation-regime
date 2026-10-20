"""Load pipeline outputs and compute every number, table, and sentence the report shows."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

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
    "regime_summary.csv": 0,
    "regime_probabilities_variants.csv": 0,
    "regime_variants.csv": 0,
    "vol_driven_months.csv": 0,
    "panel.csv": 0,
    "horizon_allocations.csv": [0, 1],
    "resampled_allocations.csv": [0, 1, 2],
    "regime_difference.csv": [0, 1],
    "stress_metrics.csv": [0, 1, 2, 3],
    "fan_charts.csv": [0, 1, 2, 3],
    "uncertainty_decomposition.csv": [0, 1],
    "student_t_df.csv": 0,
    "run_diagnostics.csv": 0,
    "forecast_accuracy.csv": [0, 1],
    "forecast_dm.csv": 0,
    "forecast_pit.csv": [0, 1, 2],
    "backtest_returns.csv": 0,
    "backtest_summary.csv": 0,
    "backtest_sharpe_tests.csv": [0, 1],
    "backtest_period_performance.csv": [0, 1],
    "backtest_weights.csv": [0, 1],
    "robustness_regimes.csv": 0,
    "robustness_sensitivity.csv": [0, 1],
}
_DATED = {
    "panel.csv",
    "regime_probabilities_variants.csv",
    "vol_driven_months.csv",
    "backtest_returns.csv",
}


NO_DEFINITIONS = "No regime definition could be estimated."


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
    missing = [name for name in OUTPUT_PRODUCERS if not (out_dir / name).exists()]
    if missing:
        commands = sorted({OUTPUT_PRODUCERS[name] for name in missing})
        raise ReportInputError(
            f"missing in {out_dir}: {', '.join(missing)}; run "
            + ", ".join(f"`{c}`" for c in commands)
            + " first (or `inflation-regime all`)"
        )
    frames: dict[str, pd.DataFrame] = {}
    for name in OUTPUT_PRODUCERS:
        frame = pd.read_csv(out_dir / name, index_col=_INDEX[name], parse_dates=name in _DATED)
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


def _rows(frame: pd.DataFrame) -> dict[Any, dict[str, Any]]:
    """Rows as plain dicts keyed by index (typed access for mypy)."""
    return cast(dict[Any, dict[str, Any]], frame.to_dict(orient="index"))


SENTENCE_NAMES = {
    "equity": "equities",
    "bond": "Treasuries",
    "gold": "gold",
    "commodity": "commodities (spot proxy)",
}


def _weights_text(row: Mapping[str, Any]) -> str:
    return ", ".join(f"{SENTENCE_NAMES[a]} {_pct(float(row[a]))}" for a in ASSET_ORDER if a in row)


def _feasible(row: Mapping[str, Any]) -> bool:
    return not any(np.isnan(float(row[a])) for a in ASSET_ORDER if a in row)


def volatility_sentence(outputs: Outputs) -> str:
    """What the nested variants say about level vs volatility (computed, never asserted)."""
    variants = _rows(outputs.regime_variants)
    elevated_months = int((outputs.regime_probabilities_variants["full"] > 0.5).sum())
    vol_driven = len(outputs.vol_driven_months)
    bic_full, bic_mean = variants["full"]["bic"], variants["mean_only"]["bic"]
    if vol_driven == 0:
        return (
            "Its elevated months coincide with those of a mean-only model, so the regimes are "
            "driven by the level of inflation."
        )
    preference = (
        f"the data prefer letting the variance switch (BIC {bic_full:.0f} vs {bic_mean:.0f})"
        if bic_full < bic_mean
        else f"by BIC the mean-only model fits better ({bic_mean:.0f} vs {bic_full:.0f})"
    )
    return (
        f"{vol_driven} of its {elevated_months} elevated months are not elevated under a model "
        "whose regimes differ only in level, so the elevated state partly reflects inflation "
        f"volatility; {preference}."
    )


def summary_sentences(outputs: Outputs) -> list[str]:
    panel = outputs.panel
    regimes = _rows(outputs.regime_summary)
    low_mean = one_decimal(regimes["low"]["mean_inflation_pct"])
    high_mean = one_decimal(regimes["elevated"]["mean_inflation_pct"])
    s1 = (
        f"Over {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m}, a {len(regimes)}-state "
        f"Markov-switching model splits US inflation into a low regime (mean {low_mean}%) and "
        f"an elevated regime (mean {high_mean}%). {volatility_sentence(outputs)}"
    )
    allocations = _rows(outputs.horizon_allocations)
    elevated = allocations[("full", "elevated")]
    if not _feasible(elevated):
        part1 = "The elevated-regime optimization was infeasible (no asset beat cash)"
    elif float(elevated["equity"]) + float(elevated["bond"]) < 0.5:
        part1 = (
            "In the elevated regime the optimizer moves into real assets "
            f"({_weights_text(elevated)})"
        )
    else:
        part1 = (
            "In the elevated regime the optimizer keeps most of the portfolio in equities and "
            f"Treasuries ({_weights_text(elevated)})"
        )
    diff = outputs.regime_difference.loc["full"]
    dependent = int(diff["regime_dependent"].astype(bool).sum())
    part1 += (
        "; the elevated-minus-low weight difference is distinguishable from zero (90% resampled "
        f"interval) for {dependent} of {len(diff)} assets."
    )
    definitions = outputs.robustness_regimes
    ok = definitions[definitions["status"] == "ok"]
    if ok.empty:
        part2 = (
            "No regime definition could be estimated in the robustness grid "
            f"({len(definitions)} tested)."
        )
    else:
        tops = ok.reindex(columns=["top_equity", "top_bond"]).astype(float)
        real_tilt = int((tops.sum(axis=1) < 0.5).sum())
        part2 = (
            f"Real assets take most of the elevated-regime portfolio under {real_tilt} of "
            f"{len(ok)} regime definitions estimated ({len(definitions)} tested)."
        )
    horizon, static = allocations[("full", "horizon")], allocations[("full", "static")]
    if not (_feasible(horizon) and _feasible(static)):
        part3 = "The 5-year horizon optimization was infeasible (no asset beats cash)."
    else:
        gap = max(abs(float(horizon[a]) - float(static[a])) for a in ASSET_ORDER if a in horizon)
        closeness = "stays close to" if gap < 0.10 else "differs from"
        part3 = (
            f"The realistic 5-year mix ({_weights_text(horizon)}) {closeness} the regime-blind "
            f"static optimum (largest weight difference {100 * gap:.1f} pp)."
        )
    s2 = f"{part1} {part2} {part3}"
    bt = _rows(outputs.backtest_summary)
    test = _rows(outputs.backtest_sharpe_tests)[("regime_full", "60_40")]
    returns = outputs.backtest_returns
    s3 = (
        f"Out of sample ({returns.index[0]:%Y} to {returns.index[-1]:%Y}), the regime-aware "
        f"strategy's Sharpe ratio was {bt['regime_full']['sharpe']:.2f} against "
        f"{bt['60_40']['sharpe']:.2f} for 60/40 (p = {test['p_value']:.2f}), with a maximum "
        f"drawdown of {_pct(bt['regime_full']['max_drawdown'])} against "
        f"{_pct(bt['60_40']['max_drawdown'])} and a real return of "
        f"{_pct(bt['regime_full']['ann_real_return'])} against "
        f"{_pct(bt['60_40']['ann_real_return'])}."
    )
    dm = _rows(outputs.forecast_dm)
    arima_wins = [int(h) for h, row in dm.items() if row["more_accurate"] == "arima"]
    ms_wins = [int(h) for h, row in dm.items() if row["more_accurate"] == "ms"]

    def horizons(wins: list[int]) -> str:
        return ", ".join(f"{h}m" for h in wins)

    if arima_wins and not ms_wins:
        s4 = (
            "As a forecaster the Markov-switching model does not beat ARIMA: ARIMA is "
            f"significantly more accurate at {len(arima_wins)} of {len(dm)} horizons "
            f"({horizons(arima_wins)}) and the Markov-switching model at none."
        )
    elif ms_wins and not arima_wins:
        s4 = (
            "As a forecaster the Markov-switching model beats ARIMA at "
            f"{len(ms_wins)} of {len(dm)} horizons ({horizons(ms_wins)}); ARIMA wins at none."
        )
    elif arima_wins and ms_wins:
        s4 = (
            f"Forecast accuracy is mixed: ARIMA is significantly better at {horizons(arima_wins)} "
            f"and the Markov-switching model at {horizons(ms_wins)}."
        )
    else:
        s4 = (
            "Neither forecaster is significantly more accurate than the other at any of the "
            f"{len(dm)} horizons tested."
        )
    return [s1, s2, s3, s4]


def check_config(outputs: Outputs, cfg: Config) -> None:
    """Refuse to describe settings the outputs were not produced with."""
    problems = []
    used = set(outputs.run_diagnostics["n_resamples"].astype(int))
    if used != {cfg.simulation.n_resamples}:
        problems.append(
            f"simulation.n_resamples {cfg.simulation.n_resamples} vs outputs {sorted(used)}"
        )
    horizon = int(outputs.fan_charts.index.get_level_values("month").max())
    if horizon != cfg.simulation.horizon_months:
        problems.append(
            f"simulation.horizon_months {cfg.simulation.horizon_months} vs outputs {horizon}"
        )
    horizons = sorted(
        int(h) for h in outputs.forecast_accuracy.index.get_level_values("horizon").unique()
    )
    if horizons != sorted(cfg.forecast.horizons):
        problems.append(f"forecast.horizons {list(cfg.forecast.horizons)} vs outputs {horizons}")
    first_return = pd.Timestamp(outputs.backtest_returns.index[0]).to_period("M")
    if first_return != pd.Period(cfg.backtest.first_decision, "M") + 1:
        problems.append(
            f"backtest.first_decision {cfg.backtest.first_decision} vs outputs starting "
            f"{first_return}"
        )
    if problems:
        raise ReportInputError(
            "outputs were produced with different settings than the config: "
            + "; ".join(problems)
            + ". Rerun `inflation-regime all` or pass the matching config."
        )


def robustness_sentences(outputs: Outputs) -> list[str]:
    definitions = outputs.robustness_regimes
    ok = definitions[definitions["status"] == "ok"]
    if ok.empty:
        return ["No regime definition could be estimated, so no robustness comparison is possible."]
    current = ok["current_top_prob"].astype(float)
    k, n = int((current > 0.5).sum()), len(ok)
    if k == 0:
        today = f"No estimated definition places today in its top regime (0 of {n})."
    elif k == n:
        today = f"Every estimated definition places today in its top regime ({n} of {n})."
    else:
        today = (
            f"Definitions disagree about today: {k} of {n} put today's top-regime probability "
            "above 50%."
        )
    sentences = [today]
    bic = ok["bic"].astype(float).dropna().sort_values()
    if len(bic) > 1:
        ranking = ", then ".join(f"`{name}` ({value:.0f})" for name, value in bic.items())
        sentences.append(
            f"By BIC (lower is better) the Markov-switching specifications rank: {ranking}."
        )
    gold = ok["top_gold"].astype(float)
    sentences.append(
        f"The elevated-regime gold weight ranges from {_pct(float(gold.min()))} to "
        f"{_pct(float(gold.max()))} across estimated definitions."
    )
    return sentences


def limitations(outputs: Outputs, cfg: Config) -> list[str]:
    bt = cfg.backtest
    tests = outputs.backtest_sharpe_tests
    significant = int((tests["p_value"] < 0.05).sum())
    log = outputs.backtest_weights.xs("regime_full", level="strategy")
    calls = log[log["p_elevated"] > 0.5]
    low_calls = calls[calls["yoy_inflation"] <= bt.attribution_threshold]
    low_text = ", ".join(
        f"{d:%Y-%m} (YoY CPI {one_decimal(float(v))}%)"
        for d, v in zip(pd.DatetimeIndex(low_calls.index), low_calls["yoy_inflation"], strict=True)
    )
    imputed = ", ".join(cfg.data.cpi_impute_months)
    items = [
        "Resampling re-estimates regime moments but does not refit the Markov-switching model per "
        "resample; regime-difference intervals condition on the point fit and are likely too "
        "narrow.",
        "Commodities are a monthly-average spot price index, not an investable return.",
    ]
    if len(outputs.vol_driven_months):
        items.append(
            "The Markov-switching elevated regime partly tracks inflation volatility, not only "
            "its level."
        )
    forecast = (
        "Forecast PIT uniformity tests assume independence, but multi-step forecasts overlap, so "
        "their p-values are optimistic; predictive spreads exclude parameter uncertainty; the "
        "Diebold-Mariano long-run variance is rectangular, with a Bartlett fallback when it is "
        "not positive."
    )
    if imputed:
        forecast += (
            f" Months with interpolated CPI ({imputed}) enter the forecasts as origins and targets."
        )
    items.append(forecast)
    items.append(
        "Simulated volatility and Sharpe ratios pool paths and months (including parameter "
        "dispersion); the effective bootstrap block is shorter than configured because blocks "
        "end at regime boundaries."
    )
    power = (
        f"Low statistical power in the backtest: {len(log)} decisions, with the elevated regime "
        f"called at {len(calls)} of them"
    )
    power += f", including {low_text} at low measured inflation." if low_text else "."
    items.append(power)
    items.append(
        f"Multiple comparisons: {len(tests)} Sharpe comparisons are reported without adjustment; "
        f"{significant} {'is' if significant == 1 else 'are'} nominally significant at 5%."
    )
    items.append(
        "No transaction costs or taxes; reported turnover covers decision dates only, not the "
        "monthly drift rebalancing; drawdowns are nominal."
    )
    items.append(
        "The backtest uses the latest CPI vintage (the release lag covers timing, not revisions), "
        "and the model family was chosen with full-sample knowledge."
    )
    items.append(
        f"US-only data; results depend on the sample period ({outputs.panel.index[0]:%Y-%m} to "
        f"{outputs.panel.index[-1]:%Y-%m})."
    )
    return items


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
        [
            i
            for i in o.stress_metrics.index
            if i[0] == "full" and i[1] == "parametric" and i[2] in ("model", "all_elevated")
        ]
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
        "n_paths_text": f"{cfg.simulation.n_paths:,}",
        "bt": cfg.backtest,
        "forecast": cfg.forecast,
        "fig": {
            name: _figure(name, alt)
            for name, alt in (
                ("regime_timeline", "Inflation and the probability of the elevated regime"),
                ("regime_returns", "Asset real returns by regime"),
                ("allocations_by_regime", "Portfolio weights by regime with resampled intervals"),
                ("fan_chart", "Five-year real wealth fan charts"),
                ("forecast_accuracy", "Forecast RMSE by horizon"),
                ("pit_histograms", "PIT histograms"),
                ("backtest", "Backtest growth and drawdowns"),
                ("robustness_allocations", "Horizon portfolio under each regime definition"),
                ("uncertainty", "Five-year outcome spread with and without parameter uncertainty"),
            )
        },
        "regime_summary_table": markdown_table(o.regime_summary),
        "regime_variants_table": markdown_table(
            o.regime_variants[
                [
                    "llf",
                    "bic",
                    "mean_low_pct",
                    "mean_elevated_pct",
                    "sd_low_pct",
                    "sd_elevated_pct",
                    "elevated_share",
                ]
            ]
        ),
        "regime_returns_table": markdown_table(
            regime_return_stats(
                o.panel,
                pd.DataFrame(
                    {
                        "low": 1 - o.regime_probabilities_variants["full"],
                        "elevated": o.regime_probabilities_variants["full"],
                    }
                ),
            )
        ),
        "volatility_sentence": volatility_sentence(o),
        "episode_table": markdown_table(o.robustness_regimes.loc[ok.index, episode_cols])
        if not ok.empty
        else NO_DEFINITIONS,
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
            ok.reindex(
                columns=[
                    "bic",
                    "elevated_share",
                    "current_top_prob",
                    *[f"horizon_{a}" for a in assets],
                    "regime_dependent_assets",
                ]
            )
        )
        if not ok.empty
        else NO_DEFINITIONS,
        "robustness_sentences": robustness_sentences(o),
        "limitations": limitations(o, cfg),
        "rob": cfg.robustness,
        "sensitivity_table": markdown_table(
            o.robustness_sensitivity[
                [f"horizon_{a}" for a in assets]
                + ["real_return_median", "sharpe", "prob_real_loss"]
            ]
        ),
        "failed_definitions": ", ".join(f"`{d}`" for d in failed.index) or "none",
        "n_definitions": len(o.robustness_regimes),
        "n_ok": len(ok),
    }
