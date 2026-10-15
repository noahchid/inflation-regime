"""Render the walk-forward backtest as a self-contained Markdown document.

Every number comes from BacktestResults and the config, so the document never drifts from
the CSVs; findings are generated from the statistics, not written to fit them.
"""

from typing import cast

import numpy as np
import pandas as pd

from inflation_regime.backtest import BacktestResults
from inflation_regime.config import Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.regimes.variants import VARIANT_SPECS

STRATEGY_DESCRIPTIONS = {
    "regime_full": (
        "Horizon-optimal max-Sharpe weights from the 2-state Markov-switching model in which "
        "both the mean and the variance of inflation switch; re-estimated at every decision."
    ),
    "regime_mean_only": (
        "Same procedure with the mean-only Markov-switching model (regimes differ only in the "
        "level of inflation, sharing one variance)."
    ),
    "regime_variance_only": (
        "Same procedure with the variance-only Markov-switching model (a pure inflation-"
        "volatility regime)."
    ),
    "static_optimum": (
        "Max-Sharpe weights from unconditional moments of all data to date; the regime-blind "
        "counterpart of the regime strategies."
    ),
    "60_40": "Fixed 60% US equities / 40% 10-year Treasuries.",
    "equal_weight": (
        "Fixed 25% each in US equities, 10-year Treasuries, gold, and the commodity spot proxy."
    ),
}
ASSET_LABELS = {
    "equity": "equity",
    "bond": "10Y Treasury",
    "gold": "gold",
    "commodity": "commodity (spot proxy)",
}


def _cell(value: object, float_format: str) -> str:
    if isinstance(value, float | np.floating):
        return "–" if np.isnan(value) else float_format.format(value)
    return str(value)


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    index_name = " / ".join(str(n) for n in frame.index.names if n is not None) or ""
    header = [index_name, *[str(c) for c in frame.columns]]
    numeric = [pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns]
    align = ["---", *["---:" if n else "---" for n in numeric]]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for i, idx in enumerate(frame.index):
        label = " / ".join(str(part) for part in idx) if isinstance(idx, tuple) else str(idx)
        # Read cell by cell so integer and string columns keep their own types.
        values = [frame.iat[i, j] for j in range(frame.shape[1])]
        cells = [label, *[_cell(v, float_format) for v in values]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def regime_switches(results: BacktestResults, strategy: str) -> int:
    p = results.weights.xs(strategy, level="strategy")["p_elevated"].to_numpy(dtype=float)
    state = (p > 0.5).astype(int)
    return int(np.count_nonzero(np.diff(state)))


def _pct(x: float) -> str:
    return "–" if np.isnan(x) else f"{100 * x:.1f}%"


def one_decimal(x: float) -> str:
    """One-decimal formatting that never prints "-0.0"."""
    rounded = round(float(x), 1)
    return f"{rounded + 0.0:.1f}"


def _timeline(sample_start: str, lag: int, hold: int) -> str:
    rows = [
        ["data:", f"{sample_start} … t−{lag}", "t", f"t+1 … t+{hold}"],
        ["", "training window", "decide", "hold weights"],
        ["", "fit regimes + moments", "", f"realized returns; next decision at t+{hold}"],
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    lines = [
        " │ ".join([row[0].ljust(widths[0]), row[1].ljust(widths[1]), row[2].ljust(widths[2])])
        + " │ "
        + row[3]
        for row in rows
    ]
    return "```\n" + "\n".join(line.rstrip() for line in lines) + "\n```\n"


def _verdict(p_value: float) -> str:
    return "significant at 5%" if p_value < 0.05 else "not significant at 5%"


def _decision_log(results: BacktestResults, regime_strategies: list[str]) -> pd.DataFrame:
    decisions = results.weights.index.get_level_values("decision").unique()
    rows: dict[str, dict[str, object]] = {}
    primary = regime_strategies[0]
    for decision in decisions:
        entry: dict[str, object] = {
            "YoY CPI at decision": float(results.weights.loc[(decision, primary), "yoy_inflation"])
        }
        for strategy in regime_strategies:
            record = results.weights.loc[(decision, strategy)]
            entry[f"P(elevated) {strategy}"] = float(record["p_elevated"])
            entry[f"source {strategy}"] = str(record["source"])
        record = results.weights.loc[(decision, primary)]
        for asset in RISKY_ASSETS:
            entry[f"{primary} {ASSET_LABELS[asset]}"] = _pct(float(record[asset]))
        rows[f"{pd.Timestamp(decision):%Y-%m}"] = entry
    log = pd.DataFrame.from_dict(rows, orient="index")
    log.index.name = "decision"
    return log


def render_backtest_report(results: BacktestResults, cfg: Config) -> str:
    bt = cfg.backtest
    returns = results.returns
    first, last, n_months = returns.index[0], returns.index[-1], len(returns)
    decisions = results.weights.index.get_level_values("decision").unique()
    regime_strategies = [s for s in returns.columns if s.startswith("regime_")]
    primary = regime_strategies[0]
    summary = results.summary
    tests = results.sharpe_tests
    best = str(summary["sharpe"].idxmax())
    test_rows = cast(dict[tuple[str, str], dict[str, float]], tests.to_dict(orient="index"))
    period_rows = cast(
        dict[tuple[str, str], dict[str, float]],
        results.period_performance.to_dict(orient="index"),
    )
    headline = test_rows.get((primary, "60_40"))
    summary_rows = cast(dict[str, dict[str, float]], summary.to_dict(orient="index"))
    lag = bt.signal_lag_months
    sample_start = cfg.data.start
    primary_model = primary.removeprefix("regime_")
    variance_switches = VARIANT_SPECS.get(primary_model, (True, True))[1]
    high = f"yoy_above_{bt.attribution_threshold:g}pct"
    switches = {s: regime_switches(results, s) for s in regime_strategies}
    fallbacks = {
        s: int((results.weights.xs(s, level="strategy")["source"] != "horizon").sum())
        for s in regime_strategies
    }
    out: list[str] = []
    add = out.append

    add("# Walk-forward backtest\n")
    add(
        f"Out-of-sample period: **{first:%Y-%m} to {last:%Y-%m}** ({n_months} months, "
        f"{len(decisions)} decisions every {bt.hold_months} months). Generated by "
        "`inflation-regime backtest`; every number below comes from "
        "`outputs/backtest_*.csv`.\n"
    )

    add("## Summary\n")
    sentence = (
        f"Over {n_months} out-of-sample months the highest Sharpe ratio belongs to `{best}` "
        f"({summary.loc[best, 'sharpe']:.3f})."
    )
    if headline is not None:
        sentence += (
            f" The primary regime-aware strategy `{primary}` has a Sharpe ratio of "
            f"{summary.loc[primary, 'sharpe']:.3f} against {summary.loc['60_40', 'sharpe']:.3f} "
            f"for 60/40: a difference of {headline['sharpe_diff']:+.3f} (95% bootstrap interval "
            f"{headline['lower']:+.3f} to {headline['upper']:+.3f}, "
            f"p = {headline['p_value']:.3f}), {_verdict(headline['p_value'])}."
        )
        p_row, b_row = summary_rows[primary], summary_rows["60_40"]
        sentence += (
            f" `{primary}` returned {_pct(p_row['ann_return'])} a year "
            f"({_pct(p_row['ann_real_return'])} after inflation) against "
            f"{_pct(b_row['ann_return'])} ({_pct(b_row['ann_real_return'])}) for 60/40, with "
            f"a maximum drawdown of {_pct(p_row['max_drawdown'])} against "
            f"{_pct(b_row['max_drawdown'])} and annual volatility of "
            f"{_pct(p_row['ann_volatility'])} against {_pct(b_row['ann_volatility'])}."
        )
        if (high, primary) in period_rows and (high, "60_40") in period_rows:
            hp, h60 = period_rows[(high, primary)], period_rows[(high, "60_40")]
            sentence += (
                f" In the {int(hp['n_months'])} months with realized inflation above "
                f"{bt.attribution_threshold:g}%, its real return was "
                f"{_pct(hp['ann_real_return'])} a year against {_pct(h60['ann_real_return'])} "
                "for 60/40."
            )
    add(sentence + "\n")

    add("## Question\n")
    add(
        "Would an investor who, each year, re-estimated an inflation-regime model on the data "
        "available at the time and held the resulting horizon-optimal portfolio, have earned a "
        "better risk-adjusted return than (a) the same optimizer ignoring regimes, (b) a 60/40 "
        "portfolio, or (c) equal weights across the four assets? The backtest answers this "
        "using only data that had been published by each decision date.\n"
    )

    add("## Protocol\n")
    add(
        f"At each decision date *t* (first: {bt.first_decision}; then every "
        f"{bt.hold_months} months):\n"
    )
    add(
        f"1. **Training window.** All panel months from {sample_start} up to *t*−{lag} "
        f"(an expanding window). CPI for a month is published in the following month, so a "
        f"{lag}-month release lag keeps the window to data available at *t*.\n"
        f"2. **Regime model.** Re-fit the Markov-switching model on that window "
        f"({bt.n_starts} random starts, keep the maximum likelihood). Regime-conditional "
        "moments are probability-weighted with Ledoit-Wolf shrinkage; the regime-blind "
        "benchmark uses unconditional moments of the same window.\n"
        f"3. **Weights.** Long-only maximum-Sharpe weights for the mixture of regime moments "
        f"expected over the next {bt.horizon_months} months, starting from the *filtered* "
        f"regime probabilities at the end of the window projected {lag} month(s) forward with "
        "the estimated transition matrix (a nowcast for *t*). If that "
        "problem is infeasible (no asset beats cash) or a regime is too thin to estimate, the "
        "strategy falls back to static weights, then to equal weights; every fallback is "
        "recorded in the decision log.\n"
        f"4. **Holding.** Hold the target weights for months *t*+1 to *t*+{bt.hold_months}, "
        "rebalancing to target monthly. Returns are simple monthly total returns; no "
        "transaction costs.\n"
    )
    add(_timeline(sample_start, lag, bt.hold_months))

    add("## Look-ahead safeguards\n")
    add(
        f"- The training window is sliced *before* any estimation and ends at *t*−{lag}, so "
        f"nothing published after *t* (allowing a {lag}-month CPI release lag) reaches the "
        "regime fit, the moments, or the optimizer.\n"
        "- The current regime comes from *filtered* probabilities (conditioning only on data "
        "up to the end of the window). Regime moments are weighted by probabilities smoothed "
        "within the training window, which also use only data inside the window.\n"
        "- `tests/test_backtest.py::test_decision_ignores_inflation_published_after_the_decision` "
        "changes only the decision month's CPI and asserts the decision is unchanged.\n"
        "- `tests/test_backtest.py::test_no_look_ahead` perturbs every observation after the "
        "first decision date and asserts the decision's weights are unchanged.\n"
        "- Realized-inflation labels in the *performance by inflation environment* table are "
        "applied ex post, for attribution only; they never feed a decision.\n"
    )

    add("## Strategies\n")
    strategies = pd.DataFrame(
        {"description": [STRATEGY_DESCRIPTIONS.get(s, s) for s in returns.columns]},
        index=pd.Index(returns.columns, name="strategy"),
    )
    add(markdown_table(strategies) + "\n")

    add("## Statistics\n")
    add(
        "- **Sharpe ratio:** mean monthly return in excess of the 1-month T-bill × 12, divided "
        "by the monthly standard deviation of excess returns × √12.\n"
        f"- **Sharpe difference test:** paired stationary block bootstrap of the monthly "
        f"returns (mean block {bt.block_length:g} months, {bt.n_bootstrap} resamples), which "
        "keeps the two strategies' months aligned and preserves serial dependence. The "
        "95% interval is the 2.5th–97.5th percentile of the bootstrap differences, matching "
        "the 5% significance level; the two-sided p-value inverts the same bootstrap "
        "distribution (twice the smaller share of differences on either side of zero), so the "
        "interval excludes zero exactly when p < 0.05.\n"
        "- **Max drawdown:** largest peak-to-trough fall in nominal wealth.\n"
        "- **Turnover:** half the sum of absolute target-weight changes at a decision.\n"
    )

    add("## Results\n")
    add("### Performance\n")
    shown = summary.copy()
    shown["n_months"] = shown["n_months"].astype(int)
    add(markdown_table(shown) + "\n")
    add("### Sharpe-ratio differences\n")
    add("Strategy minus benchmark; positive favors the strategy.\n")
    add(markdown_table(tests) + "\n")
    add("### Performance by inflation environment\n")
    add(
        f"Months are labelled by realized year-over-year CPI inflation in that month (above or "
        f"at/below {bt.attribution_threshold:g}%) and by named episodes. Sharpe ratio by "
        "period:\n"
    )
    period_order = list(dict.fromkeys(results.period_performance.index.get_level_values("period")))
    by_period = (
        results.period_performance["sharpe"]
        .unstack("strategy")
        .reindex(period_order)[list(returns.columns)]
    )
    months_per_period = (
        results.period_performance["n_months"].groupby(level="period").first().astype(int)
    )
    by_period.insert(0, "months", months_per_period.reindex(by_period.index))
    add(markdown_table(by_period) + "\n")
    add("Annualized real return by period:\n")
    real = (
        results.period_performance["ann_real_return"]
        .unstack("strategy")
        .reindex(period_order)[list(returns.columns)]
    )
    add(markdown_table(real) + "\n")
    add("### Decision log\n")
    add(
        "Year-over-year CPI inflation known at each decision, the filtered probability of the "
        f"elevated regime, the weight source used, and the weights of `{primary}`.\n"
    )
    add(markdown_table(_decision_log(results, regime_strategies), "{:.2f}") + "\n")

    add("## Findings\n")
    for (strategy, benchmark), row in test_rows.items():
        add(
            f"- `{strategy}` vs `{benchmark}`: Sharpe difference {row['sharpe_diff']:+.3f} "
            f"(95% interval {row['lower']:+.3f} to {row['upper']:+.3f}, p = "
            f"{row['p_value']:.3f}) — {_verdict(row['p_value'])}."
        )
    log = results.weights.xs(primary, level="strategy")
    calls = log[log["p_elevated"] > 0.5]
    low_inflation_calls = int((calls["yoy_inflation"] <= bt.attribution_threshold).sum())
    call_text = ", ".join(
        f"{d:%Y-%m} (YoY CPI {one_decimal(yoy)}%)"
        for d, yoy in zip(
            pd.DatetimeIndex(calls.index), calls["yoy_inflation"].astype(float), strict=True
        )
    )
    call_sentence = (
        f"- `{primary}` placed the economy in the elevated regime (P > 0.5) at "
        f"{len(calls)} of {len(log)} decisions: {call_text or 'none'}."
    )
    if low_inflation_calls and variance_switches:
        call_sentence += (
            f" {low_inflation_calls} of these came with year-over-year inflation at or below "
            f"{bt.attribution_threshold:g}%: this model's elevated state also has a much larger "
            "variance, so it responds to inflation *volatility*, not only its level."
        )
    add(call_sentence)
    if (high, primary) in period_rows and (high, "60_40") in period_rows:
        hp, h60 = period_rows[(high, primary)], period_rows[(high, "60_40")]
        add(
            f"- In the {int(hp['n_months'])} months with realized inflation above "
            f"{bt.attribution_threshold:g}%, `{primary}` returned {_pct(hp['ann_real_return'])} "
            f"a year after inflation against {_pct(h60['ann_real_return'])} for 60/40."
        )
    add("")

    add("## Limitations\n")
    imputed = cfg.data.cpi_impute_months
    imputed_text = (
        f" CPI for {', '.join(imputed)} was not published and is interpolated." if imputed else ""
    )
    switch_text = ", ".join(f"{switches[s]} regime switch(es) for `{s}`" for s in regime_strategies)
    fallback_text = ", ".join(f"{fallbacks[s]} for `{s}`" for s in regime_strategies)
    add(
        f"- **Low statistical power.** {n_months} months and {len(decisions)} decisions, with "
        f"{switch_text} in the decision-date regime call; `{primary}` put P(elevated) at or "
        f"below 0.5 in {int((log['p_elevated'] <= 0.5).sum())} of {len(log)} decisions. "
        "With so few elevated calls the test has little opportunity to reward regime "
        "awareness; wide intervals are expected and a non-significant result is not evidence "
        "of no effect.\n"
        f"- **Multiple comparisons.** {len(tests)} comparisons are reported without adjustment; "
        "with this many, one nominally significant result at 5% would not be surprising.\n"
        f"- **Fallbacks.** Decisions that did not use horizon-optimal weights: {fallback_text}.\n"
        "- **No transaction costs or taxes.** Turnover is reported so their likely size can be "
        "judged; monthly rebalancing to target adds further unmodelled trading.\n"
        "- **Model choice is not out of sample.** The model family (2-state Markov switching on "
        f"monthly CPI) and its settings were chosen while looking at the full {sample_start} to "
        f"{last:%Y-%m} sample; only the parameters are re-estimated in real time.\n"
        "- **Data.** The commodity series is a monthly-average spot price index, not an "
        f"investable return.{imputed_text} The latest CPI vintage is used rather than real-time "
        f"vintages; the {lag}-month release lag covers publication timing but not revisions.\n"
    )

    add("## Reproduce\n")
    add(
        "```bash\n"
        "uv run inflation-regime fetch      # only if data/raw is missing\n"
        "uv run inflation-regime backtest   # writes outputs/backtest_*.csv and this file\n"
        "```\n"
    )
    add(
        f"Settings (`configs/base.yaml`, `backtest:`): first decision {bt.first_decision}, "
        f"hold {bt.hold_months} months, horizon {bt.horizon_months} months, "
        f"{bt.n_starts} MS starts, {bt.n_bootstrap} bootstrap resamples, block "
        f"{bt.block_length:g} months, seed {cfg.seed}."
    )
    return "\n".join(out) + "\n"
