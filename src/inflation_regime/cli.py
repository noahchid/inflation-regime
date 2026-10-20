"""Command-line entry point: `inflation-regime fetch|build|run`."""

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from inflation_regime.backtest import run_backtest, write_backtest_outputs
from inflation_regime.backtest_report import render_backtest_report
from inflation_regime.config import load_config
from inflation_regime.data.panel import SOURCE_NAMES, build_panel, load_raw_sources
from inflation_regime.data.snapshot import fetch_source
from inflation_regime.forecast.walkforward import (
    evaluate_forecasts,
    walk_forward_forecasts,
    write_forecast_outputs,
)
from inflation_regime.pipeline import run_core, write_core_outputs
from inflation_regime.regimes.markov import annualized_inflation_pct
from inflation_regime.report.build import build_report
from inflation_regime.robustness import run_robustness, write_robustness_outputs
from inflation_regime.stress import run_horizon_analysis, write_horizon_outputs

app = typer.Typer(no_args_is_help=True, add_completion=False)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config.")]
DEFAULT_CONFIG = Path("configs/base.yaml")


@app.command()
def fetch(
    config: ConfigOption = DEFAULT_CONFIG,
    refresh: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download raw sources into the snapshot directory."""
    cfg = load_config(config)
    for name in SOURCE_NAMES:
        source = getattr(cfg.data, name)
        entry = fetch_source(name, source.url, source.filename, cfg.data.raw_dir, refresh=refresh)
        typer.echo(
            f"{name}: {entry.filename} sha256={entry.sha256[:12]} fetched={entry.fetched_at}"
        )


@app.command()
def build(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Build and validate the monthly panel from the snapshot; write it to output_dir."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.output_dir / "panel.csv"
    panel.to_csv(out)
    typer.echo(
        f"panel: {len(panel)} months, {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} -> {out}"
    )


@app.command()
def run(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Fit regimes and compute regime-conditional max-Sharpe allocations."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    results = run_core(panel, cfg)
    write_core_outputs(results, cfg.output_dir)
    typer.echo(f"sample: {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} ({len(panel)} months)")
    typer.echo("regimes:\n" + results.regime_summary.round(3).to_string())
    typer.echo("allocations (commodity = spot index proxy):\n" + results.allocations.to_string())
    typer.echo("regime variants:\n" + results.regime_variants.round(3).to_string())
    typer.echo(
        f"months elevated only because of volatility: {len(results.vol_driven)} "
        f"(of {int((results.regime_fit.smoothed['elevated'] > 0.5).sum())} elevated)"
    )
    typer.echo("allocations under mean-only regimes:\n" + results.allocations_mean_only.to_string())


@app.command()
def simulate(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Core run plus 5-year simulation, resampled allocations, and stress tests."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    core = run_core(panel, cfg)
    write_core_outputs(core, cfg.output_dir)
    results = run_horizon_analysis(core, cfg)
    write_horizon_outputs(results, cfg.output_dir)
    pd.set_option("display.width", 160)
    typer.echo(f"sample: {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} ({len(panel)} months)")
    typer.echo("point allocations (commodity = spot index proxy):")
    typer.echo(results.point_allocations.round(3).to_string())
    horizon = results.resampled_summary.xs("horizon", level="question")
    typer.echo("resampled horizon allocations (mean, 90% interval):")
    typer.echo(horizon.round(3).to_string())
    typer.echo("regime difference (elevated - low):")
    typer.echo(results.regime_difference.round(3).to_string())
    typer.echo("resamples used / skipped as too thin:")
    typer.echo(results.diagnostics.to_string())
    model_rows = results.stress_metrics.xs(("parametric", "model"), level=("engine", "scenario"))
    typer.echo("5-year stress metrics, model scenario, parametric engine:")
    typer.echo(model_rows.round(3).to_string())


@app.command()
def forecast(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Walk-forward ARIMA vs Markov-switching inflation forecasts and their evaluation."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    y = annualized_inflation_pct(panel["inflation"])
    forecasts = walk_forward_forecasts(y, cfg.forecast, cfg.seed)
    evaluation = evaluate_forecasts(forecasts, cfg.forecast.horizons, cfg.forecast.pit_bins)
    write_forecast_outputs(forecasts, evaluation, cfg.output_dir)
    pd.set_option("display.width", 160)
    typer.echo("forecast accuracy (annualized monthly inflation, pp):")
    typer.echo(evaluation.accuracy.round(3).to_string())
    typer.echo("Diebold-Mariano (positive = MS more accurate):")
    typer.echo(evaluation.dm.round(4).to_string())


@app.command()
def backtest(
    config: ConfigOption = DEFAULT_CONFIG,
    report: Annotated[Path, typer.Option(help="Where to write the Markdown write-up.")] = Path(
        "docs/BACKTEST.md"
    ),
) -> None:
    """Walk-forward backtest of regime-aware allocations against benchmarks."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    results = run_backtest(panel, cfg)
    write_backtest_outputs(results, cfg.output_dir)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_backtest_report(results, cfg))
    pd.set_option("display.width", 160)
    first, last = results.returns.index[0], results.returns.index[-1]
    typer.echo(f"out-of-sample: {first:%Y-%m} to {last:%Y-%m} ({len(results.returns)} months)")
    typer.echo(results.summary.round(3).to_string())
    typer.echo("Sharpe difference vs benchmarks (95% bootstrap interval):")
    typer.echo(results.sharpe_tests.round(3).to_string())
    typer.echo("performance by period (realized-inflation labels are ex post):")
    typer.echo(results.period_performance.round(3).to_string())
    typer.echo(f"write-up -> {report}")


@app.command()
def robustness(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Robustness grid over regime definitions and simulation settings."""
    cfg = load_config(config)
    raw = load_raw_sources(cfg.data)
    panel = build_panel(raw, cfg.data.start)
    core = run_core(panel, cfg)
    results = run_robustness(core, raw.cpi, cfg)
    write_robustness_outputs(results, cfg.output_dir)
    pd.set_option("display.width", 200)
    shown = [
        c
        for c in results.regimes.columns
        if c in ("status", "elevated_share", "current_top_prob", "regime_dependent_assets")
        or c.startswith("horizon_")
        or c.startswith("share_top_")
    ]
    typer.echo("regime definitions:")
    typer.echo(results.regimes[shown].round(3).to_string())
    typer.echo("simulation-setting sensitivity (primary model, horizon portfolio):")
    typer.echo(results.sensitivity.round(3).to_string())


@app.command()
def report(
    config: ConfigOption = DEFAULT_CONFIG,
    docs: Annotated[Path, typer.Option(help="Docs directory for REPORT.md and figures.")] = Path(
        "docs"
    ),
    readme: Annotated[Path, typer.Option(help="README with the summary markers.")] = Path(
        "README.md"
    ),
) -> None:
    """Render figures, docs/REPORT.md, and the README summary from outputs/."""
    cfg = load_config(config)
    paths = build_report(cfg.output_dir, docs, readme, cfg)
    typer.echo(f"wrote {len(paths)} files; report -> {docs / 'REPORT.md'}")


@app.command(name="all")
def run_all(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Run the full pipeline: simulate, forecast, backtest, robustness, then report."""
    simulate(config)
    forecast(config)
    backtest(config, Path("docs/BACKTEST.md"))
    robustness(config)
    report(config, Path("docs"), Path("README.md"))
