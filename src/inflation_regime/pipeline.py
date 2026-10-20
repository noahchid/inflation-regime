"""Wire data → regimes → moments → optimizer into regime-conditional allocations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.optimize.tangency import InfeasibleTangencyError, max_sharpe_weights
from inflation_regime.regimes.markov import RegimeFit, annualized_inflation_pct
from inflation_regime.regimes.moments import (
    RegimeMoments,
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
)
from inflation_regime.regimes.variants import compare_regime_variants, vol_driven_months

INFEASIBLE_STATUS = "infeasible: no asset beats cash"
# The commodity series is a spot price index, not an investable return; say so in every
# table a person reads.
WRITTEN_COLUMN_NAMES = {"commodity": "commodity_spot_proxy"}


@dataclass(frozen=True)
class CoreResults:
    panel: pd.DataFrame
    regime_fit: RegimeFit
    allocations: pd.DataFrame
    regime_summary: pd.DataFrame
    regime_variants: pd.DataFrame
    vol_driven: pd.DataFrame
    allocations_mean_only: pd.DataFrame
    variant_fits: dict[str, RegimeFit]


def _allocation_row(moments: RegimeMoments, label: str) -> dict[str, float | str]:
    log_mean, log_cov = moments.for_regime(label)
    mu, cov = simple_excess_moments(log_mean, log_cov, moments.columns, RISKY_ASSETS)
    try:
        weights = max_sharpe_weights(mu, cov)
    except InfeasibleTangencyError:
        return {**{a: np.nan for a in RISKY_ASSETS}, "status": INFEASIBLE_STATUS}
    return {**dict(zip(RISKY_ASSETS, weights.tolist(), strict=True)), "status": "optimal"}


def _allocations(rows: dict[str, dict[str, float | str]]) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")[[*RISKY_ASSETS, "status"]]


def run_core(panel: pd.DataFrame, cfg: Config) -> CoreResults:
    variants = compare_regime_variants(
        annualized_inflation_pct(panel["inflation"]),
        k_regimes=cfg.regimes.k_regimes,
        n_starts=cfg.regimes.n_starts,
        seed=cfg.seed,
    )
    fit = variants.fits["full"]
    mean_only = variants.fits["mean_only"]
    conditional = regime_moments(panel, fit.smoothed)
    static = unconditional_moments(panel)
    rows = {label: _allocation_row(conditional, label) for label in fit.labels}
    rows["static"] = _allocation_row(static, "all")
    allocations = _allocations(rows)
    mean_only_moments = regime_moments(panel, mean_only.smoothed)
    allocations_mean_only = _allocations(
        {label: _allocation_row(mean_only_moments, label) for label in mean_only.labels}
    )
    summary = pd.DataFrame(
        {
            "mean_inflation_pct": fit.means,
            "sd_inflation_pct": np.sqrt(fit.variances),
            "expected_duration_months": fit.expected_durations,
            "effective_months": conditional.effective_n,
            "current_probability": fit.current_probabilities(),
        },
        index=list(fit.labels),
    )
    return CoreResults(
        panel=panel,
        regime_fit=fit,
        allocations=allocations,
        regime_summary=summary,
        regime_variants=variants.table,
        vol_driven=vol_driven_months(fit.smoothed, mean_only.smoothed),
        allocations_mean_only=allocations_mean_only,
        variant_fits=variants.fits,
    )


def write_core_outputs(results: CoreResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "allocations.csv": results.allocations,
        "regime_summary.csv": results.regime_summary,
        "regime_probabilities.csv": results.regime_fit.smoothed,
        "panel.csv": results.panel,
        "regime_variants.csv": results.regime_variants,
        "vol_driven_months.csv": results.vol_driven,
        "allocations_mean_only.csv": results.allocations_mean_only,
        "regime_probabilities_variants.csv": pd.DataFrame(
            {name: fit.smoothed["elevated"] for name, fit in results.variant_fits.items()}
        ),
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        table.rename(columns=WRITTEN_COLUMN_NAMES).to_csv(path)
        paths.append(path)
    return paths
