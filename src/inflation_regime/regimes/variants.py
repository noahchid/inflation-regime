"""Decompose what the regime model keys on: inflation level, inflation volatility, or both.

Three nested 2-state models are fitted to the same series:
- full: mean and variance switch (the primary model);
- mean_only: only the mean switches, so regimes can differ only in level;
- variance_only: only the variance switches, a pure volatility regime.
Information criteria say which restriction the data tolerate; months the full model calls
elevated but the mean-only model does not are those classified by volatility alone.
"""

from dataclasses import dataclass

import pandas as pd

from inflation_regime.regimes.markov import RegimeFit, fit_markov_switching

VARIANT_SPECS: dict[str, tuple[bool, bool]] = {
    "full": (True, True),
    "mean_only": (True, False),
    "variance_only": (False, True),
}
ELEVATED = "elevated"


@dataclass(frozen=True)
class VariantComparison:
    fits: dict[str, RegimeFit]
    table: pd.DataFrame


def _is_elevated(fit: RegimeFit, threshold: float = 0.5) -> pd.Series:
    return fit.smoothed[ELEVATED] > threshold


def compare_regime_variants(
    inflation_pct: pd.Series, k_regimes: int = 2, n_starts: int = 20, seed: int = 0
) -> VariantComparison:
    fits = {
        name: fit_markov_switching(
            inflation_pct,
            k_regimes=k_regimes,
            n_starts=n_starts,
            seed=seed,
            switching_mean=mean,
            switching_variance=variance,
        )
        for name, (mean, variance) in VARIANT_SPECS.items()
    }
    full_labels = _is_elevated(fits["full"])
    rows = {}
    for name, fit in fits.items():
        labels = _is_elevated(fit)
        rows[name] = {
            "llf": fit.llf,
            "aic": fit.aic,
            "bic": fit.bic,
            "n_params": len(fit.raw_params),
            "mean_low_pct": fit.means[0],
            "mean_elevated_pct": fit.means[-1],
            "sd_low_pct": fit.variances[0] ** 0.5,
            "sd_elevated_pct": fit.variances[-1] ** 0.5,
            "elevated_share": float(labels.mean()),
            "agreement_with_full": float((labels == full_labels).mean()),
        }
    return VariantComparison(fits=fits, table=pd.DataFrame.from_dict(rows, orient="index"))


def vol_driven_months(
    full: pd.DataFrame, mean_only: pd.DataFrame, threshold: float = 0.5
) -> pd.DataFrame:
    """Months elevated under the full model but not under the mean-only model."""
    common = full.index.intersection(mean_only.index)
    p_full = full.loc[common, ELEVATED]
    p_mean = mean_only.loc[common, ELEVATED]
    mask = (p_full > threshold) & (p_mean <= threshold)
    return pd.DataFrame({"full_p_elevated": p_full[mask], "mean_only_p_elevated": p_mean[mask]})
