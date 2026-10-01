"""Probability-weighted regime moments, Ledoit-Wolf shrinkage, and log→simple conversion."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_OBS_PER_VARIABLE = 3


class ThinRegimeError(ValueError):
    """A regime has too few effective observations to estimate its covariance."""


@dataclass(frozen=True)
class RegimeMoments:
    labels: tuple[str, ...]
    columns: tuple[str, ...]
    log_mean: np.ndarray
    log_cov: np.ndarray
    effective_n: np.ndarray

    def for_regime(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        k = self.labels.index(label)
        return self.log_mean[k], self.log_cov[k]


def effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / np.sum(w**2))


def _normalized(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    w = np.asarray(weights, dtype=float)
    if X.ndim != 2 or w.shape != (X.shape[0],):
        raise ValueError("X must be (n, p) and weights must be (n,)")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return X, w / w.sum()


def weighted_mean_cov(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X, w = _normalized(X, weights)
    mean = w @ X
    centered = X - mean
    return mean, (centered * w[:, None]).T @ centered


def _ledoit_wolf_core(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    S = (Z * w[:, None]).T @ Z
    p = S.shape[0]
    target_scale = np.trace(S) / p
    d2 = float(np.sum((S - target_scale * np.eye(p)) ** 2))
    if d2 == 0.0:
        return np.asarray(S)
    deviations = np.einsum("ti,tj->tij", Z, Z) - S
    b2 = min(float(np.sum(w**2 * np.sum(deviations**2, axis=(1, 2)))), d2)
    shrinkage = b2 / d2
    return np.asarray(shrinkage * target_scale * np.eye(p) + (1.0 - shrinkage) * S)


def weighted_ledoit_wolf(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and Ledoit-Wolf covariance, shrinking correlations (standardized data)."""
    X, w = _normalized(X, weights)
    mean = w @ X
    centered = X - mean
    sd = np.sqrt(w @ centered**2)
    if np.any(sd == 0):
        raise ValueError("cannot shrink a covariance with a zero-variance column")
    shrunk = _ledoit_wolf_core(centered / sd, w)
    return mean, shrunk * np.outer(sd, sd)


def regime_moments(panel: pd.DataFrame, probs: pd.DataFrame, shrink: bool = True) -> RegimeMoments:
    common = panel.index.intersection(probs.index)
    if len(common) == 0:
        raise ValueError("panel and regime probabilities share no dates")
    X = panel.loc[common].to_numpy(dtype=float)
    n_vars = X.shape[1]
    means, covs, n_effs = [], [], []
    for label in probs.columns:
        w = probs.loc[common, label].to_numpy(dtype=float)
        n_eff = effective_sample_size(w) if w.sum() > 0 else 0.0
        if n_eff < MIN_OBS_PER_VARIABLE * n_vars:
            raise ThinRegimeError(
                f"regime '{label}' has {n_eff:.1f} effective months; "
                f"need at least {MIN_OBS_PER_VARIABLE * n_vars}"
            )
        mean, cov = weighted_ledoit_wolf(X, w) if shrink else weighted_mean_cov(X, w)
        means.append(mean)
        covs.append(cov)
        n_effs.append(n_eff)
    return RegimeMoments(
        labels=tuple(str(c) for c in probs.columns),
        columns=tuple(str(c) for c in panel.columns),
        log_mean=np.array(means),
        log_cov=np.array(covs),
        effective_n=np.array(n_effs),
    )


def unconditional_moments(panel: pd.DataFrame, shrink: bool = True) -> RegimeMoments:
    probs = pd.DataFrame({"all": np.ones(len(panel))}, index=panel.index)
    return regime_moments(panel, probs, shrink=shrink)


def simple_excess_moments(
    log_mean: np.ndarray,
    log_cov: np.ndarray,
    columns: Sequence[str],
    assets: Sequence[str],
    cash: str = "cash",
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of simple returns in excess of cash, assuming joint lognormality."""
    gross_mean = np.exp(log_mean + np.diag(log_cov) / 2.0)
    simple_cov = np.outer(gross_mean, gross_mean) * np.expm1(log_cov)
    cols = list(columns)
    A = np.zeros((len(assets), len(cols)))
    for row, asset in enumerate(assets):
        A[row, cols.index(asset)] = 1.0
    A[:, cols.index(cash)] -= 1.0
    return A @ (gross_mean - 1.0), A @ simple_cov @ A.T
