"""Threshold-based regime definitions used as robustness checks against the MS model."""

import numpy as np
import pandas as pd

from inflation_regime.regimes.markov import REGIME_LABELS, RegimeFit


def yoy_inflation_pct(log_inflation: pd.Series) -> pd.Series:
    rolling = log_inflation.rolling(12).sum()
    yoy = pd.Series(100.0 * np.expm1(rolling.to_numpy()), index=rolling.index)
    return yoy.dropna()


def absolute_regime(yoy_pct: pd.Series, threshold: float = 4.0) -> pd.Series:
    return (yoy_pct > threshold).astype(int)


def relative_regime(yoy_pct: pd.Series, window_years: int = 10, margin: float = 0.0) -> pd.Series:
    """Elevated when YoY inflation exceeds its trailing mean (excluding the current month)."""
    baseline = yoy_pct.rolling(window_years * 12).mean().shift(1)
    valid = baseline.notna()
    return (yoy_pct[valid] > baseline[valid] + margin).astype(int)


def labels_to_probabilities(labels: pd.Series, k: int = 2) -> pd.DataFrame:
    names = REGIME_LABELS[k]
    one_hot = np.eye(k)[labels.to_numpy(dtype=int)]
    return pd.DataFrame(one_hot, index=labels.index, columns=list(names))


def count_transition_matrix(labels: pd.Series, k: int = 2, prior: float = 0.0) -> np.ndarray:
    """Row-stochastic transition matrix from consecutive-label counts plus a uniform prior."""
    states = labels.to_numpy(dtype=int)
    counts = np.zeros((k, k))
    np.add.at(counts, (states[:-1], states[1:]), 1.0)
    counts += prior
    totals = counts.sum(axis=1)
    for i, total in enumerate(totals):
        if total == 0:
            raise ValueError(f"regime '{REGIME_LABELS[k][i]}' is never left; cannot estimate row")
    return np.asarray(counts / totals[:, None])


def threshold_fit(
    labels: pd.Series, inflation_pct: pd.Series, k: int = 2, prior: float = 1.0
) -> RegimeFit:
    """A RegimeFit from hard threshold labels, so threshold definitions reuse the MS pipeline."""
    states = labels.to_numpy(dtype=int)
    names = REGIME_LABELS[k]
    y = inflation_pct.reindex(labels.index).to_numpy(dtype=float)
    for r in range(k):
        if not np.any(states == r):
            raise ValueError(f"regime '{names[r]}' has no months under this definition")
    counts = np.zeros((k, k))
    np.add.at(counts, (states[:-1], states[1:]), 1.0)
    probs = labels_to_probabilities(labels, k)
    return RegimeFit(
        labels=names,
        smoothed=probs,
        filtered=probs.copy(),
        transition=count_transition_matrix(labels, k, prior=prior),
        means=np.array([y[states == r].mean() for r in range(k)]),
        variances=np.array([y[states == r].var() for r in range(k)]),
        llf=float("nan"),
        aic=float("nan"),
        bic=float("nan"),
        raw_params=pd.Series(dtype=float),
        raw_cov=pd.DataFrame(dtype=float),
        state_order=tuple(range(k)),
        transition_dirichlet=counts + prior,
    )
