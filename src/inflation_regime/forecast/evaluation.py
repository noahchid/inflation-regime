"""Predictive densities and forecast-accuracy statistics."""

import numpy as np
from scipy import stats
from scipy.special import logsumexp


def mixture_logpdf(
    y: np.ndarray, weights: np.ndarray, means: np.ndarray, sds: np.ndarray
) -> np.ndarray:
    y = np.asarray(y, dtype=float)[:, None]
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)
    return np.asarray(logsumexp(log_weights + stats.norm.logpdf(y, means, sds), axis=1))


def mixture_cdf(
    y: np.ndarray, weights: np.ndarray, means: np.ndarray, sds: np.ndarray
) -> np.ndarray:
    y = np.asarray(y, dtype=float)[:, None]
    return np.asarray((weights * stats.norm.cdf(y, means, sds)).sum(axis=1))


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def mae(errors: np.ndarray) -> float:
    return float(np.mean(np.abs(errors)))


def newey_west_variance(x: np.ndarray, lag: int, kernel: str = "bartlett") -> float:
    """Long-run variance with population autocovariances up to `lag`.

    `bartlett` (Newey-West) weights are always non-negative; `rectangular` (truncated) is the
    estimator the Harvey-Leybourne-Newbold correction was derived for.
    """
    if kernel not in ("bartlett", "rectangular"):
        raise ValueError(f"unknown kernel {kernel!r}")
    centered = np.asarray(x, dtype=float) - np.mean(x)
    n = len(centered)
    total = float(centered @ centered) / n
    for j in range(1, lag + 1):
        gamma = float(centered[j:] @ centered[:-j]) / n
        weight = 1.0 - j / (lag + 1) if kernel == "bartlett" else 1.0
        total += 2.0 * weight * gamma
    return total


def diebold_mariano(
    errors_a: np.ndarray, errors_b: np.ndarray, horizon: int
) -> tuple[float, float]:
    """DM test of equal squared-error accuracy; positive statistic => model b is better.

    Uses the rectangular long-run variance with lag h-1 (falling back to Bartlett when that
    estimate is not positive) and the Harvey-Leybourne-Newbold small-sample correction.
    """
    d = np.square(errors_a) - np.square(errors_b)
    n = len(d)
    if n <= 2 * horizon:
        return float("nan"), float("nan")
    mean_d = float(d.mean())
    variance = newey_west_variance(d, horizon - 1, kernel="rectangular")
    if variance <= 0.0:
        variance = newey_west_variance(d, horizon - 1, kernel="bartlett")
    if variance <= 0.0:
        return (0.0, 1.0) if mean_d == 0.0 else (float(np.sign(mean_d) * np.inf), 0.0)
    stat = mean_d / np.sqrt(variance / n)
    stat *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    p_value = 2.0 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p_value)


def pit_uniformity(pit: np.ndarray, bins: int) -> tuple[np.ndarray, float]:
    counts, _ = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    return counts, float(stats.chisquare(counts).pvalue)
