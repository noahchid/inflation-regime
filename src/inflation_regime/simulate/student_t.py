"""Regime-conditional multivariate Student-t return engine."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_t


def fit_pooled_df(
    X: np.ndarray,
    probs: np.ndarray,
    log_mean: np.ndarray,
    log_cov: np.ndarray,
    bounds: tuple[float, float] = (2.1, 200.0),
) -> float:
    """One degrees-of-freedom parameter shared by all regimes (probability-weighted MLE).

    Location and covariance stay at their estimates; the high-inflation sample is too thin
    to estimate tail thickness per regime.
    """

    def negative_loglik(df: float) -> float:
        total = 0.0
        for k in range(probs.shape[1]):
            shape = log_cov[k] * (df - 2.0) / df
            total += float(probs[:, k] @ multivariate_t(log_mean[k], shape, df=df).logpdf(X))
        return -total

    result = minimize_scalar(
        negative_loglik, bounds=bounds, method="bounded", options={"xatol": 1e-3}
    )
    return float(result.x)


def simulate_student_t(
    regime_paths: np.ndarray,
    log_mean: np.ndarray,
    log_cov: np.ndarray,
    df: float,
    rng: np.random.Generator,
    pool_index: np.ndarray | None = None,
) -> np.ndarray:
    """Monthly log returns: per-path parameter set, per-month regime, multivariate t shocks."""
    if df <= 2.0:
        raise ValueError("df must exceed 2 for a finite covariance")
    n_paths, horizon = regime_paths.shape
    m, _, d = log_mean.shape
    if pool_index is None:
        if m != 1:
            raise ValueError("pool_index is required when there are several parameter sets")
        pool_index = np.zeros(n_paths, dtype=int)
    chol = np.linalg.cholesky(log_cov * (df - 2.0) / df)
    out = np.empty((n_paths, horizon, d))
    for h in range(horizon):
        state = regime_paths[:, h]
        z = rng.standard_normal((n_paths, d))
        mixing = np.sqrt(rng.chisquare(df, size=n_paths) / df)
        shocks = np.einsum("nij,nj->ni", chol[pool_index, state], z) / mixing[:, None]
        out[:, h] = log_mean[pool_index, state] + shocks
    return out
