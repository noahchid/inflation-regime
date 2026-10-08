"""Moments of a one-month return pooled over a regime-switching horizon."""

import numpy as np


def horizon_state_probabilities(
    start_probs: np.ndarray, transition: np.ndarray, horizon: int
) -> np.ndarray:
    """Row h-1 is the regime distribution h months ahead: pi_0 @ P^h, h = 1..horizon."""
    probs = np.empty((horizon, len(start_probs)))
    current = np.asarray(start_probs, dtype=float)
    for h in range(horizon):
        current = current @ transition
        probs[h] = current
    return probs


def mixture_moments(
    start_probs: np.ndarray,
    transition: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a month drawn uniformly from the horizon's regime mixture."""
    k = len(start_probs)
    if means.shape[0] != k or covs.shape[0] != k:
        raise ValueError(f"means/covs must have one entry per regimes ({k})")
    weights = horizon_state_probabilities(start_probs, transition, horizon).mean(axis=0)
    mu = weights @ means
    second = np.einsum("k,kij->ij", weights, covs + np.einsum("ki,kj->kij", means, means))
    return mu, second - np.outer(mu, mu)
