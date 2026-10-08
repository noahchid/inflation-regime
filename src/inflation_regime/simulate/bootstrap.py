"""Politis-Romano stationary block bootstrap."""

import numpy as np


def stationary_bootstrap_indices(
    n_obs: int, n_draws: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Indices into a length-`n_obs` series with geometric block lengths of mean `mean_block`."""
    if n_obs < 1:
        raise ValueError("n_obs must be at least 1")
    if mean_block < 1.0:
        raise ValueError("mean_block must be at least 1")
    restart = rng.random(n_draws) < 1.0 / mean_block
    starts = rng.integers(n_obs, size=n_draws)
    idx = np.empty(n_draws, dtype=int)
    idx[0] = starts[0]
    for t in range(1, n_draws):
        idx[t] = starts[t] if restart[t] else (idx[t - 1] + 1) % n_obs
    return idx
