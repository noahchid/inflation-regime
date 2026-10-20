"""Regime-conditional stationary bootstrap of historical months."""

import numpy as np
import pandas as pd


def hard_labels(probs: pd.DataFrame) -> np.ndarray:
    return np.asarray(probs.to_numpy(dtype=float).argmax(axis=1), dtype=int)


def window_labels(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """Label 0 for months inside [start, end], -1 elsewhere (used for historical replays)."""
    months = index.to_period("M")
    inside = (months >= pd.Period(start, "M")) & (months <= pd.Period(end, "M"))
    if not inside.any():
        raise ValueError(f"no months between {start} and {end}")
    return np.where(inside, 0, -1)


def regime_bootstrap_indices(
    labels: np.ndarray, regime_paths: np.ndarray, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    n_obs = len(labels)
    n_paths, horizon = regime_paths.shape
    pools = {int(r): np.flatnonzero(labels == r) for r in np.unique(regime_paths)}
    for regime, members in pools.items():
        if len(members) == 0:
            raise ValueError(f"no historical months labelled regime {regime}")
    out = np.empty((n_paths, horizon), dtype=int)
    current = np.full(n_paths, -1)
    for h in range(horizon):
        state = regime_paths[:, h]
        nxt = current + 1
        has_next = (current >= 0) & (nxt < n_obs)
        same_regime = np.zeros(n_paths, dtype=bool)
        same_regime[has_next] = labels[nxt[has_next]] == state[has_next]
        cont = same_regime & (rng.random(n_paths) >= 1.0 / mean_block)
        current = np.where(cont, nxt, current)
        for regime, members in pools.items():
            restart = ~cont & (state == regime)
            if restart.any():
                current[restart] = rng.choice(members, size=int(restart.sum()))
        out[:, h] = current
    return out


def simulate_regime_bootstrap(
    history: np.ndarray,
    labels: np.ndarray,
    regime_paths: np.ndarray,
    mean_block: float,
    rng: np.random.Generator,
) -> np.ndarray:
    indices = regime_bootstrap_indices(labels, regime_paths, mean_block, rng)
    return np.asarray(np.asarray(history)[indices])
