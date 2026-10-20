"""Simulated regime paths, with transition-matrix uncertainty from the MS estimates."""

import numpy as np

from inflation_regime.regimes.markov import RegimeFit


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of the last axis onto the probability simplex (Duchi et al. 2008)."""
    v = np.asarray(v, dtype=float)
    k = v.shape[-1]
    u = -np.sort(-v, axis=-1)
    css = np.cumsum(u, axis=-1) - 1.0
    rho = np.count_nonzero(u - css / np.arange(1, k + 1) > 0, axis=-1)
    theta = np.take_along_axis(css, (rho - 1)[..., None], axis=-1) / rho[..., None]
    return np.asarray(np.maximum(v - theta, 0.0))


def _multivariate_normal(
    mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    return np.asarray(mean + rng.standard_normal((n, len(mean))) @ root.T)


def draw_transition_matrices(fit: RegimeFit, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Transition-matrix draws: Dirichlet for threshold fits, asymptotic normal for MS fits."""
    if fit.transition_dirichlet is not None:
        alpha = fit.transition_dirichlet
        return np.stack([rng.dirichlet(row, size=n_draws) for row in alpha], axis=1)
    names = [str(n) for n in fit.raw_params.index if str(n).startswith("p[")]
    cov = fit.raw_cov.loc[names, names].to_numpy(dtype=float)
    if not np.all(np.isfinite(cov)):
        raise ValueError("transition-parameter covariance is not finite; cannot draw uncertainty")
    draws = _multivariate_normal(fit.raw_params[names].to_numpy(dtype=float), cov, n_draws, rng)
    k = len(fit.labels)
    raw = np.zeros((n_draws, k, k))  # raw[:, j, i] = P(next = i | current = j), statsmodels order
    for col, name in enumerate(names):
        j, i = (int(x) for x in name[2:-1].split("->"))
        raw[:, j, i] = draws[:, col]
    raw[:, :, k - 1] = 1.0 - raw[:, :, : k - 1].sum(axis=2)
    raw = project_to_simplex(raw)
    order = list(fit.state_order)
    return raw[:, order][:, :, order]


def simulate_regime_paths(
    start_probs: np.ndarray,
    transitions: np.ndarray,
    n_paths: int,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw today's state from `start_probs`, then `horizon` months from the transition matrix."""
    trans = np.asarray(transitions, dtype=float)
    k = trans.shape[-1]
    if trans.ndim == 2:
        trans = np.broadcast_to(trans, (n_paths, k, k))
    state = rng.choice(k, size=n_paths, p=np.asarray(start_probs, dtype=float))
    rows = np.arange(n_paths)
    paths = np.empty((n_paths, horizon), dtype=int)
    for h in range(horizon):
        cumulative = np.cumsum(trans[rows, state], axis=1)
        u = rng.random(n_paths)[:, None]
        state = np.minimum((u > cumulative).sum(axis=1), k - 1)
        paths[:, h] = state
    return paths


def constant_regime_paths(n_paths: int, horizon: int, regime: int) -> np.ndarray:
    return np.full((n_paths, horizon), regime, dtype=int)


def switch_regime_paths(
    n_paths: int, horizon: int, before: int, after: int, switch_month: int
) -> np.ndarray:
    paths = np.full((n_paths, horizon), after, dtype=int)
    paths[:, :switch_month] = before
    return paths
