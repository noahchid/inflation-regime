"""Long-only maximum-Sharpe (tangency) portfolio via its convex reformulation."""

import cvxpy as cp
import numpy as np

_SOLVED = ("optimal", "optimal_inaccurate")


class InfeasibleTangencyError(ValueError):
    """No asset has a positive expected excess return, so no long-only portfolio has Sharpe > 0."""


def max_sharpe_weights(
    mu_excess: np.ndarray, cov: np.ndarray, max_weight: float | None = None
) -> np.ndarray:
    mu = np.asarray(mu_excess, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    if not np.any(mu > 0):
        raise InfeasibleTangencyError("no asset has a positive expected excess return")
    # The weights are invariant to positive rescaling of mu and of the covariance; normalizing
    # both keeps the problem well conditioned when the best excess return is tiny (otherwise
    # mu @ y == 1 forces huge y and the solver can report a feasible problem as infeasible).
    mu = mu / mu.max()
    sigma = sigma / np.mean(np.diag(sigma))
    y = cp.Variable(len(mu))
    constraints = [mu @ y == 1, y >= 0]
    if max_weight is not None:
        constraints.append(y <= max_weight * cp.sum(y))
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(sigma))), constraints)
    problem.solve()
    if problem.status not in _SOLVED or y.value is None:
        raise RuntimeError(f"tangency optimization failed with status {problem.status!r}")
    weights = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
    return np.asarray(weights / weights.sum())


def sharpe_ratio(weights: np.ndarray, mu_excess: np.ndarray, cov: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w @ mu_excess / np.sqrt(w @ cov @ w))
