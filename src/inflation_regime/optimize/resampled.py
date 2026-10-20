"""Resampled (bootstrap) optimization: allocation uncertainty and the regime-difference test.

Each resample re-estimates regime moments from block-bootstrapped (month, regime-probability)
pairs; the Markov-switching model is not refitted per resample.

Scope of the uncertainty captured: regime-conditional weights and the regime-difference test
reflect moment-estimation uncertainty only, conditional on the point fit's smoothed regime
probabilities. Transition-matrix draws (regime-model uncertainty) affect only the horizon
question; today's regime probabilities are held fixed. Intervals for the regime-difference
test are therefore likely narrower than a full refit bootstrap would give.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inflation_regime.optimize.mixture import mixture_moments
from inflation_regime.optimize.tangency import InfeasibleTangencyError, max_sharpe_weights
from inflation_regime.regimes.moments import (
    ThinRegimeError,
    regime_moments,
    simple_excess_moments,
)
from inflation_regime.simulate.bootstrap import stationary_bootstrap_indices

MAX_FAILED_SHARE = 0.1


@dataclass(frozen=True)
class MomentPool:
    labels: tuple[str, ...]
    columns: tuple[str, ...]
    log_mean: np.ndarray
    log_cov: np.ndarray
    n_failed: int


def bootstrap_moment_pool(
    panel: pd.DataFrame,
    probs: pd.DataFrame,
    n_resamples: int,
    mean_block: float,
    rng: np.random.Generator,
) -> MomentPool:
    common = panel.index.intersection(probs.index)
    X = panel.loc[common].reset_index(drop=True)
    P = probs.loc[common].reset_index(drop=True)
    means, covs, failed = [], [], 0
    for _ in range(n_resamples):
        idx = stationary_bootstrap_indices(len(X), len(X), mean_block, rng)
        try:
            moments = regime_moments(
                X.iloc[idx].reset_index(drop=True), P.iloc[idx].reset_index(drop=True)
            )
        except ThinRegimeError:
            failed += 1
            continue
        means.append(moments.log_mean)
        covs.append(moments.log_cov)
    if failed > MAX_FAILED_SHARE * n_resamples:
        raise ThinRegimeError(
            f"{failed} of {n_resamples} resamples had a regime too thin to estimate"
        )
    return MomentPool(
        labels=tuple(str(c) for c in P.columns),
        columns=tuple(str(c) for c in X.columns),
        log_mean=np.array(means),
        log_cov=np.array(covs),
        n_failed=failed,
    )


def weights_or_nan(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    try:
        return max_sharpe_weights(mu, cov)
    except InfeasibleTangencyError:
        return np.full(len(mu), np.nan)


@dataclass(frozen=True)
class ResampledAllocations:
    questions: tuple[str, ...]
    assets: tuple[str, ...]
    weights: np.ndarray  # (m, q, a); NaN where the resample had no feasible portfolio

    def summary(self, level: float = 0.90) -> pd.DataFrame:
        tail = (1.0 - level) / 2.0 * 100.0
        rows = {}
        for qi, question in enumerate(self.questions):
            for ai, asset in enumerate(self.assets):
                w = self.weights[:, qi, ai]
                feasible = w[~np.isnan(w)]
                if len(feasible) == 0:
                    stats = (np.nan, np.nan, np.nan)
                else:
                    lo, hi = np.percentile(feasible, [tail, 100.0 - tail])
                    stats = (float(feasible.mean()), float(lo), float(hi))
                rows[(question, asset)] = {
                    "mean": stats[0],
                    "lower": stats[1],
                    "upper": stats[2],
                    "feasible_share": len(feasible) / len(w),
                }
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index = pd.MultiIndex.from_tuples(frame.index, names=["question", "asset"])
        return frame


def resampled_allocations(
    pool: MomentPool,
    regime_labels: Sequence[str],
    start_probs: np.ndarray,
    transitions: np.ndarray,
    horizon: int,
    assets: Sequence[str],
    static_label: str = "all",
) -> ResampledAllocations:
    m = pool.log_mean.shape[0]
    if transitions.shape[0] != m:
        raise ValueError(f"need one transition matrix per resample ({m})")
    questions = (*regime_labels, "static", "horizon")
    weights = np.empty((m, len(questions), len(assets)))
    for b in range(m):
        regime_mu, regime_cov = [], []
        for qi, label in enumerate(regime_labels):
            li = pool.labels.index(label)
            mu, cov = simple_excess_moments(
                pool.log_mean[b, li], pool.log_cov[b, li], pool.columns, assets
            )
            regime_mu.append(mu)
            regime_cov.append(cov)
            weights[b, qi] = weights_or_nan(mu, cov)
        si = pool.labels.index(static_label)
        mu, cov = simple_excess_moments(
            pool.log_mean[b, si], pool.log_cov[b, si], pool.columns, assets
        )
        weights[b, len(regime_labels)] = weights_or_nan(mu, cov)
        mu, cov = mixture_moments(
            start_probs, transitions[b], np.array(regime_mu), np.array(regime_cov), horizon
        )
        weights[b, len(regime_labels) + 1] = weights_or_nan(mu, cov)
    return ResampledAllocations(questions=questions, assets=tuple(assets), weights=weights)


def regime_difference(
    resampled: ResampledAllocations, high: str, low: str, level: float = 0.90
) -> pd.DataFrame:
    """Bootstrap distribution of w_high - w_low; regime-dependent if the interval excludes 0."""
    q = list(resampled.questions)
    diff = resampled.weights[:, q.index(high)] - resampled.weights[:, q.index(low)]
    usable = ~np.isnan(diff).any(axis=1)
    tail = (1.0 - level) / 2.0 * 100.0
    rows = {}
    for ai, asset in enumerate(resampled.assets):
        d = diff[usable, ai]
        lo, hi = np.percentile(d, [tail, 100.0 - tail]) if len(d) else (np.nan, np.nan)
        rows[asset] = {
            "mean_diff": float(d.mean()) if len(d) else np.nan,
            "lower": float(lo),
            "upper": float(hi),
            "n_used": int(usable.sum()),
            "regime_dependent": bool(lo > 0 or hi < 0),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
