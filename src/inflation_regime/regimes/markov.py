"""Markov-switching model of monthly inflation with switching mean and variance."""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

REGIME_LABELS: dict[int, tuple[str, ...]] = {
    2: ("low", "elevated"),
    3: ("low", "moderate", "high"),
}
# Fits within this log-likelihood of the best whose sorted means differ by more than this
# many percentage points indicate a poorly identified model.
_LLF_TIE = 1.0
_MEAN_DISAGREEMENT_PCT = 0.5


class RegimeIdentificationWarning(UserWarning):
    """Near-optimal fits disagree materially about the regime means."""


@dataclass(frozen=True)
class RegimeFit:
    labels: tuple[str, ...]
    smoothed: pd.DataFrame
    filtered: pd.DataFrame
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    llf: float
    aic: float
    bic: float
    raw_params: pd.Series
    raw_cov: pd.DataFrame
    state_order: tuple[int, ...]
    transition_dirichlet: np.ndarray | None = None

    @property
    def expected_durations(self) -> np.ndarray:
        return np.asarray(1.0 / (1.0 - np.diag(self.transition)))

    def current_probabilities(self) -> np.ndarray:
        return self.filtered.iloc[-1].to_numpy(dtype=float)


def annualized_inflation_pct(log_inflation: pd.Series) -> pd.Series:
    return 1200.0 * log_inflation


def _random_start(
    param_names: list[str], y: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    transition = np.empty((k, k))
    for i in range(k):
        stay = rng.uniform(0.80, 0.99)
        transition[i] = np.insert(rng.dirichlet(np.ones(k - 1)) * (1.0 - stay), i, stay)
    candidates = np.quantile(y, np.linspace(0.05, 0.95, 19))
    consts = np.sort(rng.choice(candidates, size=k, replace=False))
    variance = float(np.var(y))
    values: dict[str, float] = {}
    for name in param_names:
        if name.startswith("p["):
            j, i = (int(x) for x in name[2:-1].split("->"))
            values[name] = float(transition[j, i])
        elif name.startswith("const["):
            values[name] = float(consts[int(name[6:-1])])
        elif name == "const":
            values[name] = float(np.median(y))
        elif name.startswith("sigma2"):
            values[name] = variance * rng.uniform(0.1, 1.5)
        elif name.startswith("ar.L"):
            values[name] = rng.uniform(0.0, 0.6)
        else:
            raise ValueError(f"unexpected Markov-switching parameter {name!r}")
    return np.array([values[n] for n in param_names])


def _regime_values(params: pd.Series, base: str, k: int) -> np.ndarray:
    """Per-regime values of `base` ('const' or 'sigma2'), repeating a shared parameter."""
    if f"{base}[0]" in params.index:
        return np.array([params[f"{base}[{i}]"] for i in range(k)], dtype=float)
    return np.full(k, float(params[base]))


def _ordering_key(params: pd.Series, k: int) -> np.ndarray:
    """Regimes are ordered by mean, or by volatility (pp) when only the variance switches."""
    if "const[0]" in params.index:
        return _regime_values(params, "const", k)
    return np.sqrt(_regime_values(params, "sigma2", k))


def _sorted_key(res: Any, k: int) -> np.ndarray:
    params = pd.Series(np.asarray(res.params), index=res.model.param_names)
    return np.sort(_ordering_key(params, k))


def _check_identification(results: list[Any], k: int) -> None:
    best = results[0]
    best_key = _sorted_key(best, k)
    for other in results[1:]:
        if best.llf - other.llf >= _LLF_TIE:
            break
        gap = np.max(np.abs(_sorted_key(other, k) - best_key))
        if gap > _MEAN_DISAGREEMENT_PCT:
            warnings.warn(
                f"near-optimal Markov-switching fits disagree on regimes by {gap:.2f} pp",
                RegimeIdentificationWarning,
                stacklevel=3,
            )
            return


def _to_regime_fit(res: Any, k: int) -> RegimeFit:
    names = list(res.model.param_names)
    params = pd.Series(np.asarray(res.params), index=names)
    consts = _regime_values(params, "const", k)
    variances = _regime_values(params, "sigma2", k)
    order = [int(i) for i in np.argsort(_ordering_key(params, k), kind="stable")]
    labels = REGIME_LABELS[k]
    column_stochastic = np.asarray(res.regime_transition)[:, :, 0]
    transition = column_stochastic.T[np.ix_(order, order)]

    def reorder(probs: pd.DataFrame) -> pd.DataFrame:
        values = np.asarray(probs)[:, order]
        return pd.DataFrame(values, index=probs.index, columns=list(labels))

    return RegimeFit(
        labels=labels,
        smoothed=reorder(res.smoothed_marginal_probabilities),
        filtered=reorder(res.filtered_marginal_probabilities),
        transition=transition,
        means=consts[order],
        variances=variances[order],
        llf=float(res.llf),
        aic=float(res.aic),
        bic=float(res.bic),
        raw_params=params,
        raw_cov=pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names),
        state_order=tuple(order),
    )


def fit_markov_switching(
    inflation_pct: pd.Series,
    k_regimes: int = 2,
    n_starts: int = 20,
    seed: int = 0,
    switching_mean: bool = True,
    switching_variance: bool = True,
    order: int = 0,
) -> RegimeFit:
    """Fit from multiple starting points and keep the maximum-likelihood solution.

    With `switching_mean=False` only the variance switches; regimes are then ordered by
    volatility, so "elevated" means the high-volatility state. With `order >= 1` the
    deviations from the regime mean follow a (non-switching) AR(order) process, and the
    probabilities start `order` months after the series.
    """
    if k_regimes not in REGIME_LABELS:
        raise ValueError(f"k_regimes must be one of {sorted(REGIME_LABELS)}")
    if not (switching_mean or switching_variance):
        raise ValueError("at least one of the mean or the variance must switch")
    y = inflation_pct.astype(float)
    model: Any
    if order > 0:
        model = MarkovAutoregression(
            y,
            k_regimes=k_regimes,
            order=order,
            trend="c",
            switching_ar=False,
            switching_trend=switching_mean,
            switching_variance=switching_variance,
        )
    else:
        model = MarkovRegression(
            y,
            k_regimes=k_regimes,
            trend="c",
            switching_trend=switching_mean,
            switching_variance=switching_variance,
        )
    rng = np.random.default_rng(seed)
    names = list(model.param_names)
    starts = [np.asarray(model.start_params)] + [
        _random_start(names, y.to_numpy(), k_regimes, rng) for _ in range(n_starts - 1)
    ]
    results: list[Any] = []
    for start in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.fit(start_params=start, disp=False, maxiter=1000)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.isfinite(res.llf):
            results.append(res)
    if not results:
        raise RuntimeError(f"Markov-switching fit failed for all {n_starts} starts")
    results.sort(key=lambda r: float(r.llf), reverse=True)
    _check_identification(results, k_regimes)
    return _to_regime_fit(results[0], k_regimes)
