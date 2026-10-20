"""Walk-forward inflation forecasts: ARIMA baseline vs Markov-switching mixture.

Models are re-estimated every `refit_every_months` origins on data up to the origin only;
between re-fits ARIMA is re-applied and the MS model re-filtered with fixed parameters.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from inflation_regime.config import ForecastConfig
from inflation_regime.data.parsers import month_end_index
from inflation_regime.forecast.evaluation import (
    diebold_mariano,
    mae,
    mixture_cdf,
    mixture_logpdf,
    pit_uniformity,
    rmse,
)
from inflation_regime.regimes.markov import RegimeFit, fit_markov_switching

MODELS = ("arima", "ms")
FORECAST_COLUMNS = (
    "model",
    "origin",
    "horizon",
    "target",
    "actual",
    "w_0",
    "w_1",
    "mu_0",
    "mu_1",
    "sd_0",
    "sd_1",
)
SIGNIFICANCE = 0.05


def select_arima(y: np.ndarray, max_order: int) -> Any:
    best: Any = None
    for p in range(max_order + 1):
        for q in range(max_order + 1):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(y, order=(p, 0, q), trend="c").fit()
            except (np.linalg.LinAlgError, ValueError):
                continue
            if np.isfinite(res.aic) and (best is None or res.aic < best.aic):
                best = res
    if best is None:
        raise RuntimeError("no ARIMA order could be fitted")
    return best


def arima_predictive(res: Any, horizons: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    forecast = res.get_forecast(max(horizons))
    means = np.asarray(forecast.predicted_mean, dtype=float)
    sds = np.asarray(forecast.se_mean, dtype=float)
    idx = [h - 1 for h in horizons]
    return means[idx], sds[idx]


def ms_filtered_now(fit: RegimeFit, y: np.ndarray) -> np.ndarray:
    model = MarkovRegression(y, k_regimes=len(fit.labels), trend="c", switching_variance=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.filter(fit.raw_params.to_numpy(dtype=float))
    last = np.asarray(res.filtered_marginal_probabilities)[-1]
    return np.asarray(last[list(fit.state_order)])


def ms_predictive(
    fit: RegimeFit, filtered: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = filtered @ np.linalg.matrix_power(fit.transition, horizon)
    return weights, fit.means, np.sqrt(fit.variances)


def walk_forward_forecasts(y: pd.Series, cfg: ForecastConfig, seed: int) -> pd.DataFrame:
    values = y.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(y.index)
    first = int(
        dates.searchsorted(month_end_index(pd.PeriodIndex([cfg.first_origin], freq="M"))[0])
    )
    last_origin = len(values) - min(cfg.horizons)
    if first >= last_origin:
        raise ValueError("first_origin leaves no out-of-sample targets")
    rows: list[dict[str, Any]] = []
    arima_res: Any = None
    ms_fit: RegimeFit | None = None
    for i, pos in enumerate(range(first, last_origin)):
        train = values[: pos + 1]
        if i % cfg.refit_every_months == 0 or arima_res is None or ms_fit is None:
            arima_res = select_arima(train, cfg.max_arma_order)
            ms_fit = fit_markov_switching(pd.Series(train), n_starts=cfg.n_starts, seed=seed)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arima_res = arima_res.apply(train)
        means, sds = arima_predictive(arima_res, cfg.horizons)
        filtered = ms_filtered_now(ms_fit, train)
        for j, h in enumerate(cfg.horizons):
            target = pos + h
            if target >= len(values):
                continue
            base = {
                "origin": dates[pos],
                "horizon": h,
                "target": dates[target],
                "actual": values[target],
            }
            rows.append(
                {
                    **base,
                    "model": "arima",
                    "w_0": 1.0,
                    "w_1": 0.0,
                    "mu_0": means[j],
                    "mu_1": means[j],
                    "sd_0": sds[j],
                    "sd_1": sds[j],
                }
            )
            w, mu, sd = ms_predictive(ms_fit, filtered, h)
            rows.append(
                {
                    **base,
                    "model": "ms",
                    "w_0": w[0],
                    "w_1": w[1],
                    "mu_0": mu[0],
                    "mu_1": mu[1],
                    "sd_0": sd[0],
                    "sd_1": sd[1],
                }
            )
    return pd.DataFrame(rows, columns=list(FORECAST_COLUMNS))


@dataclass(frozen=True)
class ForecastEvaluation:
    accuracy: pd.DataFrame
    dm: pd.DataFrame
    pit: pd.DataFrame


def _components(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        frame[["w_0", "w_1"]].to_numpy(dtype=float),
        frame[["mu_0", "mu_1"]].to_numpy(dtype=float),
        frame[["sd_0", "sd_1"]].to_numpy(dtype=float),
    )


def evaluate_forecasts(
    forecasts: pd.DataFrame, horizons: Sequence[int], pit_bins: int
) -> ForecastEvaluation:
    accuracy: dict[tuple[int, str], dict[str, float]] = {}
    dm: dict[int, dict[str, Any]] = {}
    pit_rows: dict[tuple[int, str, int], dict[str, int]] = {}
    for h in horizons:
        errors: dict[str, np.ndarray] = {}
        for model in MODELS:
            sub = forecasts[(forecasts["horizon"] == h) & (forecasts["model"] == model)]
            sub = sub.sort_values("origin")
            if sub.empty:
                accuracy[(h, model)] = {
                    "n": 0,
                    "rmse": np.nan,
                    "mae": np.nan,
                    "log_score": np.nan,
                    "pit_chi2_p": np.nan,
                }
                errors[model] = np.empty(0)
                continue
            w, mu, sd = _components(sub)
            actual = sub["actual"].to_numpy(dtype=float)
            errors[model] = actual - (w * mu).sum(axis=1)
            counts, p_value = pit_uniformity(mixture_cdf(actual, w, mu, sd), pit_bins)
            accuracy[(h, model)] = {
                "n": len(sub),
                "rmse": rmse(errors[model]),
                "mae": mae(errors[model]),
                "log_score": float(mixture_logpdf(actual, w, mu, sd).mean()),
                "pit_chi2_p": p_value,
            }
            for b, count in enumerate(counts):
                pit_rows[(h, model, b)] = {"count": int(count)}
        stat, p = diebold_mariano(errors["arima"], errors["ms"], h)
        if np.isnan(p) or p >= SIGNIFICANCE:
            better = "neither"
        else:
            better = "ms" if stat > 0 else "arima"
        dm[h] = {"n": len(errors["ms"]), "dm_stat": stat, "p_value": p, "more_accurate": better}
    acc = pd.DataFrame.from_dict(accuracy, orient="index")
    acc.index = pd.MultiIndex.from_tuples(acc.index, names=["horizon", "model"])
    pit = pd.DataFrame.from_dict(pit_rows, orient="index")
    if not pit.empty:
        pit.index = pd.MultiIndex.from_tuples(pit.index, names=["horizon", "model", "bin"])
    dm_frame = pd.DataFrame.from_dict(dm, orient="index").rename_axis("horizon")
    return ForecastEvaluation(accuracy=acc, dm=dm_frame, pit=pit)


def write_forecast_outputs(
    forecasts: pd.DataFrame, evaluation: ForecastEvaluation, out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "forecasts.csv": forecasts.set_index(["model", "origin", "horizon"]),
        "forecast_accuracy.csv": evaluation.accuracy,
        "forecast_dm.csv": evaluation.dm,
        "forecast_pit.csv": evaluation.pit,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        table.to_csv(path)
        paths.append(path)
    return paths
