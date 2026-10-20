# Plan 3 — Forecast Comparison, Backtest & Robustness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the evidence the write-up rests on:
- A walk-forward ARIMA vs Markov-switching inflation forecast comparison: RMSE, MAE, Diebold-Mariano, log score and PIT.
- A walk-forward backtest of regime-aware allocations against static and simple benchmarks, with a Sharpe-difference test. **This is the highlight of the phase:** besides the CSVs it renders a self-contained, fully documented write-up, `docs/BACKTEST.md` (Task 7), whose numbers come straight from the results so they cannot go stale.
- A robustness grid across regime definitions (MS variants including AR(1) and 3-state; absolute and relative thresholds) and simulation settings (block length, rebalancing, parameter uncertainty, commodities in or out).

**Architecture:**
- Plan 2's `stress.py` is refactored around a per-model entry point, `analyze_regime_model(panel, fit, ...)`. That lets any `RegimeFit` (MS, MS-AR(1), 3-state, threshold-based) and any asset subset reuse the full simulation, resampling and stress machinery.
- New `forecast/` package: evaluation statistics plus the walk-forward engine.
- New `backtest.py`, `backtest_report.py` and `robustness.py`.
- Three new CLI commands: `forecast`, `backtest` (which also renders `docs/BACKTEST.md`), and `robustness`.
- Walk-forward procedures re-fit on a schedule (annually by default) and re-filter monthly with fixed parameters. Look-ahead freedom is pinned by corruption tests.

**Tech Stack:** Python 3.12, numpy, pandas, scipy (`stats`, `special.logsumexp`), statsmodels (`MarkovRegression`, `MarkovAutoregression`, `arima.model.ARIMA`), Plan 1–2 modules, pytest.

**Spec:** `docs/superpowers/specs/2026-09-30-inflation-regime-design.md`. This plan implements:
- §4.3: alternative regime definitions, 3-state and AR(1) variants, the episode sanity check.
- §4.4: forecast comparison.
- §8: walk-forward backtest.
- The robustness parts of §5–§6: block length 3/12, annual rebalancing, and threshold transition draws (Dirichlet).

**Plan 4** (figures and the templated `docs/REPORT.md`) follows and consumes the CSVs written here.

**Carry-forward items from Plans 1–2 handled here:**
- Relative-threshold regimes use the full CPI history back to 1947, so the 10y and 20y windows cover the whole sample.
- Dirichlet transition draws for threshold definitions.
- `stress.py` aligns the panel to the fit's probability index instead of assuming positional alignment. This is required now: MS-AR(1) drops the first month.

## Global Constraints

- All Plan 1–2 Global Constraints still apply:
  - Python ≥3.12 and uv.
  - ruff, mypy strict and pytest green after every task.
  - No network in default tests.
  - Commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - `set -o pipefail` on every piped check.
  - All randomness via `make_rng(seed, *keys)`.
  - The commodity series is labeled `commodity_spot_proxy` in every written CSV.
- Work on branch `feat/plan3-analytics`, created from `feat/plan2-simulation`. Open a stacked PR against `feat/plan2-simulation` at the end.
- **No look-ahead.** Every quantity used at a forecast origin or backtest decision date `t` must be computable from data dated `≤ t`. Each walk-forward module has a test that corrupts all data after `t` and asserts outputs at `t` are unchanged.
- Forecast target: the single month `t+h` of annualized monthly log CPI inflation (`1200 × Δlog CPI`), in percent. Horizons are counted in months.
- Robustness runs reuse one RNG key per regime definition across all simulation-setting variants (common random numbers), so differences reflect settings, not simulation noise.

## Review Focus

1. **Look-ahead in walk-forward code.** Refit schedules, ARIMA re-application and MS filtering must use only `y[:t]` and `panel[:t]`. Pinned by corruption tests in Tasks 5 and 6.
2. **A robustness definition that cannot be estimated** — for example, no months above a threshold, a window longer than the history, or a thin regime. It becomes a `failed: …` row and the grid completes. Pinned in Task 7.
3. **Fits whose probability index differs from the panel's** — MS-AR(1) loses the first month; threshold labels start after their warm-up window. Panel and probabilities are aligned by date, never by position. Pinned in Task 3.
4. **An infeasible horizon allocation at a backtest decision.** It falls back to static, then equal-weight, and the fallback is recorded in the weights table. Pinned in Task 6.
5. **Backtest write-up drifting from the results** — a sentence or verdict that contradicts the tables. Every number is rendered from `BacktestResults`; tests check the numbers and each significance verdict. Pinned in Task 7.
6. **Forecast horizons that run past the data end, and too few forecast pairs for a Diebold-Mariano test.** Such targets are omitted rather than given NaN actuals, and the DM statistic is NaN instead of a crash. Pinned in Tasks 4 and 5.

---

## File Map

```
src/inflation_regime/
  config.py                  # + ForecastConfig, BacktestConfig, RobustnessConfig (modify)
  regimes/markov.py          # + AR order support, RegimeFit.transition_dirichlet (modify)
  regimes/thresholds.py      # + threshold_fit (modify)
  simulate/regime_paths.py   # + Dirichlet dispatch in draw_transition_matrices (modify)
  stress.py                  # refactor: point_weights, ModelHorizon, analyze_regime_model (modify)
  forecast/__init__.py
  forecast/evaluation.py     # mixture densities, RMSE/MAE, Newey-West, Diebold-Mariano, PIT
  forecast/walkforward.py    # ARIMA + MS walk-forward forecasts, evaluation tables, outputs
  backtest.py                # walk-forward allocation backtest + Sharpe-difference test
  backtest_report.py         # renders docs/BACKTEST.md from backtest results
  robustness.py              # regime-definition grid + simulation-setting sensitivities
  cli.py                     # + forecast, backtest, robustness (modify)
configs/base.yaml            # + forecast, backtest, robustness blocks (modify)
tests/
  test_config.py, test_markov.py, test_thresholds.py, test_regime_paths.py, test_stress.py (modify)
  test_evaluation.py, test_walkforward.py, test_backtest.py, test_backtest_report.py,
  test_robustness.py (create)
docs/BACKTEST.md             # generated backtest write-up (committed)
```

---

### Task 1: Branch and configuration

**Files:**
- Modify: `src/inflation_regime/config.py`, `configs/base.yaml`, `tests/test_config.py`

**Interfaces:**
- Consumes: `_Strict`, `Month`, `RegimeModelName`, `Config` (config.py).
- Produces:
  - `ForecastConfig(first_origin: Month = "1990-01", horizons: tuple[int, ...] = (1, 12, 60), refit_every_months: int = 12 [>=1], max_arma_order: int = 3 [>=0], n_starts: int = 5 [>=1], pit_bins: int = 10 [>=2])`. Horizons must be positive.
  - `BacktestConfig(first_decision: Month = "1990-01", hold_months: int = 12 [>=1], n_starts: int = 5 [>=1], regime_models: tuple[RegimeModelName, ...] = ("full", "mean_only"), horizon_months: int = 60 [>=1], n_bootstrap: int = 2000 [>=100], block_length: float = 6.0 [>=1], attribution_threshold: float = 4.0, episodes: tuple[tuple[Month, Month], ...] = (("2021-01", "2023-12"),))`. The last two only label realized months for the performance breakdown (ex post); they never influence decisions.
  - `RobustnessConfig(n_paths: int = 2000 [>=100], n_resamples: int = 200 [>=10], absolute_thresholds: tuple[float, ...] = (3.0, 3.5, 4.0, 4.5, 5.0), relative_windows_years: tuple[int, ...] = (5, 10, 20), relative_margins: tuple[float, ...] = (0.0, 0.5, 1.0), block_lengths: tuple[float, ...] = (3.0, 12.0), transition_prior: float = 1.0 [>0], episodes: tuple[tuple[Month, Month], ...] = (("1973-01", "1982-12"), ("2021-01", "2023-12")))`.
  - `Config.forecast`, `Config.backtest`, `Config.robustness`, each with defaults.

- [ ] **Step 1: Create the branch**

```bash
git checkout feat/plan2-simulation && git checkout -b feat/plan3-analytics
```

(If this plan file was committed on `feat/plan3-analytics` already, just confirm `git branch --show-current` prints `feat/plan3-analytics`.)

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_config.py`:
```python
def test_analysis_defaults() -> None:
    cfg = load_config(BASE)
    assert cfg.forecast.horizons == (1, 12, 60)
    assert cfg.forecast.first_origin == "1990-01"
    assert cfg.backtest.hold_months == 12
    assert cfg.backtest.regime_models == ("full", "mean_only")
    assert cfg.backtest.episodes == (("2021-01", "2023-12"),)
    assert cfg.robustness.relative_windows_years == (5, 10, 20)
    assert cfg.robustness.episodes[0] == ("1973-01", "1982-12")


def test_forecast_horizons_must_be_positive() -> None:
    raw = _base_dict()
    raw["forecast"] = {"horizons": [0, 12]}
    with pytest.raises(ValidationError, match="horizons"):
        Config.model_validate(raw)
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_config.py -q`
Expected: FAIL (`AttributeError: 'Config' object has no attribute 'forecast'`).

- [ ] **Step 4: Implement**

In `src/inflation_regime/config.py`, add before `class Config`:
```python
class ForecastConfig(_Strict):
    first_origin: Month = "1990-01"
    horizons: tuple[int, ...] = (1, 12, 60)
    refit_every_months: int = Field(default=12, ge=1)
    max_arma_order: int = Field(default=3, ge=0)
    n_starts: int = Field(default=5, ge=1)
    pit_bins: int = Field(default=10, ge=2)

    @model_validator(mode="after")
    def _positive_horizons(self) -> "ForecastConfig":
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("horizons must be positive month counts")
        return self


class BacktestConfig(_Strict):
    first_decision: Month = "1990-01"
    hold_months: int = Field(default=12, ge=1)
    n_starts: int = Field(default=5, ge=1)
    regime_models: tuple[RegimeModelName, ...] = ("full", "mean_only")
    horizon_months: int = Field(default=60, ge=1)
    n_bootstrap: int = Field(default=2000, ge=100)
    block_length: float = Field(default=6.0, ge=1.0)
    attribution_threshold: float = 4.0
    episodes: tuple[tuple[Month, Month], ...] = (("2021-01", "2023-12"),)


class RobustnessConfig(_Strict):
    n_paths: int = Field(default=2000, ge=100)
    n_resamples: int = Field(default=200, ge=10)
    absolute_thresholds: tuple[float, ...] = (3.0, 3.5, 4.0, 4.5, 5.0)
    relative_windows_years: tuple[int, ...] = (5, 10, 20)
    relative_margins: tuple[float, ...] = (0.0, 0.5, 1.0)
    block_lengths: tuple[float, ...] = (3.0, 12.0)
    transition_prior: float = Field(default=1.0, gt=0.0)
    episodes: tuple[tuple[Month, Month], ...] = (("1973-01", "1982-12"), ("2021-01", "2023-12"))
```
and add to `Config`:
```python
    forecast: ForecastConfig = ForecastConfig()
    backtest: BacktestConfig = BacktestConfig()
    robustness: RobustnessConfig = RobustnessConfig()
```

Append to `configs/base.yaml`:
```yaml
forecast:
  first_origin: "1990-01"
  horizons: [1, 12, 60]
  refit_every_months: 12
  max_arma_order: 3
  n_starts: 5
  pit_bins: 10
backtest:
  first_decision: "1990-01"
  hold_months: 12
  n_starts: 5
  regime_models: [full, mean_only]
  horizon_months: 60
  n_bootstrap: 2000
  block_length: 6.0
  attribution_threshold: 4.0
  episodes: [["2021-01", "2023-12"]]
robustness:
  n_paths: 2000
  n_resamples: 200
  absolute_thresholds: [3.0, 3.5, 4.0, 4.5, 5.0]
  relative_windows_years: [5, 10, 20]
  relative_margins: [0.0, 0.5, 1.0]
  block_lengths: [3.0, 12.0]
  transition_prior: 1.0
  episodes: [["1973-01", "1982-12"], ["2021-01", "2023-12"]]
```

- [ ] **Step 5: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/config.py configs/base.yaml tests/test_config.py
git commit -m "feat: add forecast, backtest, and robustness configuration" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Expected: all passed; checks clean.

---

### Task 2: AR(1) Markov switching, threshold fits, Dirichlet transition draws

**Files:**
- Modify: `src/inflation_regime/regimes/markov.py`, `src/inflation_regime/regimes/thresholds.py`, `src/inflation_regime/simulate/regime_paths.py`, `tests/test_markov.py`, `tests/test_thresholds.py`, `tests/test_regime_paths.py`

**Interfaces:**
- Consumes: Plan 1 `fit_markov_switching`, `RegimeFit`, `REGIME_LABELS`, `labels_to_probabilities`, `count_transition_matrix`; Plan 2 `draw_transition_matrices`.
- Produces:
  - `RegimeFit.transition_dirichlet: np.ndarray | None = None` — the `(k, k)` Dirichlet concentration (transition counts + prior) for threshold fits; `None` for MS fits. It is a new last field with a default.
  - `fit_markov_switching(..., order: int = 0)`. With `order >= 1` it uses `MarkovAutoregression(y, k_regimes, order=order, trend="c", switching_ar=False, switching_trend=switching_mean, switching_variance=switching_variance)`. Probabilities then start at `y.index[order]`. AR coefficients are named `ar.L1..` in `raw_params`.
  - `threshold_fit(labels: pd.Series, inflation_pct: pd.Series, k: int = 2, prior: float = 1.0) -> RegimeFit`:
    - `smoothed` and `filtered` are both the one-hot labels.
    - `transition` comes from `count_transition_matrix(labels, k, prior)`.
    - `means`/`variances` are the per-regime inflation moments.
    - `llf`/`aic`/`bic` are NaN; `raw_params`/`raw_cov` are empty; `state_order` is the identity.
    - `transition_dirichlet = counts + prior`.
    - Raises `ValueError` naming the regime when a regime has no months.
  - `draw_transition_matrices(fit, n_draws, rng)`: when `fit.transition_dirichlet is not None`, each row is drawn from `Dirichlet(alpha_row)`; otherwise it keeps the existing asymptotic-normal path.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_markov.py`:
```python
def _ar_regime_series(n: int, seed: int, phi: float = 0.5) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(TRUE_P, n, rng)
    y = np.empty(n)
    deviation = 0.0
    for t in range(n):
        deviation = phi * deviation + TRUE_SDS[s[t]] * rng.standard_normal()
        y[t] = TRUE_MEANS[s[t]] + deviation
    return pd.Series(y, index=pd.date_range("1900-01-31", periods=n, freq="ME"))


def test_ar1_variant_recovers_persistence() -> None:
    y = _ar_regime_series(3000, seed=4)
    fit = fit_markov_switching(y, n_starts=3, seed=0, order=1)
    se = float(np.sqrt(fit.raw_cov.loc["ar.L1", "ar.L1"]))
    assert abs(float(fit.raw_params["ar.L1"]) - 0.5) < 4 * se
    assert fit.smoothed.index[0] == y.index[1]  # one month lost to the lag
    assert fit.means[0] < fit.means[1]
    assert fit.transition_dirichlet is None
```

Append to `tests/test_thresholds.py`:
```python
def test_threshold_fit() -> None:
    labels = pd.Series([0, 0, 1, 1, 1, 0], index=_idx(6))
    inflation = pd.Series([2.0, 3.0, 7.0, 8.0, 9.0, 2.5], index=_idx(6))
    fit = threshold_fit(labels, inflation, prior=1.0)
    assert fit.labels == ("low", "elevated")
    np.testing.assert_allclose(fit.transition, [[0.5, 0.5], [2 / 5, 3 / 5]])
    np.testing.assert_allclose(fit.transition_dirichlet, [[2.0, 2.0], [2.0, 3.0]])
    np.testing.assert_allclose(fit.means, [2.5, 8.0])
    pd.testing.assert_frame_equal(fit.smoothed, fit.filtered)
    np.testing.assert_allclose(fit.current_probabilities(), [1.0, 0.0])
    assert np.isnan(fit.bic)


def test_threshold_fit_requires_every_regime() -> None:
    labels = pd.Series([0, 0, 0], index=_idx(3))
    with pytest.raises(ValueError, match="elevated"):
        threshold_fit(labels, pd.Series([1.0, 2.0, 3.0], index=_idx(3)))
```
and add `threshold_fit` to that file's import list from `inflation_regime.regimes.thresholds`.

Append to `tests/test_regime_paths.py`:
```python
def test_dirichlet_draws_for_threshold_fits() -> None:
    from inflation_regime.regimes.thresholds import threshold_fit

    labels = pd.Series([0] * 40 + [1] * 20 + [0] * 40, index=pd.RangeIndex(100))
    fit = threshold_fit(labels, pd.Series(np.where(labels == 1, 8.0, 2.0)), prior=1.0)
    draws = draw_transition_matrices(fit, 20_000, make_rng(8))
    alpha = fit.transition_dirichlet
    assert alpha is not None
    np.testing.assert_allclose(draws.sum(axis=2), 1.0)
    np.testing.assert_allclose(draws.mean(axis=0), alpha / alpha.sum(axis=1, keepdims=True), atol=0.01)
    assert np.all(draws > 0)  # Dirichlet draws never produce absorbing states
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_markov.py tests/test_thresholds.py tests/test_regime_paths.py -q`
Expected: FAIL — `TypeError: ... unexpected keyword argument 'order'`, `ImportError: cannot import name 'threshold_fit'`.

- [ ] **Step 3: Implement**

In `src/inflation_regime/regimes/markov.py`:
- Add the import `from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression`.
- Add a last field to `RegimeFit`:
```python
    transition_dirichlet: np.ndarray | None = None
```
- In `_random_start`, add a branch before the final `else`:
```python
        elif name.startswith("ar.L"):
            values[name] = rng.uniform(0.0, 0.6)
```
- Change the `fit_markov_switching` signature and model construction:
```python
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
```
Keep the rest of the function body unchanged.

In `src/inflation_regime/regimes/thresholds.py` (add the import `from inflation_regime.regimes.markov import REGIME_LABELS, RegimeFit`, replacing the existing `REGIME_LABELS` import), append:
```python
def threshold_fit(
    labels: pd.Series, inflation_pct: pd.Series, k: int = 2, prior: float = 1.0
) -> RegimeFit:
    """A RegimeFit from hard threshold labels, so threshold definitions reuse the MS pipeline."""
    states = labels.to_numpy(dtype=int)
    names = REGIME_LABELS[k]
    y = inflation_pct.reindex(labels.index).to_numpy(dtype=float)
    for r in range(k):
        if not np.any(states == r):
            raise ValueError(f"regime '{names[r]}' has no months under this definition")
    counts = np.zeros((k, k))
    np.add.at(counts, (states[:-1], states[1:]), 1.0)
    probs = labels_to_probabilities(labels, k)
    return RegimeFit(
        labels=names,
        smoothed=probs,
        filtered=probs.copy(),
        transition=count_transition_matrix(labels, k, prior=prior),
        means=np.array([y[states == r].mean() for r in range(k)]),
        variances=np.array([y[states == r].var() for r in range(k)]),
        llf=float("nan"),
        aic=float("nan"),
        bic=float("nan"),
        raw_params=pd.Series(dtype=float),
        raw_cov=pd.DataFrame(dtype=float),
        state_order=tuple(range(k)),
        transition_dirichlet=counts + prior,
    )
```

In `src/inflation_regime/simulate/regime_paths.py`, at the top of `draw_transition_matrices`, insert:
```python
    if fit.transition_dirichlet is not None:
        alpha = fit.transition_dirichlet
        return np.stack([rng.dirichlet(row, size=n_draws) for row in alpha], axis=1)
```
and update its docstring to: `"""Transition-matrix draws: Dirichlet for threshold fits, asymptotic normal for MS fits."""`.

- [ ] **Step 4: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/regimes src/inflation_regime/simulate/regime_paths.py tests/test_markov.py tests/test_thresholds.py tests/test_regime_paths.py
git commit -m "feat: add AR(1) MS variant, threshold fits, and Dirichlet transition draws" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Expected: all passed. If `test_ar1_variant_recovers_persistence` fails, print `fit.raw_params` and confirm `MarkovAutoregression`'s mean parameterization (`const[i]` is the regime mean) before changing anything.

---

### Task 3: Refactor the horizon analysis into a per-model entry point

**Files:**
- Modify: `src/inflation_regime/stress.py`, `tests/test_stress.py`

**Interfaces:**
- Consumes: everything `stress.py` already uses; `SimulationConfig` (config); Task 2 fits.
- Produces (`inflation_regime.stress`):
  - `benchmark_portfolios(assets: Sequence[str]) -> dict[str, dict[str, float]]` — `60_40` when both `equity` and `bond` are present, plus `equal_weight` over `assets`. `BENCHMARKS = benchmark_portfolios(RISKY_ASSETS)` is unchanged.
  - `point_weights(panel: pd.DataFrame, probs: pd.DataFrame, start_probs: np.ndarray, transition: np.ndarray, horizon: int, assets: Sequence[str]) -> dict[str, np.ndarray]` — keys are `(*probs.columns, "static", "horizon")`; NaN arrays mark infeasible questions. Replaces `_point_weights`.
  - `@dataclass(frozen=True) ModelHorizon(model: str, point_allocations, resampled_summary, regime_difference, stress_metrics, fan_charts, uncertainty: pd.DataFrame, df: float, diagnostics: dict[str, int])`. The frames have the same layout as the corresponding `HorizonResults` frames, already prefixed with the `model` level.
  - `analyze_regime_model(panel: pd.DataFrame, fit: RegimeFit, model: str, sim: SimulationConfig, seed: int, key: int, assets: Sequence[str] = RISKY_ASSETS) -> ModelHorizon`. It first aligns `panel` and `fit.smoothed` on their common dates and uses only those.
  - `run_horizon_analysis(core, cfg)` keeps its signature and output. It is now a loop over `analyze_regime_model` with `key = list(VARIANT_SPECS).index(model)`, so its random streams are unchanged.

- [ ] **Step 1: Write the failing tests**

In `tests/test_stress.py`, change the monkeypatch target in `test_infeasible_point_portfolios_are_excluded_and_run_completes` from `_point_weights` to `point_weights`:
```python
    original = stress_module.point_weights
    ...
    monkeypatch.setattr(stress_module, "point_weights", without_feasible_optima)
```

Append:
```python
TINY = {**SMALL, "n_paths": 100, "n_resamples": 10, "horizon_months": 12}


def _sim(tmp: Path) -> tuple["Config", "CoreResults"]:
    cfg = make_config(tmp / "raw", tmp / "out", simulation=TINY)
    return cfg, run_core(make_synthetic_panel(480, seed=7), cfg)


def test_ar1_fit_with_shorter_probability_index(tmp_path: Path) -> None:
    from inflation_regime.regimes.markov import annualized_inflation_pct, fit_markov_switching
    from inflation_regime.stress import analyze_regime_model

    cfg, core = _sim(tmp_path)
    fit = fit_markov_switching(
        annualized_inflation_pct(core.panel["inflation"]), n_starts=2, seed=7, order=1
    )
    assert len(fit.smoothed) == len(core.panel) - 1
    out = analyze_regime_model(core.panel, fit, "ms_full_ar1", cfg.simulation, cfg.seed, 50)
    assert out.df > 2
    assert ("ms_full_ar1", "horizon") in out.point_allocations.index


def test_asset_subset_without_commodities(tmp_path: Path) -> None:
    from inflation_regime.stress import analyze_regime_model, benchmark_portfolios

    cfg, core = _sim(tmp_path)
    assets = ("equity", "bond", "gold")
    out = analyze_regime_model(
        core.panel, core.variant_fits["full"], "full", cfg.simulation, cfg.seed, 0, assets
    )
    assert list(out.point_allocations.columns) == [*assets, "status"]
    assert set(out.regime_difference.index.get_level_values("asset")) == set(assets)
    assert benchmark_portfolios(assets)["equal_weight"] == {a: 1 / 3 for a in assets}


def test_threshold_fit_runs_through_analysis(tmp_path: Path) -> None:
    from inflation_regime.regimes.thresholds import threshold_fit
    from inflation_regime.stress import analyze_regime_model

    cfg, core = _sim(tmp_path)
    inflation = 1200 * core.panel["inflation"]
    labels = (inflation > 5.0).astype(int)
    fit = threshold_fit(labels, inflation)
    out = analyze_regime_model(core.panel, fit, "absolute_5pct", cfg.simulation, cfg.seed, 60)
    assert out.diagnostics["n_used"] > 0
    assert ("absolute_5pct", "bootstrap", "replay_1970s", "60_40") in out.stress_metrics.index


def test_run_horizon_analysis_unchanged_by_refactor(results: HorizonResults) -> None:
    # Structure check on the module fixture; values are pinned by test_reproducible.
    assert list(results.point_allocations.loc["full"].index) == ["low", "elevated", "static", "horizon"]
```
and add `from inflation_regime.config import Config` and `from inflation_regime.pipeline import CoreResults` to the test imports (type hints only).

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_stress.py -q`
Expected: FAIL — `AttributeError: module 'inflation_regime.stress' has no attribute 'point_weights'`, `ImportError: cannot import name 'analyze_regime_model'`.

- [ ] **Step 3: Implement — replace the body of `stress.py` below the imports**

Keep the existing imports. Add `from collections.abc import Sequence` and `from inflation_regime.config import Config, SimulationConfig`. Then replace everything from `BENCHMARKS` through `run_horizon_analysis` with:

```python
def benchmark_portfolios(assets: Sequence[str]) -> dict[str, dict[str, float]]:
    portfolios: dict[str, dict[str, float]] = {}
    if "equity" in assets and "bond" in assets:
        portfolios["60_40"] = {"equity": 0.6, "bond": 0.4}
    portfolios["equal_weight"] = {a: 1.0 / len(assets) for a in assets}
    return portfolios


BENCHMARKS = benchmark_portfolios(RISKY_ASSETS)
ENGINES = ("parametric", "bootstrap")
SCENARIOS = ("model", "all_low", "all_elevated", "switch")
REPLAY = "replay_1970s"
# Portfolio whose 5-year outcome spread is compared with and without parameter uncertainty:
# the first feasible of these (benchmarks are always feasible).
UNCERTAINTY_FOCUS = ("horizon", "static", "equal_weight")
_POOL, _TRANSITIONS, _ASSIGN, _PATHS, _ENGINE, _SHOCKS_ONLY = range(6)

Row = dict[str, float | str]


@dataclass(frozen=True)
class HorizonResults:
    point_allocations: pd.DataFrame
    resampled_summary: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty: pd.DataFrame
    degrees_of_freedom: pd.DataFrame
    diagnostics: pd.DataFrame


@dataclass(frozen=True)
class ModelHorizon:
    model: str
    point_allocations: pd.DataFrame
    resampled_summary: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty: pd.DataFrame
    df: float
    diagnostics: dict[str, int]


def point_weights(
    panel: pd.DataFrame,
    probs: pd.DataFrame,
    start_probs: np.ndarray,
    transition: np.ndarray,
    horizon: int,
    assets: Sequence[str],
) -> dict[str, np.ndarray]:
    moments = regime_moments(panel, probs)
    labels = [str(c) for c in probs.columns]
    simple = [
        simple_excess_moments(*moments.for_regime(label), moments.columns, assets)
        for label in labels
    ]
    weights = {label: weights_or_nan(*simple[i]) for i, label in enumerate(labels)}
    static = unconditional_moments(panel)
    weights["static"] = weights_or_nan(
        *simple_excess_moments(*static.for_regime("all"), static.columns, assets)
    )
    mu, cov = mixture_moments(
        start_probs,
        transition,
        np.array([s[0] for s in simple]),
        np.array([s[1] for s in simple]),
        horizon,
    )
    weights["horizon"] = weights_or_nan(mu, cov)
    return weights


def _frame(rows: dict[Any, Any], names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=names)
    return frame


def _allocation_rows(
    model: str, weights: dict[str, np.ndarray], assets: Sequence[str]
) -> dict[tuple[str, str], Row]:
    rows: dict[tuple[str, str], Row] = {}
    for question, w in weights.items():
        status = INFEASIBLE_STATUS if np.isnan(w).any() else "optimal"
        rows[(model, question)] = {**dict(zip(assets, w.tolist(), strict=True)), "status": status}
    return rows


def _portfolios(
    weights: dict[str, np.ndarray], assets: Sequence[str]
) -> dict[str, dict[str, float]]:
    feasible = {
        name: dict(zip(assets, w.tolist(), strict=True))
        for name, w in weights.items()
        if not np.isnan(w).any()
    }
    return {**feasible, **benchmark_portfolios(assets)}


def _real_wealth(
    sims: np.ndarray, columns: list[str], weights: dict[str, float], rebalance: str
) -> np.ndarray:
    nominal = wealth(portfolio_returns(sims, columns, weights, rebalance))
    return deflate(nominal, sims[..., columns.index("inflation")])


def _quantile_row(portfolio: str, terminal: np.ndarray) -> Row:
    p05, p50, p95 = np.quantile(terminal, [0.05, 0.5, 0.95])
    return {
        "portfolio": portfolio,
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
        "interval_width": float(p95 - p05),
    }


def analyze_regime_model(
    panel: pd.DataFrame,
    fit: RegimeFit,
    model: str,
    sim: SimulationConfig,
    seed: int,
    key: int,
    assets: Sequence[str] = RISKY_ASSETS,
) -> ModelHorizon:
    """Point, resampled, and simulated 5-year analysis for one regime model."""
    common = panel.index.intersection(fit.smoothed.index)
    panel = panel.loc[common]
    probs = fit.smoothed.loc[common]
    columns = [str(c) for c in panel.columns]
    history = panel.to_numpy(dtype=float)
    horizon, n_paths = sim.horizon_months, sim.n_paths
    k = len(fit.labels)
    start = fit.current_probabilities()

    point = point_weights(panel, probs, start, fit.transition, horizon, assets)
    allocation_rows = _allocation_rows(model, point, assets)

    pool = bootstrap_moment_pool(
        panel, probs.assign(all=1.0), sim.n_resamples, sim.block_length, make_rng(seed, key, _POOL)
    )
    m = pool.log_mean.shape[0]
    diagnostics = {"n_resamples": sim.n_resamples, "n_used": m, "n_failed": pool.n_failed}
    if sim.parameter_uncertainty:
        transitions = draw_transition_matrices(fit, m, make_rng(seed, key, _TRANSITIONS))
    else:
        transitions = np.broadcast_to(fit.transition, (m, k, k)).copy()
    resampled = resampled_allocations(pool, fit.labels, start, transitions, horizon, assets)
    diff = regime_difference(resampled, high=fit.labels[-1], low=fit.labels[0])

    moments = regime_moments(panel, probs)
    df = fit_pooled_df(history, probs.to_numpy(dtype=float), moments.log_mean, moments.log_cov)

    assign = make_rng(seed, key, _ASSIGN)
    pool_index: np.ndarray | None
    if sim.parameter_uncertainty:
        sim_mean, sim_cov = pool.log_mean[:, :k], pool.log_cov[:, :k]
        pool_index = assign.integers(m, size=n_paths)
        path_transitions = transitions[assign.integers(m, size=n_paths)]
    else:
        sim_mean, sim_cov = moments.log_mean[None], moments.log_cov[None]
        pool_index, path_transitions = None, fit.transition
    scenarios = {
        "model": simulate_regime_paths(
            start, path_transitions, n_paths, horizon, make_rng(seed, key, _PATHS)
        ),
        "all_low": constant_regime_paths(n_paths, horizon, 0),
        "all_elevated": constant_regime_paths(n_paths, horizon, k - 1),
        "switch": switch_regime_paths(n_paths, horizon, 0, k - 1, sim.switch_month),
    }
    labels = hard_labels(probs)
    portfolios = _portfolios(point, assets)
    metric_rows: dict[tuple[str, str, str, str], dict[str, float]] = {}
    fans: list[pd.DataFrame] = []
    model_parametric = np.empty(0)
    for si, (scenario, paths) in enumerate(scenarios.items()):
        for ei, engine in enumerate(ENGINES):
            rng = make_rng(seed, key, _ENGINE, si, ei)
            if engine == "parametric":
                sims = simulate_student_t(paths, sim_mean, sim_cov, df, rng, pool_index)
            else:
                sims = simulate_regime_bootstrap(history, labels, paths, sim.block_length, rng)
            if scenario == "model" and engine == "parametric":
                model_parametric = sims
            for name, weights in portfolios.items():
                metric_rows[(model, engine, scenario, name)] = risk_metrics(
                    sims, columns, weights, sim.rebalance
                )
                if scenario == "model":
                    chart = fan_chart(_real_wealth(sims, columns, weights, sim.rebalance))
                    chart.index = pd.MultiIndex.from_product(
                        [[model], [engine], [name], chart.index],
                        names=["model", "engine", "portfolio", "month"],
                    )
                    fans.append(chart)
    replay = simulate_regime_bootstrap(
        history,
        window_labels(pd.DatetimeIndex(panel.index), sim.replay_start, sim.replay_end),
        constant_regime_paths(n_paths, horizon, 0),
        sim.block_length,
        make_rng(seed, key, _ENGINE, len(SCENARIOS), 1),
    )
    for name, weights in portfolios.items():
        metric_rows[(model, "bootstrap", REPLAY, name)] = risk_metrics(
            replay, columns, weights, sim.rebalance
        )

    uncertainty_rows: dict[tuple[str, str], Row] = {}
    focus = next(name for name in UNCERTAINTY_FOCUS if name in portfolios)
    if sim.parameter_uncertainty:
        # The main model/parametric run already carries parameter uncertainty.
        uncertainty_rows[(model, "with_parameter_uncertainty")] = _quantile_row(
            focus, _real_wealth(model_parametric, columns, portfolios[focus], sim.rebalance)[:, -1]
        )
    shock_rng = make_rng(seed, key, _SHOCKS_ONLY)
    point_paths = simulate_regime_paths(start, fit.transition, n_paths, horizon, shock_rng)
    shocks_only = simulate_student_t(
        point_paths, moments.log_mean[None], moments.log_cov[None], df, shock_rng
    )
    uncertainty_rows[(model, "shocks_only")] = _quantile_row(
        focus, _real_wealth(shocks_only, columns, portfolios[focus], sim.rebalance)[:, -1]
    )

    stress_metrics = _frame(metric_rows, ["model", "engine", "scenario", "portfolio"])
    return ModelHorizon(
        model=model,
        point_allocations=_frame(allocation_rows, ["model", "question"])[[*assets, "status"]],
        resampled_summary=pd.concat({model: resampled.summary()}, names=["model"]),
        regime_difference=pd.concat({model: diff}, names=["model", "asset"]),
        stress_metrics=stress_metrics[list(RISK_METRICS)],
        fan_charts=pd.concat(fans),
        uncertainty=_frame(uncertainty_rows, ["model", "setting"]),
        df=df,
        diagnostics=diagnostics,
    )


def run_horizon_analysis(core: CoreResults, cfg: Config) -> HorizonResults:
    parts = [
        analyze_regime_model(
            core.panel,
            core.variant_fits[model],
            model,
            cfg.simulation,
            cfg.seed,
            list(VARIANT_SPECS).index(model),
        )
        for model in cfg.simulation.regime_models
    ]
    return HorizonResults(
        point_allocations=pd.concat([p.point_allocations for p in parts]),
        resampled_summary=pd.concat([p.resampled_summary for p in parts]),
        regime_difference=pd.concat([p.regime_difference for p in parts]),
        stress_metrics=pd.concat([p.stress_metrics for p in parts]),
        fan_charts=pd.concat([p.fan_charts for p in parts]),
        uncertainty=pd.concat([p.uncertainty for p in parts]),
        degrees_of_freedom=pd.DataFrame({"df": {p.model: p.df for p in parts}}).rename_axis(
            "model"
        ),
        diagnostics=pd.DataFrame.from_dict(
            {p.model: p.diagnostics for p in parts}, orient="index"
        ).rename_axis("model"),
    )
```
Also add `from typing import Any`. Remove the now-unused `from inflation_regime.config import Config` duplicate if it appears twice. Keep `_label_proxy` and `write_horizon_outputs` unchanged.

- [ ] **Step 4: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_stress.py -q 2>&1 | tail -2`
Expected: all passed. `test_reproducible` passing confirms the RNG streams survived the refactor.

- [ ] **Step 5: Confirm real-data output is unchanged, then commit**

Run: `uv run inflation-regime simulate > /tmp/after.txt && head -12 /tmp/after.txt`
Expected: the point-allocation table matches Plan 2's committed findings (full horizon 0.377/0.359/0.197/0.067). The refactor must not move numbers.
```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
git add src/inflation_regime/stress.py tests/test_stress.py
git commit -m "refactor: per-model horizon analysis with date alignment and asset subsets" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Predictive densities and forecast-accuracy statistics

**Files:**
- Create: `src/inflation_regime/forecast/__init__.py`, `src/inflation_regime/forecast/evaluation.py`, `tests/test_evaluation.py`

**Interfaces:**
- Produces (`inflation_regime.forecast.evaluation`):
  - `mixture_logpdf(y: np.ndarray (n,), weights, means, sds: np.ndarray (n, c)) -> np.ndarray (n,)` (zero-weight components are ignored)
  - `mixture_cdf(y, weights, means, sds) -> np.ndarray (n,)`
  - `rmse(errors) -> float`, `mae(errors) -> float`
  - `newey_west_variance(x: np.ndarray, lag: int) -> float` — Bartlett-weighted long-run variance (population autocovariances)
  - `diebold_mariano(errors_a, errors_b, horizon: int) -> tuple[float, float]` — squared-error loss, Newey-West lag `horizon−1`, Harvey–Leybourne–Newbold small-sample correction, Student-t(n−1) two-sided p-value. **A positive statistic means model b is more accurate.** Returns `(nan, nan)` when `n <= 2·horizon`.
  - `pit_uniformity(pit: np.ndarray, bins: int) -> tuple[np.ndarray, float]` — histogram counts on [0,1] and the chi-square uniformity p-value (optimistic for overlapping multi-step forecasts; the report says so).

- [ ] **Step 1: Write the failing tests**

`tests/test_evaluation.py`:
```python
import numpy as np
import pytest
from scipy import stats

from inflation_regime.forecast.evaluation import (
    diebold_mariano,
    mae,
    mixture_cdf,
    mixture_logpdf,
    newey_west_variance,
    pit_uniformity,
    rmse,
)
from inflation_regime.rng import make_rng


def test_single_component_mixture_is_normal() -> None:
    y = np.array([-1.0, 0.5, 2.0])
    ones = np.ones((3, 1))
    np.testing.assert_allclose(
        mixture_logpdf(y, ones, ones * 0.5, ones * 2.0), stats.norm.logpdf(y, 0.5, 2.0)
    )
    np.testing.assert_allclose(
        mixture_cdf(y, ones, ones * 0.5, ones * 2.0), stats.norm.cdf(y, 0.5, 2.0)
    )


def test_two_component_mixture_and_zero_weight() -> None:
    y = np.array([0.3])
    w, mu, sd = np.array([[0.25, 0.75]]), np.array([[0.0, 1.0]]), np.array([[1.0, 0.5]])
    expected = 0.25 * stats.norm.pdf(0.3, 0, 1) + 0.75 * stats.norm.pdf(0.3, 1, 0.5)
    assert mixture_logpdf(y, w, mu, sd)[0] == pytest.approx(np.log(expected))
    w0 = np.array([[1.0, 0.0]])
    assert mixture_logpdf(y, w0, mu, sd)[0] == pytest.approx(stats.norm.logpdf(0.3, 0, 1))


def test_rmse_mae() -> None:
    e = np.array([3.0, -4.0])
    assert rmse(e) == pytest.approx(np.sqrt(12.5))
    assert mae(e) == pytest.approx(3.5)


def test_newey_west_lag_zero_is_variance() -> None:
    x = make_rng(1).normal(size=500)
    assert newey_west_variance(x, 0) == pytest.approx(x.var())


def test_newey_west_grows_with_positive_autocorrelation() -> None:
    rng = make_rng(2)
    e = rng.normal(size=5000)
    x = e[1:] + 0.8 * e[:-1]  # MA(1): long-run variance (1.8^2) > variance (1.64)
    assert newey_west_variance(x, 1) > newey_west_variance(x, 0) * 1.3


def test_diebold_mariano_identical_errors() -> None:
    e = make_rng(3).normal(size=200)
    stat, p = diebold_mariano(e, e, 1)
    assert stat == 0.0 and p == 1.0


def test_diebold_mariano_detects_better_model_with_sign_convention() -> None:
    e = make_rng(4).normal(size=400)
    stat, p = diebold_mariano(e, 0.5 * e, 1)  # model b has half the errors
    assert stat > 0 and p < 0.001
    stat_rev, _ = diebold_mariano(0.5 * e, e, 1)
    assert stat_rev == pytest.approx(-stat)


def test_diebold_mariano_too_few_pairs() -> None:
    stat, p = diebold_mariano(np.ones(10), np.zeros(10), 12)
    assert np.isnan(stat) and np.isnan(p)


def test_pit_uniformity() -> None:
    y = make_rng(5).normal(size=2000)
    good = stats.norm.cdf(y)
    bad = stats.norm.cdf(y, scale=0.5)  # predictive too narrow -> U-shaped PIT
    counts, p_good = pit_uniformity(good, 10)
    assert counts.sum() == 2000 and len(counts) == 10
    assert p_good > 0.01
    assert pit_uniformity(bad, 10)[1] < 1e-6
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_evaluation.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.forecast`).

- [ ] **Step 3: Implement**

`src/inflation_regime/forecast/__init__.py`:
```python
"""Inflation forecasting: walk-forward ARIMA vs Markov-switching comparison."""
```

`src/inflation_regime/forecast/evaluation.py`:
```python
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


def newey_west_variance(x: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run variance of a series (population autocovariances)."""
    centered = np.asarray(x, dtype=float) - np.mean(x)
    n = len(centered)
    total = float(centered @ centered) / n
    for j in range(1, lag + 1):
        gamma = float(centered[j:] @ centered[:-j]) / n
        total += 2.0 * (1.0 - j / (lag + 1)) * gamma
    return total


def diebold_mariano(
    errors_a: np.ndarray, errors_b: np.ndarray, horizon: int
) -> tuple[float, float]:
    """DM test of equal squared-error accuracy; positive statistic => model b is better."""
    d = np.square(errors_a) - np.square(errors_b)
    n = len(d)
    if n <= 2 * horizon:
        return float("nan"), float("nan")
    mean_d = float(d.mean())
    variance = newey_west_variance(d, horizon - 1)
    if variance <= 0.0:
        return (0.0, 1.0) if mean_d == 0.0 else (float(np.sign(mean_d) * np.inf), 0.0)
    stat = mean_d / np.sqrt(variance / n)
    stat *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    p_value = 2.0 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p_value)


def pit_uniformity(pit: np.ndarray, bins: int) -> tuple[np.ndarray, float]:
    counts, _ = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    return counts, float(stats.chisquare(counts).pvalue)
```

- [ ] **Step 4: Run tests, lint, type-check, commit**

```bash
set -o pipefail; uv run pytest tests/test_evaluation.py -q 2>&1 | tail -1
uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/forecast tests/test_evaluation.py
git commit -m "feat: add predictive densities and forecast-accuracy statistics" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Expected: all passed.

---

### Task 5: Walk-forward forecasts and the `forecast` command

**Files:**
- Create: `src/inflation_regime/forecast/walkforward.py`, `tests/test_walkforward.py`
- Modify: `src/inflation_regime/cli.py`, `README.md`

**Interfaces:**
- Consumes:
  - Task 4 functions.
  - Plan 1: `fit_markov_switching`, `RegimeFit`, `annualized_inflation_pct`, `month_end_index`.
  - `ForecastConfig`.
- Produces (`inflation_regime.forecast.walkforward`):
  - `MODELS = ("arima", "ms")`.
  - `FORECAST_COLUMNS = ("model", "origin", "horizon", "target", "actual", "w_0", "w_1", "mu_0", "mu_1", "sd_0", "sd_1")`. Every predictive is stored as a 2-component normal mixture; ARIMA uses `w_1 = 0`.
  - `select_arima(y: np.ndarray, max_order: int) -> Any`: minimum-AIC `ARIMA(p,0,q)` with a constant, for `p, q ≤ max_order`.
  - `arima_predictive(res, horizons) -> tuple[np.ndarray, np.ndarray]`: means and standard errors at each horizon.
  - `ms_filtered_now(fit: RegimeFit, y: np.ndarray) -> np.ndarray`: the filtered regime probabilities at the last observation, computed with the fit's parameters held fixed, in label order.
  - `ms_predictive(fit, filtered, horizon) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: weights `π Pʰ`, regime means, regime standard deviations.
  - `walk_forward_forecasts(y: pd.Series, cfg: ForecastConfig, seed: int) -> pd.DataFrame`:
    - Origins run monthly from `first_origin`.
    - Every `refit_every_months` origins, it re-selects and re-fits ARIMA and re-fits the MS model.
    - Between re-fits, ARIMA is re-applied (`res.apply`) and the MS model re-filtered, both with fixed parameters.
    - Targets past the data end are omitted.
  - `@dataclass(frozen=True) ForecastEvaluation(accuracy: pd.DataFrame, dm: pd.DataFrame, pit: pd.DataFrame)`:
    - `accuracy`: index `(horizon, model)`; columns `n, rmse, mae, log_score, pit_chi2_p`.
    - `dm`: index `horizon`; columns `n, dm_stat, p_value, more_accurate` (`"ms"`, `"arima"` or `"neither"` at the 5% level).
    - `pit`: index `(horizon, model, bin)`; column `count`.
  - `evaluate_forecasts(forecasts: pd.DataFrame, horizons: Sequence[int], pit_bins: int) -> ForecastEvaluation`.
  - `write_forecast_outputs(forecasts, evaluation, out_dir: Path) -> list[Path]`: writes `forecasts.csv`, `forecast_accuracy.csv`, `forecast_dm.csv` and `forecast_pit.csv`.
  - CLI `forecast(config)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_walkforward.py`:
```python
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import ForecastConfig
from inflation_regime.forecast.walkforward import (
    FORECAST_COLUMNS,
    evaluate_forecasts,
    walk_forward_forecasts,
    write_forecast_outputs,
)
from tests.builders import (
    REGIME_TRANSITION,
    make_config,
    make_raw_sources,
    simulate_markov_chain,
    write_config_yaml,
    write_raw_snapshot,
)

CFG = ForecastConfig(
    first_origin="1988-01", horizons=(1, 12), refit_every_months=12, max_arma_order=1, n_starts=2
)


def _inflation(n: int = 240, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(REGIME_TRANSITION, n, rng)
    y = np.where(s == 0, 2.4, 8.4) + np.where(s == 0, 1.2, 3.6) * rng.standard_normal(n)
    return pd.Series(y, index=pd.date_range("1973-01-31", periods=n, freq="ME"))


@pytest.fixture(scope="module")
def forecasts() -> pd.DataFrame:
    return walk_forward_forecasts(_inflation(), CFG, seed=7)


def test_forecast_rows(forecasts: pd.DataFrame) -> None:
    assert list(forecasts.columns) == list(FORECAST_COLUMNS)
    assert set(forecasts["model"]) == {"arima", "ms"}
    assert forecasts["origin"].min() == pd.Timestamp("1988-01-31")
    last = pd.Timestamp("1992-12-31")
    assert (forecasts["target"] <= last).all()
    assert not forecasts[["actual", "mu_0", "sd_0", "w_0"]].isna().any().any()
    np.testing.assert_allclose(forecasts["w_0"] + forecasts["w_1"], 1.0)
    h12 = forecasts[(forecasts["horizon"] == 12) & (forecasts["model"] == "ms")]
    assert h12["origin"].max() == last - pd.offsets.MonthEnd(12)


def test_no_look_ahead(forecasts: pd.DataFrame) -> None:
    y = _inflation()
    cutoff = pd.Timestamp("1989-06-30")
    corrupted = y.copy()
    corrupted[corrupted.index > cutoff] = 50.0
    again = walk_forward_forecasts(corrupted, CFG, seed=7)
    keep = [c for c in FORECAST_COLUMNS if c != "actual"]
    before = forecasts[forecasts["origin"] <= cutoff][keep].reset_index(drop=True)
    after = again[again["origin"] <= cutoff][keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_arima_on_iid_data_is_calibrated() -> None:
    rng = np.random.default_rng(3)
    y = pd.Series(
        5.0 + rng.standard_normal(300), index=pd.date_range("1960-01-31", periods=300, freq="ME")
    )
    cfg = CFG.model_copy(update={"first_origin": "1980-01", "horizons": (1,)})
    out = walk_forward_forecasts(y, cfg, seed=1)
    arima = out[out["model"] == "arima"]
    assert arima["mu_0"].mean() == pytest.approx(5.0, abs=0.2)
    assert arima["sd_0"].mean() == pytest.approx(1.0, abs=0.15)


def test_evaluation_tables(forecasts: pd.DataFrame) -> None:
    ev = evaluate_forecasts(forecasts, (1, 12), 5)
    assert list(ev.accuracy.columns) == ["n", "rmse", "mae", "log_score", "pit_chi2_p"]
    assert set(ev.accuracy.index) == {(1, "arima"), (1, "ms"), (12, "arima"), (12, "ms")}
    assert list(ev.dm.columns) == ["n", "dm_stat", "p_value", "more_accurate"]
    assert set(ev.dm["more_accurate"]) <= {"ms", "arima", "neither"}
    counts = ev.pit["count"].groupby(level=["horizon", "model"]).sum()
    assert (counts == ev.accuracy["n"].reindex(counts.index)).all()


def test_missing_horizon_reports_empty_row(forecasts: pd.DataFrame) -> None:
    ev = evaluate_forecasts(forecasts, (1, 600), 5)
    assert ev.accuracy.loc[(600, "ms"), "n"] == 0
    assert np.isnan(ev.dm.loc[600, "dm_stat"])


def test_write_outputs(forecasts: pd.DataFrame, tmp_path: Path) -> None:
    paths = write_forecast_outputs(forecasts, evaluate_forecasts(forecasts, (1, 12), 5), tmp_path)
    assert {p.name for p in paths} == {
        "forecasts.csv",
        "forecast_accuracy.csv",
        "forecast_dm.csv",
        "forecast_pit.csv",
    }


def test_cli_forecast(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out")
    raw = cfg.model_dump(mode="json")
    raw["forecast"] = {
        "first_origin": "1988-01",
        "horizons": [1, 12],
        "max_arma_order": 1,
        "n_starts": 2,
    }
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["forecast", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "forecast_dm.csv").exists()
    assert "more_accurate" in result.output
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_walkforward.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.forecast.walkforward`).

- [ ] **Step 3: Implement**

`src/inflation_regime/forecast/walkforward.py`:
```python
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
    "model", "origin", "horizon", "target", "actual",
    "w_0", "w_1", "mu_0", "mu_1", "sd_0", "sd_1",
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
    first = int(dates.searchsorted(month_end_index(pd.PeriodIndex([cfg.first_origin], freq="M"))[0]))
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
                    "w_0": 1.0, "w_1": 0.0,
                    "mu_0": means[j], "mu_1": means[j],
                    "sd_0": sds[j], "sd_1": sds[j],
                }
            )
            w, mu, sd = ms_predictive(ms_fit, filtered, h)
            rows.append(
                {
                    **base,
                    "model": "ms",
                    "w_0": w[0], "w_1": w[1],
                    "mu_0": mu[0], "mu_1": mu[1],
                    "sd_0": sd[0], "sd_1": sd[1],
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
                    "n": 0, "rmse": np.nan, "mae": np.nan, "log_score": np.nan, "pit_chi2_p": np.nan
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
```

Append to `src/inflation_regime/cli.py` (with imports `from inflation_regime.forecast.walkforward import evaluate_forecasts, walk_forward_forecasts, write_forecast_outputs` and `from inflation_regime.regimes.markov import annualized_inflation_pct`):
```python
@app.command()
def forecast(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Walk-forward ARIMA vs Markov-switching inflation forecasts and their evaluation."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    y = annualized_inflation_pct(panel["inflation"])
    forecasts = walk_forward_forecasts(y, cfg.forecast, cfg.seed)
    evaluation = evaluate_forecasts(forecasts, cfg.forecast.horizons, cfg.forecast.pit_bins)
    write_forecast_outputs(forecasts, evaluation, cfg.output_dir)
    pd.set_option("display.width", 160)
    typer.echo("forecast accuracy (annualized monthly inflation, pp):")
    typer.echo(evaluation.accuracy.round(3).to_string())
    typer.echo("Diebold-Mariano (positive = MS more accurate):")
    typer.echo(evaluation.dm.round(4).to_string())
```

In `README.md`, insert directly after the `uv run inflation-regime simulate ...` Quickstart line:
```bash
uv run inflation-regime forecast  # walk-forward ARIMA vs Markov-switching forecast comparison
```

- [ ] **Step 4: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_walkforward.py -q 2>&1 | tail -2`
Expected: all passed.

- [ ] **Step 5: Lint, type-check, full suite, real run, commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
time uv run inflation-regime forecast
```
Expected: completes in a few minutes and prints the accuracy table (horizons 1/12/60 × arima/ms) and the DM table. Record which model wins at each horizon, and the PIT p-values, in the commit body. Do not tune either model to change the result.
```bash
git add src/inflation_regime/forecast/walkforward.py src/inflation_regime/cli.py tests/test_walkforward.py README.md
git commit -m "feat: add walk-forward ARIMA vs Markov-switching forecast comparison" -m "<real-run findings>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Walk-forward allocation backtest and the `backtest` command

**Files:**
- Create: `src/inflation_regime/backtest.py`, `tests/test_backtest.py`
- Modify: `src/inflation_regime/cli.py`, `README.md`

**Interfaces:**
- Consumes:
  - Task 3: `point_weights`.
  - Plan 1–2: `fit_markov_switching`, `annualized_inflation_pct`, `VARIANT_SPECS`, `unconditional_moments`, `simple_excess_moments`, `weights_or_nan`, `stationary_bootstrap_indices`, `make_rng`, `RISKY_ASSETS`, `WRITTEN_COLUMN_NAMES`, `month_end_index`.
  - `BacktestConfig`.
- Produces (`inflation_regime.backtest`):
  - `BENCHMARK_STRATEGIES = ("static_optimum", "60_40", "equal_weight")`
  - `decision_positions(index: pd.DatetimeIndex, first_decision: str, hold_months: int) -> list[int]`: decision positions run from `first_decision` every `hold_months`, and only while at least one month follows.
  - `regime_weights(train: pd.DataFrame, model: str, cfg: BacktestConfig, seed: int) -> tuple[np.ndarray, str, float]`: horizon-optimal weights fitted on `train` only, falling back to static and then equal-weight. A `ThinRegimeError` (an early decision with too few regime months) also falls back to static. Returns `(weights, source actually used, filtered probability of the top regime at the decision date)`.
  - `static_weights(train: pd.DataFrame) -> tuple[np.ndarray, str]`: falls back to equal-weight.
  - `annualized_sharpe(excess: np.ndarray) -> float`: monthly mean × 12 / (monthly std, ddof 1, × √12).
  - `sharpe_difference_test(r_a, r_b, cash, n_bootstrap, block_length, rng) -> dict[str, float]`: keys `sharpe_diff, lower, upper, p_value`. It uses a paired stationary bootstrap of monthly returns, a 90% percentile interval, and a two-sided p-value from the centered bootstrap distribution.
  - `@dataclass(frozen=True) BacktestResults(returns, weights, summary, sharpe_tests, period_performance)`:
    - `returns`: one column per strategy of monthly simple returns, indexed by month.
    - `weights` (the decision log): index `(decision, strategy)`; columns are the assets plus `source`, `p_elevated` (top-regime filtered probability at the decision; NaN for non-regime strategies) and `turnover` (½·Σ|Δtarget weight| versus the previous decision; NaN at the first).
    - `summary`: index `strategy`; columns `ann_return, ann_real_return, ann_volatility, sharpe, max_drawdown, n_months, avg_decision_turnover`.
    - `sharpe_tests`: index `(strategy, benchmark)`.
    - `period_performance`: index `(period, strategy)`; columns `n_months, ann_return, ann_real_return, ann_volatility, sharpe`. Periods are `all`, `yoy_above_<t>pct`, `yoy_at_or_below_<t>pct` (realized YoY CPI in the return month, classified **ex post** for attribution only), and `episode_<start>_<end>` for each configured episode that overlaps the out-of-sample window.
  - `run_backtest(panel: pd.DataFrame, cfg: Config) -> BacktestResults`. The strategies are `regime_<model>` for each `cfg.backtest.regime_models`, plus `BENCHMARK_STRATEGIES`. All hold their target weights with monthly rebalancing.
  - `write_backtest_outputs(results, out_dir) -> list[Path]`: writes `backtest_returns.csv`, `backtest_weights.csv`, `backtest_summary.csv`, `backtest_sharpe_tests.csv` and `backtest_period_performance.csv`.
  - CLI `backtest(config)` (Task 7 adds the `--report` option).

- [ ] **Step 1: Write the failing tests**

`tests/test_backtest.py`:
```python
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import inflation_regime.backtest as backtest_module
from inflation_regime.backtest import (
    BENCHMARK_STRATEGIES,
    BacktestResults,
    annualized_sharpe,
    decision_positions,
    run_backtest,
    sharpe_difference_test,
    write_backtest_outputs,
)
from inflation_regime.cli import app
from inflation_regime.config import Config
from inflation_regime.rng import make_rng
from tests.builders import make_config, make_raw_sources, make_synthetic_panel, write_raw_snapshot

BT = {"first_decision": "1995-01", "hold_months": 60, "n_starts": 2, "n_bootstrap": 200}


def _cfg(tmp: Path) -> Config:
    cfg = make_config(tmp / "raw", tmp / "out")
    raw = cfg.model_dump(mode="json")
    raw["backtest"] = BT
    return Config.model_validate(raw)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_synthetic_panel(480, seed=7)


@pytest.fixture(scope="module")
def results(panel: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> BacktestResults:
    return run_backtest(panel, _cfg(tmp_path_factory.mktemp("bt")))


def test_decision_positions() -> None:
    idx = pd.date_range("1990-01-31", periods=30, freq="ME")
    assert decision_positions(idx, "1990-06", 12) == [5, 17]  # month 29 is last: no decision
    assert decision_positions(idx, "1992-06", 12) == []


def test_returns_cover_the_out_of_sample_months(results: BacktestResults) -> None:
    r = results.returns
    assert list(r.columns) == ["regime_full", "regime_mean_only", *BENCHMARK_STRATEGIES]
    assert r.index[0] == pd.Timestamp("1995-02-28")
    assert r.index[-1] == pd.Timestamp("2012-12-31")
    assert not r.isna().any().any()


def test_benchmark_returns_are_exact(panel: pd.DataFrame, results: BacktestResults) -> None:
    simple = np.expm1(panel[["equity", "bond"]]).loc[results.returns.index]
    expected = 0.6 * simple["equity"] + 0.4 * simple["bond"]
    np.testing.assert_allclose(results.returns["60_40"], expected)


def test_decision_log(results: BacktestResults) -> None:
    w = results.weights
    assert w.index.names == ["decision", "strategy"]
    assets = ["equity", "bond", "gold", "commodity"]
    np.testing.assert_allclose(w[assets].sum(axis=1), 1.0, atol=1e-8)
    assert set(w["source"]) <= {"horizon", "static", "equal_weight", "fixed"}
    regime = w.xs("regime_full", level="strategy")
    assert regime["p_elevated"].between(0, 1).all()
    assert w.xs("60_40", level="strategy")["p_elevated"].isna().all()
    assert np.isnan(regime["turnover"].iloc[0])
    assert (w.xs("60_40", level="strategy")["turnover"].iloc[1:] == 0).all()
    expected = 0.5 * np.abs(np.diff(regime[assets].to_numpy(), axis=0)).sum(axis=1)
    np.testing.assert_allclose(regime["turnover"].iloc[1:], expected)


def test_period_performance(results: BacktestResults) -> None:
    perf = results.period_performance
    assert perf.index.names == ["period", "strategy"]
    periods = list(dict.fromkeys(perf.index.get_level_values("period")))
    assert periods == ["all", "yoy_above_4pct", "yoy_at_or_below_4pct"]  # 2021-23 is outside
    n_all = perf.loc[("all", "60_40"), "n_months"]
    n_split = perf.loc[("yoy_above_4pct", "60_40"), "n_months"] + perf.loc[
        ("yoy_at_or_below_4pct", "60_40"), "n_months"
    ]
    assert n_all == n_split == len(results.returns)
    assert perf.loc[("all", "60_40"), "sharpe"] == pytest.approx(
        results.summary.loc["60_40", "sharpe"]
    )


def test_no_look_ahead(panel: pd.DataFrame, results: BacktestResults, tmp_path: Path) -> None:
    first_decision = results.weights.index.get_level_values("decision")[0]
    corrupted = panel.copy()
    corrupted.loc[corrupted.index > first_decision] += 0.05
    again = run_backtest(corrupted, _cfg(tmp_path))
    pd.testing.assert_frame_equal(
        results.weights.loc[first_decision], again.weights.loc[first_decision]
    )


def test_infeasible_horizon_falls_back(
    panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = backtest_module.point_weights

    def no_horizon(*args: object, **kwargs: object) -> dict[str, np.ndarray]:
        weights = original(*args, **kwargs)
        weights["horizon"] = np.full(4, np.nan)
        return weights

    monkeypatch.setattr(backtest_module, "point_weights", no_horizon)
    out = run_backtest(panel, _cfg(tmp_path))
    sources = out.weights.xs("regime_full", level="strategy")["source"]
    assert set(sources) == {"static"}


def test_sharpe_difference_test() -> None:
    rng = make_rng(1)
    cash = np.full(240, 0.003)
    a = 0.008 + 0.04 * rng.standard_normal(240)
    same = sharpe_difference_test(a, a, cash, 200, 6.0, make_rng(2))
    assert same["sharpe_diff"] == 0.0 and same["p_value"] == 1.0
    better = sharpe_difference_test(a + 0.01, a, cash, 500, 6.0, make_rng(3))
    assert better["sharpe_diff"] > 0 and better["lower"] > 0 and better["p_value"] < 0.05


def test_annualized_sharpe() -> None:
    x = np.array([0.01, 0.03])
    assert annualized_sharpe(x) == pytest.approx(0.02 * 12 / (np.std(x, ddof=1) * np.sqrt(12)))


def test_summary_and_tests(results: BacktestResults) -> None:
    assert list(results.summary.columns) == [
        "ann_return", "ann_real_return", "ann_volatility", "sharpe", "max_drawdown", "n_months",
        "avg_decision_turnover",
    ]
    assert results.sharpe_tests.index.names == ["strategy", "benchmark"]
    assert len(results.sharpe_tests) == 2 * len(BENCHMARK_STRATEGIES)


def test_write_and_cli(results: BacktestResults, tmp_path: Path) -> None:
    paths = write_backtest_outputs(results, tmp_path / "w")
    assert {p.name for p in paths} == {
        "backtest_returns.csv", "backtest_weights.csv", "backtest_summary.csv",
        "backtest_sharpe_tests.csv", "backtest_period_performance.csv",
    }
    assert "commodity_spot_proxy" in (tmp_path / "w" / "backtest_weights.csv").read_text()
    cfg = _cfg(tmp_path)
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    raw = cfg.model_dump(mode="json")
    raw["backtest"] = {**BT, "first_decision": "1985-01"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["backtest", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert "sharpe" in result.output
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_backtest.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.backtest`).

- [ ] **Step 3: Implement**

`src/inflation_regime/backtest.py`:
```python
"""Walk-forward backtest: regime-aware horizon allocations vs static and simple benchmarks.

Protocol (one decision every `hold_months`, starting at `first_decision`):

1. Training window: every panel month up to and including the decision month `t`.
2. Re-estimate the regime model on that window only (multi-start MS fit), then the
   probability-weighted regime moments and the unconditional moments.
3. Horizon-optimal weights: tangency portfolio of the regime-mixture moments over the next
   `horizon_months`, starting from the filtered (real-time) regime probabilities at `t`.
   Fallbacks, recorded in the decision log: static weights if the horizon problem is
   infeasible or a regime is too thin to estimate; equal weight if static is infeasible too.
4. Hold the target weights for months `t+1 .. t+hold_months`, rebalancing monthly; no
   transaction costs.

Nothing after `t` enters step 2 or 3 (pinned by a corruption test). Realized-inflation
period labels in `period_performance` are applied ex post, for attribution only.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import BacktestConfig, Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.data.parsers import month_end_index
from inflation_regime.optimize.resampled import weights_or_nan
from inflation_regime.optimize.risk import max_drawdown
from inflation_regime.pipeline import WRITTEN_COLUMN_NAMES
from inflation_regime.regimes.markov import annualized_inflation_pct, fit_markov_switching
from inflation_regime.regimes.moments import (
    ThinRegimeError,
    simple_excess_moments,
    unconditional_moments,
)
from inflation_regime.regimes.variants import VARIANT_SPECS
from inflation_regime.rng import make_rng
from inflation_regime.simulate.bootstrap import stationary_bootstrap_indices
from inflation_regime.stress import point_weights

BENCHMARK_STRATEGIES = ("static_optimum", "60_40", "equal_weight")
_EQUAL = np.full(len(RISKY_ASSETS), 1.0 / len(RISKY_ASSETS))
_SIXTY_FORTY = np.array([0.6 if a == "equity" else 0.4 if a == "bond" else 0.0 for a in RISKY_ASSETS])
_SHARPE_TEST_KEY = 7


@dataclass(frozen=True)
class BacktestResults:
    returns: pd.DataFrame
    weights: pd.DataFrame
    summary: pd.DataFrame
    sharpe_tests: pd.DataFrame
    period_performance: pd.DataFrame


def decision_positions(index: pd.DatetimeIndex, first_decision: str, hold_months: int) -> list[int]:
    start = int(index.searchsorted(month_end_index(pd.PeriodIndex([first_decision], freq="M"))[0]))
    return list(range(start, len(index) - 1, hold_months))


def static_weights(train: pd.DataFrame) -> tuple[np.ndarray, str]:
    moments = unconditional_moments(train)
    w = weights_or_nan(*simple_excess_moments(*moments.for_regime("all"), moments.columns, RISKY_ASSETS))
    return (w, "static") if not np.isnan(w).any() else (_EQUAL.copy(), "equal_weight")


def regime_weights(
    train: pd.DataFrame, model: str, cfg: BacktestConfig, seed: int
) -> tuple[np.ndarray, str, float]:
    switching_mean, switching_variance = VARIANT_SPECS[model]
    fit = fit_markov_switching(
        annualized_inflation_pct(train["inflation"]),
        n_starts=cfg.n_starts,
        seed=seed,
        switching_mean=switching_mean,
        switching_variance=switching_variance,
    )
    p_top = float(fit.current_probabilities()[-1])
    try:
        weights = point_weights(
            train,
            fit.smoothed,
            fit.current_probabilities(),
            fit.transition,
            cfg.horizon_months,
            RISKY_ASSETS,
        )
    except ThinRegimeError:
        # Early decision dates can leave a regime with too few months to estimate.
        w, source = static_weights(train)
        return w, source, p_top
    for source in ("horizon", "static"):
        if not np.isnan(weights[source]).any():
            return weights[source], source, p_top
    return _EQUAL.copy(), "equal_weight", p_top


def annualized_sharpe(excess: np.ndarray) -> float:
    return float(np.mean(excess) * 12 / (np.std(excess, ddof=1) * np.sqrt(12)))


def sharpe_difference_test(
    r_a: np.ndarray,
    r_b: np.ndarray,
    cash: np.ndarray,
    n_bootstrap: int,
    block_length: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    ea, eb = np.asarray(r_a) - cash, np.asarray(r_b) - cash
    observed = annualized_sharpe(ea) - annualized_sharpe(eb)
    n = len(ea)
    draws = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n, n, block_length, rng)
        draws[b] = annualized_sharpe(ea[idx]) - annualized_sharpe(eb[idx])
    lower, upper = np.percentile(draws, [5.0, 95.0])
    if observed == 0.0:
        p_value = 1.0
    else:
        p_value = float(np.mean(np.abs(draws - observed) >= abs(observed)))
    return {"sharpe_diff": observed, "lower": float(lower), "upper": float(upper), "p_value": p_value}


def _period_metrics(returns: pd.Series, cash: pd.Series, inflation: pd.Series) -> dict[str, float]:
    r = returns.to_numpy(dtype=float)
    n = len(r)
    growth = np.prod(1.0 + r)
    excess = r - cash.to_numpy(dtype=float)
    return {
        "n_months": float(n),
        "ann_return": float(growth ** (12 / n) - 1),
        "ann_real_return": float((growth / np.exp(inflation.sum())) ** (12 / n) - 1),
        "ann_volatility": float(np.std(r, ddof=1) * np.sqrt(12)) if n > 1 else np.nan,
        "sharpe": annualized_sharpe(excess) if n > 1 else np.nan,
    }


def attribution_periods(
    panel: pd.DataFrame, months: pd.DatetimeIndex, threshold: float, episodes: tuple[tuple[str, str], ...]
) -> dict[str, pd.DatetimeIndex]:
    """Ex-post labels for realized months (attribution only; never used for decisions)."""
    yoy = (100.0 * np.expm1(panel["inflation"].rolling(12).sum())).reindex(months)
    periods = {
        "all": months,
        f"yoy_above_{threshold:g}pct": months[(yoy > threshold).to_numpy()],
        f"yoy_at_or_below_{threshold:g}pct": months[(yoy <= threshold).to_numpy()],
    }
    period_index = months.to_period("M")
    for start, end in episodes:
        inside = months[(period_index >= pd.Period(start, "M")) & (period_index <= pd.Period(end, "M"))]
        if len(inside):
            periods[f"episode_{start}_{end}"] = inside
    return periods


def _performance(returns: pd.Series, cash: pd.Series, inflation: pd.Series) -> dict[str, float]:
    r = returns.to_numpy(dtype=float)
    n = len(r)
    growth = np.prod(1.0 + r)
    real_growth = growth / np.exp(inflation.sum())
    nominal_wealth = np.cumprod(1.0 + r)[None, :]
    return {
        "ann_return": float(growth ** (12 / n) - 1),
        "ann_real_return": float(real_growth ** (12 / n) - 1),
        "ann_volatility": float(np.std(r, ddof=1) * np.sqrt(12)),
        "sharpe": annualized_sharpe(r - cash.to_numpy(dtype=float)),
        "max_drawdown": float(max_drawdown(nominal_wealth)[0]),
        "n_months": float(n),
    }


def run_backtest(panel: pd.DataFrame, cfg: Config) -> BacktestResults:
    bt = cfg.backtest
    index = pd.DatetimeIndex(panel.index)
    simple = np.expm1(panel[list(RISKY_ASSETS)].to_numpy(dtype=float))
    strategies = [f"regime_{m}" for m in bt.regime_models] + list(BENCHMARK_STRATEGIES)
    pieces: dict[str, list[pd.Series]] = {s: [] for s in strategies}
    weight_rows: dict[tuple[pd.Timestamp, str], dict[str, float | str]] = {}
    previous: dict[str, np.ndarray] = {}
    for pos in decision_positions(index, bt.first_decision, bt.hold_months):
        train = panel.iloc[: pos + 1]
        hold = slice(pos + 1, min(pos + 1 + bt.hold_months, len(index)))
        chosen: dict[str, tuple[np.ndarray, str, float]] = {
            f"regime_{m}": regime_weights(train, m, bt, cfg.seed) for m in bt.regime_models
        }
        chosen["static_optimum"] = (*static_weights(train), np.nan)
        chosen["60_40"] = (_SIXTY_FORTY, "fixed", np.nan)
        chosen["equal_weight"] = (_EQUAL, "fixed", np.nan)
        for strategy, (w, source, p_top) in chosen.items():
            turnover = (
                0.5 * float(np.abs(w - previous[strategy]).sum()) if strategy in previous else np.nan
            )
            previous[strategy] = w
            weight_rows[(index[pos], strategy)] = {
                **dict(zip(RISKY_ASSETS, w.tolist(), strict=True)),
                "source": source,
                "p_elevated": p_top,
                "turnover": turnover,
            }
            pieces[strategy].append(pd.Series(simple[hold] @ w, index=index[hold]))
    returns = pd.DataFrame({s: pd.concat(pieces[s]) for s in strategies})
    cash = np.expm1(panel["cash"]).loc[returns.index]
    inflation = panel["inflation"].loc[returns.index]
    weights = pd.DataFrame.from_dict(weight_rows, orient="index")
    weights.index = pd.MultiIndex.from_tuples(weights.index, names=["decision", "strategy"])
    summary = pd.DataFrame(
        {s: _performance(returns[s], cash, inflation) for s in strategies}
    ).T.rename_axis("strategy")
    summary["avg_decision_turnover"] = (
        weights["turnover"].groupby(level="strategy").mean().reindex(summary.index)
    )
    period_rows: dict[tuple[str, str], dict[str, float]] = {}
    periods = attribution_periods(
        panel, pd.DatetimeIndex(returns.index), bt.attribution_threshold, bt.episodes
    )
    for period, months in periods.items():
        if len(months) == 0:
            continue
        for s in strategies:
            period_rows[(period, s)] = _period_metrics(
                returns.loc[months, s], cash.loc[months], inflation.loc[months]
            )
    period_performance = pd.DataFrame.from_dict(period_rows, orient="index")
    period_performance.index = pd.MultiIndex.from_tuples(
        period_performance.index, names=["period", "strategy"]
    )
    tests: dict[tuple[str, str], dict[str, float]] = {}
    for i, strategy in enumerate(s for s in strategies if s.startswith("regime_")):
        for j, benchmark in enumerate(BENCHMARK_STRATEGIES):
            tests[(strategy, benchmark)] = sharpe_difference_test(
                returns[strategy].to_numpy(),
                returns[benchmark].to_numpy(),
                cash.to_numpy(),
                bt.n_bootstrap,
                bt.block_length,
                make_rng(cfg.seed, _SHARPE_TEST_KEY, i, j),
            )
    sharpe_tests = pd.DataFrame.from_dict(tests, orient="index")
    sharpe_tests.index = pd.MultiIndex.from_tuples(sharpe_tests.index, names=["strategy", "benchmark"])
    return BacktestResults(
        returns=returns,
        weights=weights,
        summary=summary,
        sharpe_tests=sharpe_tests,
        period_performance=period_performance,
    )


def write_backtest_outputs(results: BacktestResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "backtest_returns.csv": results.returns,
        "backtest_weights.csv": results.weights.rename(columns=WRITTEN_COLUMN_NAMES),
        "backtest_summary.csv": results.summary,
        "backtest_sharpe_tests.csv": results.sharpe_tests,
        "backtest_period_performance.csv": results.period_performance,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        table.to_csv(path)
        paths.append(path)
    return paths
```

Append to `src/inflation_regime/cli.py` (with import `from inflation_regime.backtest import run_backtest, write_backtest_outputs`):
```python
@app.command()
def backtest(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Walk-forward backtest of regime-aware allocations against benchmarks."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    results = run_backtest(panel, cfg)
    write_backtest_outputs(results, cfg.output_dir)
    pd.set_option("display.width", 160)
    first, last = results.returns.index[0], results.returns.index[-1]
    typer.echo(f"out-of-sample: {first:%Y-%m} to {last:%Y-%m} ({len(results.returns)} months)")
    typer.echo(results.summary.round(3).to_string())
    typer.echo("Sharpe difference vs benchmarks (90% bootstrap interval):")
    typer.echo(results.sharpe_tests.round(3).to_string())
    typer.echo("performance by period (realized-inflation labels are ex post):")
    typer.echo(results.period_performance.round(3).to_string())
```

In `README.md`, insert after the `forecast` Quickstart line:
```bash
uv run inflation-regime backtest  # walk-forward regime-aware vs static / 60-40 / equal weight
```

- [ ] **Step 4: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_backtest.py -q 2>&1 | tail -2`
Expected: all passed.

- [ ] **Step 5: Lint, type-check, full suite, real run, commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
time uv run inflation-regime backtest
```
Expected: out-of-sample 1990-02 to 2026-08. Record the Sharpe differences, their intervals and p-values, the high- vs low-inflation-month breakdown, and the 2021–23 episode in the commit body, and state the low-power caveat: few regime switches out of sample.
```bash
git add src/inflation_regime/backtest.py src/inflation_regime/cli.py tests/test_backtest.py README.md
git commit -m "feat: add walk-forward allocation backtest with Sharpe-difference test" -m "<real-run findings>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: The backtest write-up (`docs/BACKTEST.md`)

The backtest is the highlight of this phase, so it gets a self-contained, reviewer-grade document. It is rendered from `BacktestResults` plus the config, so every number in it matches the CSVs and can't go stale. The prose explains the protocol, the safeguards, the statistics and the limitations. The findings section is generated from the numbers: each comparison states its difference, interval, p-value and verdict. No sentence in the document is hand-tuned to the results.

**Files:**
- Create: `src/inflation_regime/backtest_report.py`, `tests/test_backtest_report.py`, `docs/BACKTEST.md` (generated, committed)
- Modify: `src/inflation_regime/cli.py`

**Interfaces:**
- Consumes: `BacktestResults`, `BENCHMARK_STRATEGIES` (Task 6); `Config`; `RISKY_ASSETS`.
- Produces (`inflation_regime.backtest_report`):
  - `STRATEGY_DESCRIPTIONS: dict[str, str]` — one sentence per strategy.
  - `markdown_table(frame: pd.DataFrame, float_format: str = "{:.3f}") -> str` — a GitHub-flavored table that includes the index; NaN renders as `–`.
  - `regime_switches(results: BacktestResults, strategy: str) -> int` — how many times the decision-date filtered top-regime probability crossed 0.5.
  - `render_backtest_report(results: BacktestResults, cfg: Config) -> str`. Sections, in order:
    `# Walk-forward backtest`, `## Summary`, `## Question`, `## Protocol`, `## Look-ahead safeguards`, `## Strategies`, `## Statistics`, `## Results`, `### Performance`, `### Sharpe-ratio differences`, `### Performance by inflation environment`, `### Decision log`, `## Findings`, `## Limitations`, `## Reproduce`.
  - CLI `backtest` gains `--report PATH` (default `docs/BACKTEST.md`), which writes the rendered document.

- [ ] **Step 1: Write the failing tests**

`tests/test_backtest_report.py`:
```python
import re
from pathlib import Path

import pytest

from inflation_regime.backtest import BENCHMARK_STRATEGIES, BacktestResults, run_backtest
from inflation_regime.backtest_report import (
    markdown_table,
    regime_switches,
    render_backtest_report,
)
from inflation_regime.config import Config
from tests.builders import make_config, make_synthetic_panel

SECTIONS = [
    "# Walk-forward backtest",
    "## Summary",
    "## Question",
    "## Protocol",
    "## Look-ahead safeguards",
    "## Strategies",
    "## Statistics",
    "## Results",
    "### Performance",
    "### Sharpe-ratio differences",
    "### Performance by inflation environment",
    "### Decision log",
    "## Findings",
    "## Limitations",
    "## Reproduce",
]


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[BacktestResults, Config]:
    tmp = tmp_path_factory.mktemp("btr")
    raw = make_config(tmp / "raw", tmp / "out").model_dump(mode="json")
    raw["backtest"] = {"first_decision": "1995-01", "hold_months": 60, "n_starts": 2, "n_bootstrap": 200}
    cfg = Config.model_validate(raw)
    return run_backtest(make_synthetic_panel(480, seed=7), cfg), cfg


@pytest.fixture(scope="module")
def report(setup: tuple[BacktestResults, Config]) -> str:
    return render_backtest_report(*setup)


def test_sections_in_order(report: str) -> None:
    positions = [report.index(f"\n{h}\n") if not h.startswith("# ") else report.index(h) for h in SECTIONS]
    assert positions == sorted(positions)


def test_markdown_table() -> None:
    import pandas as pd

    frame = pd.DataFrame({"a": [1.23456, float("nan")], "b": ["x", "y"]}, index=["r1", "r2"])
    frame.index.name = "row"
    assert markdown_table(frame).splitlines() == [
        "| row | a | b |",
        "|---|---:|---|",
        "| r1 | 1.235 | x |",
        "| r2 | – | y |",
    ]


def test_numbers_match_results(setup: tuple[BacktestResults, Config], report: str) -> None:
    results, _ = setup
    for strategy in results.summary.index:
        assert f"| {strategy} |" in report
        assert f"{results.summary.loc[strategy, 'sharpe']:.3f}" in report
    first, last = results.returns.index[0], results.returns.index[-1]
    assert f"{first:%Y-%m} to {last:%Y-%m}" in report


def test_findings_state_every_comparison_with_correct_verdict(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    findings = report.split("## Findings")[1].split("## Limitations")[0]
    for (strategy, benchmark), row in results.sharpe_tests.iterrows():
        line = next(l for l in findings.splitlines() if f"`{strategy}` vs `{benchmark}`" in l)
        assert f"{row['sharpe_diff']:+.2f}" in line
        verdict = "significant at 5%" if row["p_value"] < 0.05 else "not significant at 5%"
        assert verdict in line
    assert len(results.sharpe_tests) == 2 * len(BENCHMARK_STRATEGIES)


def test_decision_log_has_one_row_per_decision(
    setup: tuple[BacktestResults, Config], report: str
) -> None:
    results, _ = setup
    log = report.split("### Decision log")[1].split("## Findings")[0]
    rows = [l for l in log.splitlines() if re.match(r"\| \d{4}-\d{2} \|", l)]
    decisions = results.weights.index.get_level_values("decision").unique()
    assert len(rows) == len(decisions)
    assert "commodity (spot proxy)" in log


def test_limitations_quantify_power(setup: tuple[BacktestResults, Config], report: str) -> None:
    results, _ = setup
    limitations = report.split("## Limitations")[1].split("## Reproduce")[0]
    n_decisions = results.weights.index.get_level_values("decision").nunique()
    assert f"{n_decisions} decisions" in limitations
    assert f"{regime_switches(results, 'regime_full')} regime switch" in limitations
    assert "transaction costs" in limitations


def test_cli_writes_report(tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from inflation_regime.cli import app
    from tests.builders import make_raw_sources, write_raw_snapshot

    raw = make_config(tmp_path / "raw", tmp_path / "out").model_dump(mode="json")
    raw["backtest"] = {"first_decision": "1985-01", "hold_months": 60, "n_starts": 2, "n_bootstrap": 200}
    write_raw_snapshot(tmp_path / "raw", make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    target = tmp_path / "BACKTEST.md"
    result = CliRunner().invoke(app, ["backtest", "--config", str(path), "--report", str(target)])
    assert result.exit_code == 0, result.output
    assert target.read_text().startswith("# Walk-forward backtest")
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_backtest_report.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.backtest_report`).

- [ ] **Step 3: Implement**

`src/inflation_regime/backtest_report.py`:
```python
"""Render the walk-forward backtest as a self-contained Markdown document.

Every number comes from BacktestResults and the config, so the document never drifts from
the CSVs; findings are generated from the statistics, not written to fit them.
"""

import numpy as np
import pandas as pd

from inflation_regime.backtest import BENCHMARK_STRATEGIES, BacktestResults
from inflation_regime.config import Config
from inflation_regime.data.panel import RISKY_ASSETS

STRATEGY_DESCRIPTIONS = {
    "regime_full": (
        "Horizon-optimal max-Sharpe weights from the 2-state Markov-switching model in which "
        "both the mean and the variance of inflation switch; re-estimated at every decision."
    ),
    "regime_mean_only": (
        "Same procedure with the mean-only Markov-switching model (regimes differ only in the "
        "level of inflation, sharing one variance)."
    ),
    "regime_variance_only": (
        "Same procedure with the variance-only Markov-switching model (a pure inflation-"
        "volatility regime)."
    ),
    "static_optimum": (
        "Max-Sharpe weights from unconditional moments of all data to date; the regime-blind "
        "counterpart of the regime strategies."
    ),
    "60_40": "Fixed 60% US equities / 40% 10-year Treasuries.",
    "equal_weight": (
        "Fixed 25% each in US equities, 10-year Treasuries, gold, and the commodity spot proxy."
    ),
}
ASSET_LABELS = {
    "equity": "equity",
    "bond": "10Y Treasury",
    "gold": "gold",
    "commodity": "commodity (spot proxy)",
}


def _cell(value: object, float_format: str) -> str:
    if isinstance(value, float | np.floating):
        return "–" if np.isnan(value) else float_format.format(value)
    return str(value)


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    index_name = " / ".join(str(n) for n in frame.index.names if n is not None) or ""
    header = [index_name, *[str(c) for c in frame.columns]]
    numeric = [pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns]
    align = ["---", *["---:" if n else "---" for n in numeric]]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for idx, row in frame.iterrows():
        label = " / ".join(str(i) for i in idx) if isinstance(idx, tuple) else str(idx)
        cells = [label, *[_cell(v, float_format) for v in row.tolist()]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def regime_switches(results: BacktestResults, strategy: str) -> int:
    p = results.weights.xs(strategy, level="strategy")["p_elevated"].to_numpy(dtype=float)
    state = (p > 0.5).astype(int)
    return int(np.count_nonzero(np.diff(state)))


def _pct(x: float) -> str:
    return "–" if np.isnan(x) else f"{100 * x:.1f}%"


def _verdict(p_value: float) -> str:
    return "significant at 5%" if p_value < 0.05 else "not significant at 5%"


def _decision_log(results: BacktestResults, regime_strategies: list[str]) -> pd.DataFrame:
    decisions = results.weights.index.get_level_values("decision").unique()
    rows: dict[str, dict[str, object]] = {}
    primary = regime_strategies[0]
    for decision in decisions:
        entry: dict[str, object] = {}
        for strategy in regime_strategies:
            record = results.weights.loc[(decision, strategy)]
            entry[f"P(elevated) {strategy}"] = float(record["p_elevated"])
            entry[f"source {strategy}"] = str(record["source"])
        record = results.weights.loc[(decision, primary)]
        for asset in RISKY_ASSETS:
            entry[f"{primary} {ASSET_LABELS[asset]}"] = _pct(float(record[asset]))
        rows[f"{pd.Timestamp(decision):%Y-%m}"] = entry
    log = pd.DataFrame.from_dict(rows, orient="index")
    log.index.name = "decision"
    return log


def render_backtest_report(results: BacktestResults, cfg: Config) -> str:
    bt = cfg.backtest
    returns = results.returns
    first, last, n_months = returns.index[0], returns.index[-1], len(returns)
    decisions = results.weights.index.get_level_values("decision").unique()
    regime_strategies = [s for s in returns.columns if s.startswith("regime_")]
    primary = regime_strategies[0]
    summary = results.summary
    tests = results.sharpe_tests
    best = str(summary["sharpe"].idxmax())
    headline = tests.loc[(primary, "60_40")] if (primary, "60_40") in tests.index else None
    switches = {s: regime_switches(results, s) for s in regime_strategies}
    fallbacks = {
        s: int((results.weights.xs(s, level="strategy")["source"] != "horizon").sum())
        for s in regime_strategies
    }
    out: list[str] = []
    add = out.append

    add("# Walk-forward backtest\n")
    add(
        f"Out-of-sample period: **{first:%Y-%m} to {last:%Y-%m}** ({n_months} months, "
        f"{len(decisions)} decisions every {bt.hold_months} months). Generated by "
        "`inflation-regime backtest`; every number below comes from "
        "`outputs/backtest_*.csv`.\n"
    )

    add("## Summary\n")
    sentence = (
        f"Over {n_months} out-of-sample months the highest Sharpe ratio belongs to `{best}` "
        f"({summary.loc[best, 'sharpe']:.3f})."
    )
    if headline is not None:
        sentence += (
            f" The primary regime-aware strategy `{primary}` has a Sharpe ratio of "
            f"{summary.loc[primary, 'sharpe']:.3f} against {summary.loc['60_40', 'sharpe']:.3f} "
            f"for 60/40: a difference of {headline['sharpe_diff']:+.2f} (90% bootstrap interval "
            f"{headline['lower']:+.2f} to {headline['upper']:+.2f}, p = {headline['p_value']:.3f}), "
            f"{_verdict(float(headline['p_value']))}."
        )
    add(sentence + "\n")

    add("## Question\n")
    add(
        "Would an investor who, each year, re-estimated an inflation-regime model on the data "
        "available at the time and held the resulting horizon-optimal portfolio, have earned a "
        "better risk-adjusted return than (a) the same optimizer ignoring regimes, (b) a 60/40 "
        "portfolio, or (c) equal weights across the four assets? The backtest answers this "
        "without using any information from after each decision date.\n"
    )

    add("## Protocol\n")
    add(
        f"At each decision date *t* (first: {bt.first_decision}; then every "
        f"{bt.hold_months} months):\n"
    )
    add(
        "1. **Training window.** All panel months from 1973-01 up to and including *t* "
        "(an expanding window).\n"
        f"2. **Regime model.** Re-fit the Markov-switching model on that window "
        f"({bt.n_starts} random starts, keep the maximum likelihood). Regime-conditional "
        "moments are probability-weighted with Ledoit-Wolf shrinkage; the regime-blind "
        "benchmark uses unconditional moments of the same window.\n"
        f"3. **Weights.** Long-only maximum-Sharpe weights for the mixture of regime moments "
        f"expected over the next {bt.horizon_months} months, starting from the *filtered* "
        "(real-time) regime probabilities at *t* and the estimated transition matrix. If that "
        "problem is infeasible (no asset beats cash) or a regime is too thin to estimate, the "
        "strategy falls back to static weights, then to equal weights; every fallback is "
        "recorded in the decision log.\n"
        f"4. **Holding.** Hold the target weights for months *t*+1 to *t*+{bt.hold_months}, "
        "rebalancing to target monthly. Returns are simple monthly total returns; no "
        "transaction costs.\n"
    )
    add(
        "```\n"
        "data:   1973 ───────────────── t │ t+1 ……………… t+12 │ t+13 …\n"
        "        [ training window (≤ t) ]│[ hold weights   ]│\n"
        "        fit regimes + moments    │ realized returns │ next decision at t+12\n"
        "```\n"
    )

    add("## Look-ahead safeguards\n")
    add(
        "- The training window is sliced *before* any estimation; nothing dated after *t* is "
        "passed to the regime fit, the moments, or the optimizer.\n"
        "- Allocations use filtered regime probabilities (which condition only on data up to "
        "*t*), never smoothed probabilities (which condition on the whole window).\n"
        "- `tests/test_backtest.py::test_no_look_ahead` perturbs every observation after the "
        "first decision date and asserts the decision's weights are unchanged.\n"
        "- Realized-inflation labels in the *performance by inflation environment* table are "
        "applied ex post, for attribution only; they never feed a decision.\n"
    )

    add("## Strategies\n")
    strategies = pd.DataFrame(
        {"description": [STRATEGY_DESCRIPTIONS.get(s, s) for s in returns.columns]},
        index=pd.Index(returns.columns, name="strategy"),
    )
    add(markdown_table(strategies) + "\n")

    add("## Statistics\n")
    add(
        "- **Sharpe ratio:** mean monthly return in excess of the 1-month T-bill × 12, divided "
        "by the monthly standard deviation of excess returns × √12.\n"
        f"- **Sharpe difference test:** paired stationary block bootstrap of the monthly "
        f"returns (mean block {bt.block_length:g} months, {bt.n_bootstrap} resamples), which "
        "keeps the two strategies' months aligned and preserves serial dependence. The "
        "interval is the 5th–95th percentile of the bootstrap differences; the two-sided "
        "p-value is the share of re-centered bootstrap differences at least as extreme as the "
        "observed one.\n"
        "- **Max drawdown:** largest peak-to-trough fall in nominal wealth.\n"
        "- **Turnover:** half the sum of absolute target-weight changes at a decision.\n"
    )

    add("## Results\n")
    add("### Performance\n")
    shown = summary.copy()
    shown["n_months"] = shown["n_months"].astype(int)
    add(markdown_table(shown) + "\n")
    add("### Sharpe-ratio differences\n")
    add("Strategy minus benchmark; positive favors the strategy.\n")
    add(markdown_table(tests) + "\n")
    add("### Performance by inflation environment\n")
    add(
        f"Months are labelled by realized year-over-year CPI inflation in that month (above or "
        f"at/below {bt.attribution_threshold:g}%) and by named episodes. Sharpe ratio by "
        "period:\n"
    )
    by_period = results.period_performance["sharpe"].unstack("strategy")[list(returns.columns)]
    months_per_period = (
        results.period_performance["n_months"].groupby(level="period").first().astype(int)
    )
    by_period.insert(0, "months", months_per_period.reindex(by_period.index))
    add(markdown_table(by_period) + "\n")
    add("Annualized real return by period:\n")
    real = results.period_performance["ann_real_return"].unstack("strategy")[list(returns.columns)]
    add(markdown_table(real) + "\n")
    add("### Decision log\n")
    add(
        "Filtered probability of the elevated regime at each decision, the weight source used, "
        f"and the weights of `{primary}`.\n"
    )
    add(markdown_table(_decision_log(results, regime_strategies), "{:.2f}") + "\n")

    add("## Findings\n")
    for (strategy, benchmark), row in tests.iterrows():
        add(
            f"- `{strategy}` vs `{benchmark}`: Sharpe difference {row['sharpe_diff']:+.2f} "
            f"(90% interval {row['lower']:+.2f} to {row['upper']:+.2f}, p = "
            f"{row['p_value']:.3f}) — {_verdict(float(row['p_value']))}."
        )
    high = f"yoy_above_{bt.attribution_threshold:g}pct"
    if (high, primary) in results.period_performance.index:
        hp = results.period_performance.loc[(high, primary)]
        h60 = results.period_performance.loc[(high, "60_40")]
        add(
            f"- In the {int(hp['n_months'])} months with realized inflation above "
            f"{bt.attribution_threshold:g}%, `{primary}` returned {_pct(hp['ann_real_return'])} "
            f"a year after inflation against {_pct(h60['ann_real_return'])} for 60/40."
        )
    add("")

    add("## Limitations\n")
    switch_text = ", ".join(f"{switches[s]} regime switch(es) for `{s}`" for s in regime_strategies)
    fallback_text = ", ".join(f"{fallbacks[s]} for `{s}`" for s in regime_strategies)
    add(
        f"- **Low statistical power.** {n_months} months and {len(decisions)} decisions, with "
        f"{switch_text} in the decision-date regime call. Most out-of-sample years sit in the "
        "low regime, so the test has little opportunity to reward regime awareness; wide "
        "intervals are expected and a non-significant result is not evidence of no effect.\n"
        f"- **Fallbacks.** Decisions that did not use horizon-optimal weights: {fallback_text}.\n"
        "- **No transaction costs or taxes.** Turnover is reported so their likely size can be "
        "judged; monthly rebalancing to target adds further unmodelled trading.\n"
        "- **Model choice is not out of sample.** The model family (2-state Markov switching on "
        "monthly CPI) and its settings were chosen while looking at the full 1973–2026 sample; "
        "only the parameters are re-estimated in real time.\n"
        "- **Data.** The commodity series is a monthly-average spot price index, not an "
        "investable return; October 2025 CPI (not published) is interpolated; the latest CPI "
        "vintage is used rather than real-time vintages.\n"
    )

    add("## Reproduce\n")
    add(
        "```bash\n"
        "uv run inflation-regime fetch      # only if data/raw is missing\n"
        "uv run inflation-regime backtest   # writes outputs/backtest_*.csv and this file\n"
        "```\n"
    )
    add(
        f"Settings (`configs/base.yaml`, `backtest:`): first decision {bt.first_decision}, "
        f"hold {bt.hold_months} months, horizon {bt.horizon_months} months, "
        f"{bt.n_starts} MS starts, {bt.n_bootstrap} bootstrap resamples, block "
        f"{bt.block_length:g} months, seed {cfg.seed}."
    )
    return "\n".join(out) + "\n"
```

In `src/inflation_regime/cli.py`, replace the `backtest` command with the version below (add the import `from inflation_regime.backtest_report import render_backtest_report`):
```python
@app.command()
def backtest(
    config: ConfigOption = DEFAULT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to write the Markdown write-up.")
    ] = Path("docs/BACKTEST.md"),
) -> None:
    """Walk-forward backtest of regime-aware allocations against benchmarks."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    results = run_backtest(panel, cfg)
    write_backtest_outputs(results, cfg.output_dir)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_backtest_report(results, cfg))
    pd.set_option("display.width", 160)
    first, last = results.returns.index[0], results.returns.index[-1]
    typer.echo(f"out-of-sample: {first:%Y-%m} to {last:%Y-%m} ({len(results.returns)} months)")
    typer.echo(results.summary.round(3).to_string())
    typer.echo("Sharpe difference vs benchmarks (90% bootstrap interval):")
    typer.echo(results.sharpe_tests.round(3).to_string())
    typer.echo("performance by period (realized-inflation labels are ex post):")
    typer.echo(results.period_performance.round(3).to_string())
    typer.echo(f"write-up -> {report}")
```

- [ ] **Step 4: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_backtest_report.py tests/test_backtest.py -q 2>&1 | tail -2`
Expected: all passed.

- [ ] **Step 5: Render on real data and read it end to end**

Run: `uv run inflation-regime backtest`
Then open `docs/BACKTEST.md` and read it top to bottom as a reviewer would. Check that:
- The Summary sentence and the Findings match the tables.
- The decision log shows the 1990s–2020s regime calls plausibly; for example, the 2021–22 decisions should show a high P(elevated) for `regime_full`.
- The Limitations numbers (decisions, switches, fallbacks) are right.
- The tables render in a Markdown previewer.

If wording is unclear or wrong, fix the renderer's prose, not the numbers. Record the headline result in the commit body.

- [ ] **Step 6: Lint, type-check, full suite, commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
git add src/inflation_regime/backtest_report.py src/inflation_regime/cli.py tests/test_backtest_report.py docs/BACKTEST.md
git commit -m "feat: render the walk-forward backtest as a documented write-up" -m "<headline result>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Robustness grid and the `robustness` command

**Files:**
- Create: `src/inflation_regime/robustness.py`, `tests/test_robustness.py`
- Modify: `src/inflation_regime/cli.py`, `README.md`

**Interfaces:**
- Consumes:
  - Task 2: `fit_markov_switching(order=…)`, `threshold_fit`.
  - Task 3: `analyze_regime_model`, `ModelHorizon`, `ENGINES`.
  - Plan 1: `absolute_regime`, `relative_regime`, `yoy_inflation_pct`, `annualized_inflation_pct`, `ThinRegimeError`, `CoreResults`, `RISKY_ASSETS`, `hard_labels`.
  - `RobustnessConfig`, `SimulationConfig`.
- Produces (`inflation_regime.robustness`):
  - `DEFINITION_KEY_OFFSET = 100` — the RNG key for definition *i* is `100 + i`. The sensitivity runs reuse the `ms_full` key (common random numbers).
  - `regime_definitions(core: CoreResults, cpi: pd.Series, cfg: Config) -> dict[str, Callable[[], RegimeFit]]`. Fits are built lazily so that one failure doesn't stop the rest. The names are:
    - `ms_full`, `ms_mean_only`, `ms_full_ar1`, `ms_three_state`
    - `absolute_<t>pct` for each threshold
    - `relative_<w>y_plus_<m>pp` for each window and margin
    - Thresholds use YoY CPI from the **full** `cpi` history, then restrict labels to the panel's months.
  - `@dataclass(frozen=True) RobustnessResults(regimes: pd.DataFrame, sensitivity: pd.DataFrame)`:
    - `regimes` is indexed by definition. Columns:
      - `status`, `n_regimes`, `bic`, `elevated_share`, `current_top_prob`
      - `share_top_<start>_<end>` per episode
      - `horizon_<asset>`, `top_<asset>`, `low_<asset>`
      - `regime_dependent_assets`, `focus_portfolio`
      - `real_return_median`, `sharpe`, `cvar95`, `prob_real_loss` — from the parametric engine, model scenario, focus portfolio
    - `sensitivity` is indexed by `(variant, engine)`, with the same weight and metric columns. The variants are `baseline`, `block_<b>` per configured block length, `annual_rebalance`, `no_parameter_uncertainty` and `no_commodities`.
  - `run_robustness(core: CoreResults, cpi: pd.Series, cfg: Config) -> RobustnessResults`. A definition that raises `ValueError`, `RuntimeError` or `ThinRegimeError` becomes a row with `status = "failed: <Type>: <message>"`.
  - `write_robustness_outputs(results, out_dir) -> list[Path]`: writes `robustness_regimes.csv` and `robustness_sensitivity.csv`. Every `commodity` in column names and in `regime_dependent_assets` becomes `commodity_spot_proxy`.
  - CLI `robustness(config)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_robustness.py`:
```python
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.config import Config
from inflation_regime.pipeline import CoreResults, run_core
from inflation_regime.robustness import (
    RobustnessResults,
    regime_definitions,
    run_robustness,
    write_robustness_outputs,
)
from tests.builders import make_config, make_raw_sources, make_synthetic_panel, write_raw_snapshot

SIM = {
    "n_paths": 100,
    "horizon_months": 12,
    "n_resamples": 10,
    "switch_month": 6,
    "replay_start": "1975-01",
    "replay_end": "1980-12",
}
ROB = {
    "n_paths": 100,
    "n_resamples": 10,
    "absolute_thresholds": [5.0],
    "relative_windows_years": [2, 60],
    "relative_margins": [0.0],
    "block_lengths": [3.0],
    "episodes": [["1975-01", "1980-12"]],
}


def _cfg(tmp: Path) -> Config:
    raw = make_config(tmp / "raw", tmp / "out", simulation=SIM).model_dump(mode="json")
    raw["robustness"] = ROB
    return Config.model_validate(raw)


def _cpi(panel: pd.DataFrame) -> pd.Series:
    return pd.Series(100.0 * np.exp(panel["inflation"].cumsum()), index=panel.index)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, CoreResults, pd.Series]:
    cfg = _cfg(tmp_path_factory.mktemp("rob"))
    core = run_core(make_synthetic_panel(480, seed=7), cfg)
    return cfg, core, _cpi(core.panel)


@pytest.fixture(scope="module")
def results(setup: tuple[Config, CoreResults, pd.Series]) -> RobustnessResults:
    cfg, core, cpi = setup
    return run_robustness(core, cpi, cfg)


def test_definition_names(setup: tuple[Config, CoreResults, pd.Series]) -> None:
    cfg, core, cpi = setup
    assert list(regime_definitions(core, cpi, cfg)) == [
        "ms_full", "ms_mean_only", "ms_full_ar1", "ms_three_state",
        "absolute_5pct", "relative_2y_plus_0pp", "relative_60y_plus_0pp",
    ]


def test_failed_definition_is_recorded(results: RobustnessResults) -> None:
    status = results.regimes["status"]
    assert status["relative_60y_plus_0pp"].startswith("failed: ValueError")
    assert status["ms_full"] == "ok"
    assert (status.str.startswith("failed") | (status == "ok")).all()


def test_threshold_agrees_with_ms_on_clean_synthetic_regimes(results: RobustnessResults) -> None:
    regimes = results.regimes
    assert regimes.loc["absolute_5pct", "status"] == "ok"
    gap = abs(regimes.loc["absolute_5pct", "elevated_share"] - regimes.loc["ms_full", "elevated_share"])
    assert gap < 0.1
    assert 0 <= regimes.loc["ms_full", "share_top_1975-01_1980-12"] <= 1


def test_regime_row_columns(results: RobustnessResults) -> None:
    row = results.regimes.loc["ms_full"]
    for col in ("horizon_equity", "top_gold", "low_bond", "regime_dependent_assets", "sharpe", "bic"):
        assert col in row.index
    np.testing.assert_allclose(
        row[["horizon_equity", "horizon_bond", "horizon_gold", "horizon_commodity"]].sum(), 1.0
    )


def test_sensitivity_variants(results: RobustnessResults) -> None:
    s = results.sensitivity
    variants = list(dict.fromkeys(s.index.get_level_values("variant")))
    assert variants == [
        "baseline", "block_3", "annual_rebalance", "no_parameter_uncertainty", "no_commodities"
    ]
    assert np.isnan(s.loc[("no_commodities", "parametric"), "horizon_commodity"])
    # Common random numbers: baseline reproduces the ms_full definition row exactly.
    assert s.loc[("baseline", "parametric"), "sharpe"] == pytest.approx(
        results.regimes.loc["ms_full", "sharpe"]
    )
    # Block length changes resampling and the bootstrap engine, never the point estimates.
    assert s.loc[("block_3", "parametric"), "horizon_equity"] == pytest.approx(
        s.loc[("baseline", "parametric"), "horizon_equity"]
    )


def test_outputs_label_proxy(results: RobustnessResults, tmp_path: Path) -> None:
    paths = write_robustness_outputs(results, tmp_path)
    assert {p.name for p in paths} == {"robustness_regimes.csv", "robustness_sensitivity.csv"}
    for p in paths:
        assert not re.search(r"commodity(?!_spot_proxy)", p.read_text())


def test_cli_robustness(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    result = CliRunner().invoke(app, ["robustness", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "robustness_regimes.csv").exists()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_robustness.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.robustness`).

- [ ] **Step 3: Implement**

`src/inflation_regime/robustness.py`:
```python
"""Robustness grid: alternative regime definitions and simulation settings.

Every definition and setting reuses analyze_regime_model; sensitivities on the primary model
share its RNG key (common random numbers) so differences reflect settings, not noise.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inflation_regime.config import Config, SimulationConfig
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.pipeline import CoreResults
from inflation_regime.regimes.markov import (
    RegimeFit,
    annualized_inflation_pct,
    fit_markov_switching,
)
from inflation_regime.regimes.moments import ThinRegimeError
from inflation_regime.regimes.thresholds import (
    absolute_regime,
    relative_regime,
    threshold_fit,
    yoy_inflation_pct,
)
from inflation_regime.simulate.historical import hard_labels
from inflation_regime.stress import ENGINES, UNCERTAINTY_FOCUS, ModelHorizon, analyze_regime_model

DEFINITION_KEY_OFFSET = 100
PRIMARY = "ms_full"


@dataclass(frozen=True)
class RobustnessResults:
    regimes: pd.DataFrame
    sensitivity: pd.DataFrame


def _threshold(labels: pd.Series, inflation: pd.Series, prior: float) -> RegimeFit:
    labels = labels.reindex(inflation.index).dropna().astype(int)
    if labels.empty:
        raise ValueError("definition has no labelled months inside the sample")
    return threshold_fit(labels, inflation, prior=prior)


def regime_definitions(
    core: CoreResults, cpi: pd.Series, cfg: Config
) -> dict[str, Callable[[], RegimeFit]]:
    inflation = annualized_inflation_pct(core.panel["inflation"])
    rob, n_starts = cfg.robustness, cfg.regimes.n_starts
    yoy = yoy_inflation_pct(np.log(cpi).diff().dropna())
    definitions: dict[str, Callable[[], RegimeFit]] = {
        "ms_full": lambda: core.variant_fits["full"],
        "ms_mean_only": lambda: core.variant_fits["mean_only"],
        "ms_full_ar1": lambda: fit_markov_switching(
            inflation, n_starts=n_starts, seed=cfg.seed, order=1
        ),
        "ms_three_state": lambda: fit_markov_switching(
            inflation, k_regimes=3, n_starts=n_starts, seed=cfg.seed
        ),
    }
    for threshold in rob.absolute_thresholds:
        definitions[f"absolute_{threshold:g}pct"] = partial(
            _threshold, absolute_regime(yoy, threshold), inflation, rob.transition_prior
        )
    for window in rob.relative_windows_years:
        for margin in rob.relative_margins:
            definitions[f"relative_{window}y_plus_{margin:g}pp"] = partial(
                _threshold, relative_regime(yoy, window, margin), inflation, rob.transition_prior
            )
    return definitions


def _robustness_sim(cfg: Config) -> SimulationConfig:
    return cfg.simulation.model_copy(
        update={"n_paths": cfg.robustness.n_paths, "n_resamples": cfg.robustness.n_resamples}
    )


def _weights_and_metrics(
    out: ModelHorizon, name: str, engine: str, assets: Sequence[str]
) -> dict[str, Any]:
    alloc = out.point_allocations.loc[name]
    portfolios = set(out.stress_metrics.loc[(name, engine, "model")].index)
    focus = next(p for p in UNCERTAINTY_FOCUS if p in portfolios)
    metrics = out.stress_metrics.loc[(name, engine, "model", focus)]
    row: dict[str, Any] = {f"horizon_{a}": float(alloc.loc["horizon", a]) for a in assets}
    row.update(
        {
            "focus_portfolio": focus,
            "real_return_median": float(metrics["ann_real_return_median"]),
            "sharpe": float(metrics["sharpe"]),
            "cvar95": float(metrics["cvar95_real_horizon_return"]),
            "prob_real_loss": float(metrics["prob_real_loss"]),
        }
    )
    return row


def _regime_row(name: str, fit: RegimeFit, out: ModelHorizon, cfg: Config) -> dict[str, Any]:
    k = len(fit.labels)
    hard = pd.Series(hard_labels(fit.smoothed), index=fit.smoothed.index)
    alloc = out.point_allocations.loc[name]
    top, low = fit.labels[-1], fit.labels[0]
    row: dict[str, Any] = {
        "status": "ok",
        "n_regimes": k,
        "bic": fit.bic,
        "elevated_share": float((hard == k - 1).mean()),
        "current_top_prob": float(fit.current_probabilities()[-1]),
    }
    for start, end in cfg.robustness.episodes:
        window = hard[(hard.index.to_period("M") >= pd.Period(start, "M"))
                      & (hard.index.to_period("M") <= pd.Period(end, "M"))]
        row[f"share_top_{start}_{end}"] = float((window == k - 1).mean()) if len(window) else np.nan
    for question, prefix in ((top, "top"), (low, "low")):
        for asset in RISKY_ASSETS:
            row[f"{prefix}_{asset}"] = float(alloc.loc[question, asset])
    diff = out.regime_difference.loc[name]
    dependent = [str(a) for a in diff.index[diff["regime_dependent"].astype(bool)]]
    row["regime_dependent_assets"] = ",".join(dependent) or "none"
    row.update(_weights_and_metrics(out, name, "parametric", RISKY_ASSETS))
    return row


def run_robustness(core: CoreResults, cpi: pd.Series, cfg: Config) -> RobustnessResults:
    sim = _robustness_sim(cfg)
    rows: dict[str, dict[str, Any]] = {}
    keys: dict[str, int] = {}
    for i, (name, build) in enumerate(regime_definitions(core, cpi, cfg).items()):
        keys[name] = DEFINITION_KEY_OFFSET + i
        try:
            fit = build()
            out = analyze_regime_model(core.panel, fit, name, sim, cfg.seed, keys[name])
            rows[name] = _regime_row(name, fit, out, cfg)
        except (ValueError, RuntimeError, ThinRegimeError) as exc:
            rows[name] = {"status": f"failed: {type(exc).__name__}: {exc}"}
    regimes = pd.DataFrame.from_dict(rows, orient="index").rename_axis("definition")

    primary_fit = core.variant_fits["full"]
    no_commodity = tuple(a for a in RISKY_ASSETS if a != "commodity")
    variants: dict[str, tuple[SimulationConfig, tuple[str, ...]]] = {
        "baseline": (sim, RISKY_ASSETS)
    }
    for block in cfg.robustness.block_lengths:
        variants[f"block_{block:g}"] = (sim.model_copy(update={"block_length": block}), RISKY_ASSETS)
    variants["annual_rebalance"] = (sim.model_copy(update={"rebalance": "annual"}), RISKY_ASSETS)
    variants["no_parameter_uncertainty"] = (
        sim.model_copy(update={"parameter_uncertainty": False}),
        RISKY_ASSETS,
    )
    variants["no_commodities"] = (sim, no_commodity)
    sensitivity_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for variant, (variant_sim, assets) in variants.items():
        out = analyze_regime_model(
            core.panel, primary_fit, PRIMARY, variant_sim, cfg.seed, keys[PRIMARY], assets
        )
        for engine in ENGINES:
            sensitivity_rows[(variant, engine)] = _weights_and_metrics(out, PRIMARY, engine, assets)
    sensitivity = pd.DataFrame.from_dict(sensitivity_rows, orient="index")
    sensitivity.index = pd.MultiIndex.from_tuples(sensitivity.index, names=["variant", "engine"])
    return RobustnessResults(regimes=regimes, sensitivity=sensitivity)


def _label_proxy(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns=lambda c: str(c).replace("commodity", "commodity_spot_proxy"))
    if "regime_dependent_assets" in out.columns:
        out["regime_dependent_assets"] = out["regime_dependent_assets"].str.replace(
            "commodity", "commodity_spot_proxy"
        )
    return out


def write_robustness_outputs(results: RobustnessResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in (
        ("robustness_regimes.csv", results.regimes),
        ("robustness_sensitivity.csv", results.sensitivity),
    ):
        path = out_dir / name
        _label_proxy(table).to_csv(path)
        paths.append(path)
    return paths
```

Append to `src/inflation_regime/cli.py` (with import `from inflation_regime.robustness import run_robustness, write_robustness_outputs`):
```python
@app.command()
def robustness(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Robustness grid over regime definitions and simulation settings."""
    cfg = load_config(config)
    raw = load_raw_sources(cfg.data)
    panel = build_panel(raw, cfg.data.start)
    core = run_core(panel, cfg)
    results = run_robustness(core, raw.cpi, cfg)
    write_robustness_outputs(results, cfg.output_dir)
    pd.set_option("display.width", 200)
    shown = [
        c for c in results.regimes.columns
        if c in ("status", "elevated_share", "current_top_prob", "regime_dependent_assets")
        or c.startswith("horizon_") or c.startswith("share_top_")
    ]
    typer.echo("regime definitions:")
    typer.echo(results.regimes[shown].round(3).to_string())
    typer.echo("simulation-setting sensitivity (primary model, horizon portfolio):")
    typer.echo(results.sensitivity.round(3).to_string())
```

In `README.md`, insert after the `backtest` Quickstart line:
```bash
uv run inflation-regime robustness  # regime definitions x simulation settings grid
```

- [ ] **Step 4: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_robustness.py -q 2>&1 | tail -2`
Expected: all passed.

- [ ] **Step 5: Lint, type-check, full suite, real run, commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1
time uv run inflation-regime robustness
```
Expected: about 18 definitions with `ok` or a recorded failure, and 6 variants × 2 engines of sensitivity. Record in the commit body:
- Which definitions agree with the full MS model on the elevated-regime tilt.
- The episode shares for 1973–82 and 2021–23 per definition. This is the spec §4.3 sanity check.
- BIC for 2- vs 3-state and AR(1).
- How much block length, rebalancing, parameter uncertainty and dropping commodities move the horizon portfolio's metrics.

Do not drop definitions that disagree; disagreement is a finding.
```bash
git add src/inflation_regime/robustness.py src/inflation_regime/cli.py tests/test_robustness.py README.md
git commit -m "feat: add robustness grid over regime definitions and simulation settings" -m "<real-run findings>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
