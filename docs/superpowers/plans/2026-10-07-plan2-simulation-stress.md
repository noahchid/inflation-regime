# Plan 2 — Simulation, Resampling & Stress Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Plan 1's regime-conditional point estimates into the spec's 5-year stochastic analysis: regime-switching Monte Carlo (Student-t and block-bootstrap engines) with parameter uncertainty, horizon-optimal allocations from analytic mixture moments, resampled allocations with confidence intervals and a regime-difference test, and stress tests with real-terms risk metrics — run for both the full and the mean-only regime models.

**Architecture:** New `simulate/` subpackage (stationary bootstrap indices, regime-path generation with transition-matrix draws, Student-t engine, regime-conditional historical bootstrap engine) and new `optimize/` modules (mixture moments, resampled optimization, portfolio risk metrics). `stress.py` orchestrates everything per regime model on top of Plan 1's `CoreResults`; CLI gains `inflation-regime simulate`. All randomness flows through `make_rng(seed, *keys)` so every stream is independent and reproducible.

**Tech Stack:** Python 3.12, numpy, pandas, scipy (`stats.multivariate_t`, `optimize.minimize_scalar`), cvxpy (via Plan 1's `max_sharpe_weights`), statsmodels results from Plan 1, pytest + hypothesis.

**Spec:** `docs/superpowers/specs/2026-09-30-inflation-regime-design.md` — this plan implements §5 (simulation), §6 (horizon-optimal, resampled optimization, regime-difference test), §7 (stress tests, risk metrics). Plan 3 covers §4.4 forecasting, §8 backtest, robustness grid (incl. block-length 3/12 and annual-rebalance sensitivities, threshold-definition runs with Dirichlet transition draws), and the report.

**Decisions carried in from Plan 1 review (binding):**
1. Analyses run for **both** the `full` and `mean_only` regime models (`simulation.regime_models`), because today's regime differs sharply between them (full: 63% elevated; mean-only: 1%).
2. **Spec §6 deviation — resampling does not refit the Markov-switching model per resample.** Each bootstrap resample re-estimates regime *moments* from resampled (month, regime-probability) pairs; regime-*model* uncertainty enters through transition matrices drawn from the MS estimates' asymptotic distribution. Reason: refitting an MS model on block-bootstrapped data with 6-month blocks chops regimes whose expected durations are 14–31 months, distorting persistence, and costs ~500 multi-start fits per model. Flag this in the report's methodology section (Plan 3).

## Global Constraints

- All Plan 1 Global Constraints still apply (Python ≥3.12, uv, ruff/mypy strict/pytest green every task, no network in default tests, commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).
- Work on branch `feat/plan2-simulation`, created from `feat/plan1-core-pipeline` (PR #1 is not merged yet); open a stacked PR against `feat/plan1-core-pipeline` at the end.
- All randomness: `inflation_regime.rng.make_rng(seed, *keys)`; never `np.random.seed` or module-level generators; functions that draw take an explicit `rng: np.random.Generator`.
- Simulated returns are arrays of shape `(n_paths, horizon, n_columns)` holding monthly **log** returns in the panel's `COLUMNS` order `("inflation", "cash", "equity", "bond", "gold", "commodity")`.
- Regime index convention: integer state `r` refers to `fit.labels[r]`; index 0 is the lowest regime (`"low"`), `k-1` the highest (`"elevated"`).
- Regime paths: state `s_0` is drawn from today's filtered probabilities; simulated months `h = 1..H` follow the transition matrix, so month 1 is distributed as `π₀P`. Mixture moments use the same convention (`π_h = π₀Pʰ`, `h = 1..H`).
- Risky assets are `RISKY_ASSETS = ("equity", "bond", "gold", "commodity")`; portfolios are fully invested in them; `cash` is the Sharpe benchmark.
- Every written CSV labels the commodity series `commodity_spot_proxy` (column names and index values), via `inflation_regime.pipeline.WRITTEN_COLUMN_NAMES`.
- Use `set -o pipefail` in every shell chain that pipes a check through `tail`/`grep`.

## Review Focus

1. **A bootstrap resample where a regime is too thin** → that resample is skipped and counted (`MomentPool.n_failed`); only if more than 10% fail does a `ThinRegimeError` stop the run. Pinned in Task 7.
2. **A resample or point estimate where no asset beats cash** → weights are NaN, `feasible_share` reports it, infeasible portfolios are excluded from stress tests, and the run completes. Pinned in Tasks 7 and 9.
3. **Non-finite MS transition covariance** (failed Hessian) → `draw_transition_matrices` raises a clear `ValueError`; with `parameter_uncertainty: false` the analysis still runs. Pinned in Task 3.
4. **Bootstrap engine asked to sample a regime with no historical months** (e.g. no month has P(elevated) > 0.5) → `ValueError` naming the regime instead of an index error. Pinned in Task 6.
5. **Default size (10,000 paths × 60 months) on real data** → completes in minutes with bounded memory (engines loop over the horizon; never materialize `(n_paths, H, d, d)` arrays). Checked in Task 9's real run.

---

## File Map

```
src/inflation_regime/
  rng.py                     # make_rng
  config.py                  # + SimulationConfig (modify)
  pipeline.py                # + CoreResults.variant_fits (modify)
  simulate/__init__.py
  simulate/bootstrap.py      # stationary_bootstrap_indices
  simulate/regime_paths.py   # project_to_simplex, draw_transition_matrices, simulate/constant/switch paths
  simulate/student_t.py      # fit_pooled_df, simulate_student_t
  simulate/historical.py     # hard_labels, window_labels, regime_bootstrap_indices, simulate_regime_bootstrap
  optimize/mixture.py        # horizon_state_probabilities, mixture_moments
  optimize/resampled.py      # MomentPool, bootstrap_moment_pool, ResampledAllocations, resampled_allocations, regime_difference
  optimize/risk.py           # portfolio_returns, wealth, deflate, max_drawdown, cvar, risk_metrics, fan_chart
  stress.py                  # HorizonResults, run_horizon_analysis, write_horizon_outputs
  cli.py                     # + simulate command (modify)
configs/base.yaml            # + simulation block (modify)
tests/
  test_rng.py, test_bootstrap.py, test_regime_paths.py, test_mixture.py, test_student_t.py,
  test_historical.py, test_resampled.py, test_risk.py, test_stress.py
  test_config.py, test_pipeline.py, builders.py (modify)
```

---

### Task 1: Branch, simulation config, RNG streams, expose variant fits

**Files:**
- Create: `src/inflation_regime/rng.py`, `tests/test_rng.py`
- Modify: `src/inflation_regime/config.py`, `configs/base.yaml`, `src/inflation_regime/pipeline.py`, `tests/test_config.py`, `tests/test_pipeline.py`, `tests/builders.py`

**Interfaces:**
- Consumes (Plan 1): `Config`, `_Strict`, `Month` (config.py); `CoreResults`, `run_core` (pipeline.py); `compare_regime_variants` result `.fits: dict[str, RegimeFit]`.
- Produces:
  - `SimulationConfig(n_paths: int = 10_000 [>=100], horizon_months: int = 60 [>=12], parameter_uncertainty: bool = True, n_resamples: int = 500 [>=10], block_length: float = 6.0 [>=1], rebalance: Literal["monthly","annual"] = "monthly", regime_models: tuple[Literal["full","mean_only","variance_only"], ...] = ("full","mean_only"), switch_month: int = 12 [>=1, < horizon_months], replay_start: Month = "1973-01", replay_end: Month = "1982-12")`; `Config.simulation: SimulationConfig`.
  - `make_rng(seed: int, *keys: int) -> np.random.Generator`
  - `CoreResults.variant_fits: dict[str, RegimeFit]` (keys `"full"`, `"mean_only"`, `"variance_only"`; `variant_fits["full"] is regime_fit`).
  - `tests.builders.make_config(raw_dir, output_dir, n_starts=3, simulation=None)` — `simulation: dict | None` is merged into the config.

- [ ] **Step 1: Confirm the branch**

The branch `feat/plan2-simulation` (from `feat/plan1-core-pipeline`) was created when this plan was committed.
Run: `git branch --show-current`
Expected: `feat/plan2-simulation`

- [ ] **Step 2: Write the failing tests**

`tests/test_rng.py`:
```python
from inflation_regime.rng import make_rng


def test_same_keys_reproduce_stream() -> None:
    assert make_rng(7, 1, 2).random() == make_rng(7, 1, 2).random()


def test_different_keys_or_seed_give_different_streams() -> None:
    base = make_rng(7, 1, 2).random()
    assert make_rng(7, 1, 3).random() != base
    assert make_rng(8, 1, 2).random() != base
    assert make_rng(7).random() != base
```

Append to `tests/test_config.py`:
```python
def test_simulation_defaults() -> None:
    sim = load_config(BASE).simulation
    assert sim.n_paths == 10_000
    assert sim.horizon_months == 60
    assert sim.regime_models == ("full", "mean_only")
    assert sim.parameter_uncertainty is True


def test_switch_month_must_be_inside_horizon() -> None:
    raw = _base_dict()
    raw["simulation"] = {"horizon_months": 24, "switch_month": 24}
    with pytest.raises(ValidationError, match="switch_month"):
        Config.model_validate(raw)


def test_unknown_regime_model_rejected() -> None:
    raw = _base_dict()
    raw["simulation"] = {"regime_models": ["full", "threshold"]}
    with pytest.raises(ValidationError):
        Config.model_validate(raw)
```

Append to `tests/test_pipeline.py`:
```python
def test_core_results_expose_variant_fits(results: CoreResults) -> None:
    assert set(results.variant_fits) == {"full", "mean_only", "variance_only"}
    assert results.variant_fits["full"] is results.regime_fit
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_rng.py tests/test_config.py tests/test_pipeline.py -q`
Expected: FAIL — `ModuleNotFoundError: inflation_regime.rng`, `AttributeError: ... 'simulation'`, `AttributeError: ... 'variant_fits'`.

- [ ] **Step 4: Implement**

`src/inflation_regime/rng.py`:
```python
"""Reproducible, independent random streams keyed by purpose."""

import numpy as np


def make_rng(seed: int, *keys: int) -> np.random.Generator:
    """Generator for the stream identified by (seed, keys); keys name what it is used for."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(keys)))
```

In `src/inflation_regime/config.py`, change the typing import to `from typing import Annotated, Literal`, add `model_validator` to the pydantic import, and add before `class Config`:
```python
RegimeModelName = Literal["full", "mean_only", "variance_only"]


class SimulationConfig(_Strict):
    n_paths: int = Field(default=10_000, ge=100)
    horizon_months: int = Field(default=60, ge=12)
    parameter_uncertainty: bool = True
    n_resamples: int = Field(default=500, ge=10)
    block_length: float = Field(default=6.0, ge=1.0)
    rebalance: Literal["monthly", "annual"] = "monthly"
    regime_models: tuple[RegimeModelName, ...] = ("full", "mean_only")
    switch_month: int = Field(default=12, ge=1)
    replay_start: Month = "1973-01"
    replay_end: Month = "1982-12"

    @model_validator(mode="after")
    def _switch_inside_horizon(self) -> "SimulationConfig":
        if self.switch_month >= self.horizon_months:
            raise ValueError("switch_month must be smaller than horizon_months")
        return self
```
and add to `Config`:
```python
    simulation: SimulationConfig = SimulationConfig()
```

Append to `configs/base.yaml`:
```yaml
simulation:
  n_paths: 10000
  horizon_months: 60
  parameter_uncertainty: true
  n_resamples: 500
  block_length: 6.0
  rebalance: monthly
  regime_models: [full, mean_only]
  switch_month: 12
  replay_start: "1973-01"
  replay_end: "1982-12"
```

In `src/inflation_regime/pipeline.py`, add the field to `CoreResults` (after `allocations_mean_only`):
```python
    variant_fits: dict[str, RegimeFit]
```
and pass `variant_fits=variants.fits,` in the `CoreResults(...)` constructor in `run_core`.

In `tests/builders.py`, change `make_config` to accept and merge simulation overrides:
```python
def make_config(
    raw_dir: Path, output_dir: Path, n_starts: int = 3, simulation: dict | None = None
) -> Config:
    def src(name: str, filename: str) -> dict[str, str]:
        return {"url": f"https://example.test/{name}", "filename": filename}

    raw: dict = {
        "seed": 7,
        "output_dir": str(output_dir),
        "data": {
            "raw_dir": str(raw_dir),
            "start": "1973-01",
            "cpi": src("cpi", "cpi.csv"),
            "dgs10": src("dgs10", "dgs10.csv"),
            "french": src("french", "french_factors.zip"),
            "gold": src("gold", "gold_daily.csv"),
            "pink_sheet": src("pink_sheet", "pink_sheet_monthly.xlsx"),
        },
        "regimes": {"k_regimes": 2, "n_starts": n_starts},
    }
    if simulation is not None:
        raw["simulation"] = simulation
    return Config.model_validate(raw)
```

- [ ] **Step 5: Run tests**

Run: `set -o pipefail; uv run pytest -q 2>&1 | tail -1`
Expected: all passed.

- [ ] **Step 6: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/rng.py src/inflation_regime/config.py src/inflation_regime/pipeline.py configs/base.yaml tests/test_rng.py tests/test_config.py tests/test_pipeline.py tests/builders.py
git commit -m "feat: add simulation config, keyed RNG streams, expose variant fits" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Stationary block bootstrap indices

**Files:**
- Create: `src/inflation_regime/simulate/__init__.py`, `src/inflation_regime/simulate/bootstrap.py`, `tests/test_bootstrap.py`

**Interfaces:**
- Produces: `stationary_bootstrap_indices(n_obs: int, n_draws: int, mean_block: float, rng: np.random.Generator) -> np.ndarray` (int, shape `(n_draws,)`, values in `[0, n_obs)`). Politis–Romano: first index uniform; each later step restarts at a uniform index with probability `1/mean_block`, otherwise continues to the next index, wrapping circularly.

- [ ] **Step 1: Write the failing tests**

`tests/test_bootstrap.py`:
```python
import numpy as np
import pytest

from inflation_regime.rng import make_rng
from inflation_regime.simulate.bootstrap import stationary_bootstrap_indices


def test_indices_in_range_and_reproducible() -> None:
    a = stationary_bootstrap_indices(50, 1000, 6.0, make_rng(1))
    b = stationary_bootstrap_indices(50, 1000, 6.0, make_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() < 50


@pytest.mark.parametrize("mean_block", [3.0, 6.0, 12.0])
def test_continuation_rate_matches_mean_block_length(mean_block: float) -> None:
    n_obs, n_draws = 100_000, 200_000
    idx = stationary_bootstrap_indices(n_obs, n_draws, mean_block, make_rng(2))
    continued = np.mean(idx[1:] == (idx[:-1] + 1) % n_obs)
    expected = 1.0 - 1.0 / mean_block  # chance restarts landing on i+1 are ~1/n_obs
    se = np.sqrt(expected * (1 - expected) / (n_draws - 1))
    assert abs(continued - expected) < 4 * se


def test_mean_block_one_is_iid() -> None:
    idx = stationary_bootstrap_indices(1_000_000, 10_000, 1.0, make_rng(3))
    assert np.mean(idx[1:] == idx[:-1] + 1) < 0.001


def test_wraps_circularly() -> None:
    idx = stationary_bootstrap_indices(5, 2000, 1e9, make_rng(4))  # never restarts
    np.testing.assert_array_equal(idx[1:], (idx[:-1] + 1) % 5)


def test_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="mean_block"):
        stationary_bootstrap_indices(10, 10, 0.5, make_rng(5))
    with pytest.raises(ValueError, match="n_obs"):
        stationary_bootstrap_indices(0, 10, 2.0, make_rng(5))
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_bootstrap.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.simulate`).

- [ ] **Step 3: Implement**

`src/inflation_regime/simulate/__init__.py`:
```python
"""Monte Carlo simulation: regime paths and return engines."""
```

`src/inflation_regime/simulate/bootstrap.py`:
```python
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_bootstrap.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/simulate tests/test_bootstrap.py
git commit -m "feat: add stationary block bootstrap indices" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Regime paths and transition-matrix uncertainty

**Files:**
- Create: `src/inflation_regime/simulate/regime_paths.py`, `tests/test_regime_paths.py`

**Interfaces:**
- Consumes: `RegimeFit` (Plan 1: `raw_params`, `raw_cov`, `state_order`, `labels`, `transition`); `_to_regime_fit`, `MarkovRegression` (tests only); `simulate_markov_chain` (tests.builders).
- Produces:
  - `project_to_simplex(v: np.ndarray) -> np.ndarray` (projects the last axis onto the probability simplex)
  - `draw_transition_matrices(fit: RegimeFit, n_draws: int, rng) -> np.ndarray` shape `(n_draws, k, k)`, row-stochastic, in `fit.labels` order
  - `simulate_regime_paths(start_probs: np.ndarray, transitions: np.ndarray, n_paths: int, horizon: int, rng) -> np.ndarray` int `(n_paths, horizon)`; `transitions` is `(k, k)` or per-path `(n_paths, k, k)`
  - `constant_regime_paths(n_paths: int, horizon: int, regime: int) -> np.ndarray`
  - `switch_regime_paths(n_paths: int, horizon: int, before: int, after: int, switch_month: int) -> np.ndarray` (months `1..switch_month` in `before`, the rest in `after`)

statsmodels names transition parameters `p[j->i] = P(s_t = i | s_{t-1} = j)` for `i < k-1`; the last column is `1 − Σ`. `fit.raw_cov` is the covariance of those untransformed parameters.

- [ ] **Step 1: Write the failing tests**

`tests/test_regime_paths.py`:
```python
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from inflation_regime.regimes.markov import RegimeFit, _to_regime_fit
from inflation_regime.rng import make_rng
from inflation_regime.simulate.regime_paths import (
    constant_regime_paths,
    draw_transition_matrices,
    project_to_simplex,
    simulate_regime_paths,
    switch_regime_paths,
)
from tests.builders import simulate_markov_chain


def test_project_to_simplex_examples() -> None:
    np.testing.assert_allclose(project_to_simplex(np.array([0.6, 0.6])), [0.5, 0.5])
    np.testing.assert_allclose(project_to_simplex(np.array([1.2, -0.1])), [1.0, 0.0])
    valid = np.array([[0.2, 0.3, 0.5], [0.9, 0.1, 0.0]])
    np.testing.assert_allclose(project_to_simplex(valid), valid)


def test_project_to_simplex_outputs_are_distributions() -> None:
    v = make_rng(1).normal(size=(500, 3))
    p = project_to_simplex(v)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1.0)


def _fit_with_high_mean_first() -> RegimeFit:
    p = np.array([[0.98, 0.02], [0.10, 0.90]])
    rng = np.random.default_rng(21)
    s = simulate_markov_chain(p, 3000, rng)
    y = np.where(s == 0, 2.0, 8.0) + np.where(s == 0, 1.0, 3.0) * rng.standard_normal(3000)
    series = pd.Series(y, index=pd.date_range("1900-01-31", periods=3000, freq="ME"))
    model = MarkovRegression(series, k_regimes=2, trend="c", switching_variance=True)
    res = model.fit(start_params=[0.9, 0.02, 8.0, 2.0, 9.0, 1.0], disp=False)
    fit = _to_regime_fit(res, 2)
    assert fit.state_order == (1, 0)
    return fit


@pytest.fixture(scope="module")
def fit() -> RegimeFit:
    return _fit_with_high_mean_first()


def test_draws_are_centered_on_estimate_in_label_order(fit: RegimeFit) -> None:
    draws = draw_transition_matrices(fit, 20_000, make_rng(2))
    assert draws.shape == (20_000, 2, 2)
    np.testing.assert_allclose(draws.sum(axis=2), 1.0)
    np.testing.assert_allclose(draws.mean(axis=0), fit.transition, atol=0.005)


def test_draw_spread_matches_standard_errors(fit: RegimeFit) -> None:
    draws = draw_transition_matrices(fit, 20_000, make_rng(3))
    raw_state_of_low = fit.state_order[0]
    se = float(np.sqrt(fit.raw_cov.loc[f"p[{raw_state_of_low}->0]", f"p[{raw_state_of_low}->0]"]))
    assert draws[:, 0, 0].std() == pytest.approx(se, rel=0.1)


def test_non_finite_covariance_raises(fit: RegimeFit) -> None:
    broken_cov = fit.raw_cov.copy()
    broken_cov.iloc[0, 0] = np.nan
    broken = RegimeFit(**{**fit.__dict__, "raw_cov": broken_cov})
    with pytest.raises(ValueError, match="not finite"):
        draw_transition_matrices(broken, 10, make_rng(4))


def test_paths_follow_transition_frequencies() -> None:
    p = np.array([[0.9, 0.1], [0.3, 0.7]])
    paths = simulate_regime_paths(np.array([0.75, 0.25]), p, 20_000, 30, make_rng(5))
    prev, nxt = paths[:, :-1].ravel(), paths[:, 1:].ravel()
    for i in range(2):
        from_i = prev == i
        freq = np.mean(nxt[from_i] == 1 - i)
        se = np.sqrt(p[i, 1 - i] * (1 - p[i, 1 - i]) / from_i.sum())
        assert abs(freq - p[i, 1 - i]) < 4 * se


def test_first_month_is_one_step_after_today() -> None:
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    paths = simulate_regime_paths(np.array([1.0, 0.0]), p, 40_000, 1, make_rng(6))
    share = np.mean(paths[:, 0] == 1)
    assert abs(share - 0.3) < 4 * np.sqrt(0.3 * 0.7 / 40_000)


def test_per_path_transition_matrices_are_used() -> None:
    stay = np.eye(2)
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    transitions = np.stack([stay] * 3 + [flip] * 3)
    paths = simulate_regime_paths(np.array([1.0, 0.0]), transitions, 6, 4, make_rng(7))
    np.testing.assert_array_equal(paths[:3], 0)
    np.testing.assert_array_equal(paths[3:], [[1, 0, 1, 0]] * 3)


def test_forced_paths() -> None:
    np.testing.assert_array_equal(constant_regime_paths(2, 3, 1), [[1, 1, 1], [1, 1, 1]])
    np.testing.assert_array_equal(switch_regime_paths(1, 5, 0, 1, 2), [[0, 0, 1, 1, 1]])
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_regime_paths.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.simulate.regime_paths`).

- [ ] **Step 3: Implement**

`src/inflation_regime/simulate/regime_paths.py`:
```python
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
    return np.maximum(v - theta, 0.0)


def _multivariate_normal(
    mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    return mean + rng.standard_normal((n, len(mean))) @ root.T


def draw_transition_matrices(
    fit: RegimeFit, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Transition matrices drawn from the asymptotic normal distribution of the MS estimates."""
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_regime_paths.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/simulate/regime_paths.py tests/test_regime_paths.py
git commit -m "feat: simulate regime paths with transition-matrix uncertainty" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Analytic horizon mixture moments

**Files:**
- Create: `src/inflation_regime/optimize/mixture.py`, `tests/test_mixture.py`

**Interfaces:**
- Consumes: `simulate_regime_paths` (Task 3, tests only), `make_rng`.
- Produces:
  - `horizon_state_probabilities(start_probs: np.ndarray, transition: np.ndarray, horizon: int) -> np.ndarray` shape `(horizon, k)`, row h−1 = `π₀Pʰ`
  - `mixture_moments(start_probs, transition, means: np.ndarray (k, n), covs: np.ndarray (k, n, n), horizon: int) -> tuple[np.ndarray, np.ndarray]` — mean and covariance of one month's return pooled over months 1..H: `w = avg_h π_h`, `μ = Σ_k w_k μ_k`, `Σ = Σ_k w_k(Σ_k + μ_kμ_kᵀ) − μμᵀ`.

- [ ] **Step 1: Write the failing tests**

`tests/test_mixture.py`:
```python
import numpy as np
import pytest

from inflation_regime.optimize.mixture import horizon_state_probabilities, mixture_moments
from inflation_regime.rng import make_rng
from inflation_regime.simulate.regime_paths import simulate_regime_paths

P = np.array([[0.95, 0.05], [0.10, 0.90]])
MEANS = np.array([[0.006, 0.002], [-0.002, 0.008]])
COVS = np.array(
    [[[0.0016, 0.0002], [0.0002, 0.0009]], [[0.0030, -0.0004], [-0.0004, 0.0020]]]
)


def test_horizon_state_probabilities() -> None:
    probs = horizon_state_probabilities(np.array([1.0, 0.0]), P, 3)
    assert probs.shape == (3, 2)
    np.testing.assert_allclose(probs[0], P[0])
    np.testing.assert_allclose(probs[2], np.array([1.0, 0.0]) @ np.linalg.matrix_power(P, 3))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_identical_regimes_return_that_regime() -> None:
    mu, cov = mixture_moments(
        np.array([0.3, 0.7]), P, np.stack([MEANS[0]] * 2), np.stack([COVS[0]] * 2), 12
    )
    np.testing.assert_allclose(mu, MEANS[0])
    np.testing.assert_allclose(cov, COVS[0], atol=1e-15)


def test_absorbing_regime() -> None:
    mu, cov = mixture_moments(np.array([0.0, 1.0]), np.eye(2), MEANS, COVS, 60)
    np.testing.assert_allclose(mu, MEANS[1])
    np.testing.assert_allclose(cov, COVS[1], atol=1e-15)


def test_matches_pooled_moments_of_simulation() -> None:
    start, horizon, n_paths = np.array([0.5, 0.5]), 24, 40_000
    rng = make_rng(1)
    paths = simulate_regime_paths(start, P, n_paths, horizon, rng)
    chol = np.linalg.cholesky(COVS)
    z = rng.standard_normal((n_paths, horizon, 2))
    draws = MEANS[paths] + np.einsum("phij,phj->phi", chol[paths], z)
    pooled = draws.reshape(-1, 2)
    mu, cov = mixture_moments(start, P, MEANS, COVS, horizon)
    # Regime persistence correlates months within a path; bound the error by paths, not draws.
    tolerance = 4 * pooled.std(axis=0) / np.sqrt(n_paths)
    assert np.all(np.abs(pooled.mean(axis=0) - mu) < tolerance)
    np.testing.assert_allclose(np.cov(pooled, rowvar=False), cov, rtol=0.03)


def test_shape_validation() -> None:
    with pytest.raises(ValueError, match="regimes"):
        mixture_moments(np.array([1.0, 0.0]), P, MEANS[:1], COVS[:1], 12)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_mixture.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.optimize.mixture`).

- [ ] **Step 3: Implement**

`src/inflation_regime/optimize/mixture.py`:
```python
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_mixture.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/optimize/mixture.py tests/test_mixture.py
git commit -m "feat: add analytic horizon mixture moments" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Student-t engine with pooled degrees of freedom

**Files:**
- Create: `src/inflation_regime/simulate/student_t.py`, `tests/test_student_t.py`

**Interfaces:**
- Produces:
  - `fit_pooled_df(X: np.ndarray (T, d), probs: np.ndarray (T, k), log_mean: np.ndarray (k, d), log_cov: np.ndarray (k, d, d), bounds: tuple[float, float] = (2.1, 200.0)) -> float` — maximizes the probability-weighted pseudo-log-likelihood `Σ_k Σ_t p_tk log t_ν(x_t; μ_k, Σ_k(ν−2)/ν)` over one shared ν with location/covariance held at their estimates.
  - `simulate_student_t(regime_paths: np.ndarray (n, H), log_mean: np.ndarray (m, k, d), log_cov: np.ndarray (m, k, d, d), df: float, rng, pool_index: np.ndarray | None = None) -> np.ndarray (n, H, d)` — `pool_index[p]` selects path p's parameter set (`None` requires `m == 1`). The scale matrix is `cov·(ν−2)/ν`, so draws have covariance `cov`.

- [ ] **Step 1: Write the failing tests**

`tests/test_student_t.py`:
```python
import numpy as np
import pytest
from scipy.stats import kurtosis, multivariate_t

from inflation_regime.rng import make_rng
from inflation_regime.simulate.student_t import fit_pooled_df, simulate_student_t

MEAN = np.array([0.005, 0.002, 0.004])
COV = np.array([[0.0016, 0.0003, 0.0], [0.0003, 0.0009, 0.0001], [0.0, 0.0001, 0.0025]])


def test_recovers_degrees_of_freedom() -> None:
    df_true = 5.0
    shape = COV * (df_true - 2) / df_true
    X = multivariate_t(loc=MEAN, shape=shape, df=df_true).rvs(size=6000, random_state=1)
    probs = np.ones((6000, 1))
    df_hat = fit_pooled_df(X, probs, MEAN[None], COV[None])
    assert 4.3 < df_hat < 5.9


def test_gaussian_data_gives_large_df() -> None:
    X = make_rng(2).multivariate_normal(MEAN, COV, size=6000)
    assert fit_pooled_df(X, np.ones((6000, 1)), MEAN[None], COV[None]) > 30


def test_regime_weights_route_observations() -> None:
    rng = make_rng(3)
    shape = COV * 3 / 5
    heavy = multivariate_t(loc=MEAN, shape=shape, df=5).rvs(size=4000, random_state=4)
    noise_mean = MEAN + 1.0  # a second regime far away that gets zero weight
    X = np.vstack([heavy, rng.multivariate_normal(noise_mean, COV, size=4000)])
    probs = np.vstack([np.tile([1.0, 0.0], (4000, 1)), np.tile([0.0, 1.0], (4000, 1))])
    df_hat = fit_pooled_df(X, probs, np.stack([MEAN, noise_mean]), np.stack([COV, COV]))
    assert df_hat < 15  # pooled across a t(5) regime and a Gaussian regime


def test_engine_reproduces_regime_moments_with_heavy_tails() -> None:
    log_mean = np.stack([MEAN - 0.01, MEAN])[None]  # m=1, k=2
    log_cov = np.stack([COV, COV])[None]
    paths = np.ones((40_000, 3), dtype=int)
    draws = simulate_student_t(paths, log_mean, log_cov, 6.0, make_rng(5)).reshape(-1, 3)
    se = draws.std(axis=0) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - MEAN) < 4 * se)
    np.testing.assert_allclose(np.cov(draws, rowvar=False), COV, rtol=0.05, atol=2e-5)
    assert np.all(kurtosis(draws, axis=0) > 1.5)  # t(6) excess kurtosis is 3


def test_pool_index_selects_parameters_per_path() -> None:
    log_mean = np.stack([np.zeros((1, 3)), np.ones((1, 3))])  # m=2, k=1
    log_cov = np.broadcast_to(COV * 1e-6, (2, 1, 3, 3)).copy()
    paths = np.zeros((4, 2), dtype=int)
    draws = simulate_student_t(
        paths, log_mean, log_cov, 8.0, make_rng(6), pool_index=np.array([0, 1, 0, 1])
    )
    np.testing.assert_allclose(draws[[0, 2]], 0.0, atol=0.01)
    np.testing.assert_allclose(draws[[1, 3]], 1.0, atol=0.01)


def test_requires_pool_index_for_multiple_parameter_sets() -> None:
    with pytest.raises(ValueError, match="pool_index"):
        simulate_student_t(
            np.zeros((2, 2), dtype=int), np.zeros((2, 1, 3)), np.stack([COV[None]] * 2), 5.0,
            make_rng(7),
        )
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_student_t.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.simulate.student_t`).

- [ ] **Step 3: Implement**

`src/inflation_regime/simulate/student_t.py`:
```python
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_student_t.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/simulate/student_t.py tests/test_student_t.py
git commit -m "feat: add Student-t return engine with pooled degrees of freedom" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Regime-conditional historical bootstrap engine

**Files:**
- Create: `src/inflation_regime/simulate/historical.py`, `tests/test_historical.py`

**Interfaces:**
- Produces:
  - `hard_labels(probs: pd.DataFrame) -> np.ndarray` (argmax column index per month)
  - `window_labels(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray` (0 inside `[start, end]` months, −1 outside; `ValueError` if empty)
  - `regime_bootstrap_indices(labels: np.ndarray (T,), regime_paths: np.ndarray (n, H), mean_block: float, rng) -> np.ndarray (n, H)` — a path continues to the next historical month with probability `1 − 1/mean_block` **only if** that month exists and carries the path's current regime label; otherwise it draws a uniform month from those labelled with the current regime. `ValueError` naming any regime in `regime_paths` with no labelled months.
  - `simulate_regime_bootstrap(history: np.ndarray (T, d), labels, regime_paths, mean_block, rng) -> np.ndarray (n, H, d)`

- [ ] **Step 1: Write the failing tests**

`tests/test_historical.py`:
```python
import numpy as np
import pandas as pd
import pytest

from inflation_regime.rng import make_rng
from inflation_regime.simulate.historical import (
    hard_labels,
    regime_bootstrap_indices,
    simulate_regime_bootstrap,
    window_labels,
)


def test_hard_labels() -> None:
    probs = pd.DataFrame({"low": [0.9, 0.2, 0.5], "elevated": [0.1, 0.8, 0.5]})
    np.testing.assert_array_equal(hard_labels(probs), [0, 1, 0])


def test_window_labels() -> None:
    idx = pd.date_range("1972-11-30", periods=5, freq="ME")
    np.testing.assert_array_equal(window_labels(idx, "1973-01", "1973-02"), [-1, -1, 0, 0, -1])
    with pytest.raises(ValueError, match="no months"):
        window_labels(idx, "1990-01", "1990-12")


def test_draws_only_months_of_the_current_regime() -> None:
    rng = make_rng(1)
    labels = rng.integers(2, size=500)
    paths = rng.integers(2, size=(300, 40))
    idx = regime_bootstrap_indices(labels, paths, 6.0, make_rng(2))
    np.testing.assert_array_equal(labels[idx], paths)


def test_continuation_rate_within_one_regime() -> None:
    labels = np.zeros(100_000, dtype=int)
    paths = np.zeros((200, 600), dtype=int)
    idx = regime_bootstrap_indices(labels, paths, 6.0, make_rng(3))
    continued = np.mean(idx[:, 1:] == idx[:, :-1] + 1)
    se = np.sqrt((5 / 6) * (1 / 6) / idx[:, 1:].size)
    assert abs(continued - 5 / 6) < 4 * se + 1e-4


def test_blocks_stop_at_regime_boundaries() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    paths = np.zeros((500, 10), dtype=int)
    idx = regime_bootstrap_indices(labels, paths, 1e9, make_rng(4))  # always try to continue
    assert np.all(idx <= 2)  # never runs from month 2 into regime-1 month 3


def test_window_bootstrap_stays_in_window() -> None:
    labels = np.array([-1, -1, 0, 0, 0, -1])
    paths = np.zeros((100, 12), dtype=int)
    history = np.arange(6, dtype=float)[:, None]
    draws = simulate_regime_bootstrap(history, labels, paths, 3.0, make_rng(5))
    assert draws.shape == (100, 12, 1)
    assert set(np.unique(draws)) <= {2.0, 3.0, 4.0}


def test_missing_regime_raises_with_name() -> None:
    with pytest.raises(ValueError, match="regime 1"):
        regime_bootstrap_indices(np.zeros(10, dtype=int), np.ones((2, 2), dtype=int), 3.0, make_rng(6))
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_historical.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.simulate.historical`).

- [ ] **Step 3: Implement**

`src/inflation_regime/simulate/historical.py`:
```python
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
    return np.asarray(history)[regime_bootstrap_indices(labels, regime_paths, mean_block, rng)]
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_historical.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/simulate/historical.py tests/test_historical.py
git commit -m "feat: add regime-conditional historical bootstrap engine" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Resampled optimization and the regime-difference test

**Files:**
- Create: `src/inflation_regime/optimize/resampled.py`, `tests/test_resampled.py`

**Interfaces:**
- Consumes: `stationary_bootstrap_indices` (Task 2); `mixture_moments` (Task 4); Plan 1 `regime_moments`, `ThinRegimeError`, `simple_excess_moments`, `max_sharpe_weights`, `InfeasibleTangencyError`.
- Produces:
  - `MAX_FAILED_SHARE = 0.1`
  - `@dataclass(frozen=True) MomentPool(labels: tuple[str, ...], columns: tuple[str, ...], log_mean: np.ndarray (m, L, d), log_cov: np.ndarray (m, L, d, d), n_failed: int)`
  - `bootstrap_moment_pool(panel: pd.DataFrame, probs: pd.DataFrame, n_resamples: int, mean_block: float, rng) -> MomentPool` — `probs` may include an all-ones `"all"` column for unconditional moments.
  - `weights_or_nan(mu: np.ndarray, cov: np.ndarray) -> np.ndarray` (NaNs when infeasible)
  - `@dataclass(frozen=True) ResampledAllocations(questions: tuple[str, ...], assets: tuple[str, ...], weights: np.ndarray (m, q, a))` with `summary(level: float = 0.90) -> pd.DataFrame` (MultiIndex `(question, asset)`; columns `mean, lower, upper, feasible_share`)
  - `resampled_allocations(pool: MomentPool, regime_labels: Sequence[str], start_probs: np.ndarray, transitions: np.ndarray (m, k, k), horizon: int, assets: Sequence[str], static_label: str = "all") -> ResampledAllocations` — questions are `(*regime_labels, "static", "horizon")`.
  - `regime_difference(resampled: ResampledAllocations, high: str, low: str, level: float = 0.90) -> pd.DataFrame` (index assets; columns `mean_diff, lower, upper, n_used, regime_dependent`)

- [ ] **Step 1: Write the failing tests**

`tests/test_resampled.py`:
```python
import numpy as np
import pandas as pd
import pytest

from inflation_regime.optimize.resampled import (
    ResampledAllocations,
    bootstrap_moment_pool,
    regime_difference,
    resampled_allocations,
)
from inflation_regime.optimize.tangency import max_sharpe_weights
from inflation_regime.regimes.moments import ThinRegimeError, regime_moments, simple_excess_moments
from inflation_regime.rng import make_rng

COLUMNS = ["cash", "equity", "bond", "gold"]
ASSETS = ["equity", "bond", "gold"]
VOLS = np.array([0.0005, 0.04, 0.02, 0.04])


def _panel(means: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    values = means + VOLS * make_rng(seed).standard_normal((n, 4))
    return pd.DataFrame(values, columns=COLUMNS, index=pd.RangeIndex(n))


def _two_regime(gold_high: float, n: int = 1600, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    low = _panel(np.array([0.003, 0.009, 0.004, 0.001]), n // 2, seed)
    high = _panel(np.array([0.003, 0.009, 0.004, gold_high]), n // 2, seed + 1)
    panel = pd.concat([low, high], ignore_index=True)
    elevated = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    probs = pd.DataFrame({"low": 1 - elevated, "elevated": elevated, "all": 1.0})
    return panel, probs


def test_pool_shape_and_centering() -> None:
    panel, probs = _two_regime(0.012)
    pool = bootstrap_moment_pool(panel, probs, 60, 6.0, make_rng(1))
    assert pool.labels == ("low", "elevated", "all")
    assert pool.log_mean.shape == (60, 3, 4)
    assert pool.log_cov.shape == (60, 3, 4, 4)
    point = regime_moments(panel, probs)
    np.testing.assert_allclose(pool.log_mean.mean(axis=0), point.log_mean, atol=0.002)


def test_true_optimum_inside_resampled_interval() -> None:
    true_mean = np.array([0.003, 0.009, 0.004, 0.005])
    panel = _panel(true_mean, 2000, seed=3)
    probs = pd.DataFrame({"low": 1.0, "all": 1.0}, index=panel.index)
    pool = bootstrap_moment_pool(panel, probs, 200, 6.0, make_rng(4))
    transitions = np.ones((200, 1, 1))
    result = resampled_allocations(pool, ["low"], np.array([1.0]), transitions, 12, ASSETS)
    mu, cov = simple_excess_moments(true_mean, np.diag(VOLS**2), COLUMNS, ASSETS)
    truth = max_sharpe_weights(mu, cov)
    summary = result.summary(level=0.98).loc["low"]
    for asset, w in zip(ASSETS, truth, strict=True):
        assert summary.loc[asset, "lower"] - 1e-6 <= w <= summary.loc[asset, "upper"] + 1e-6


def test_horizon_equals_regime_when_regime_is_absorbing() -> None:
    panel, probs = _two_regime(0.012)
    pool = bootstrap_moment_pool(panel, probs, 20, 6.0, make_rng(5))
    transitions = np.broadcast_to(np.eye(2), (20, 2, 2)).copy()
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.0, 1.0]), transitions, 60, ASSETS
    )
    q = list(result.questions)
    assert q == ["low", "elevated", "static", "horizon"]
    np.testing.assert_allclose(
        result.weights[:, q.index("horizon")], result.weights[:, q.index("elevated")], atol=1e-5
    )


def _zero_excess_panel(n: int, seed: int) -> pd.DataFrame:
    """Sample moments imply exactly zero simple excess return for every asset."""
    noise = VOLS * make_rng(seed).standard_normal((n, 4))
    noise -= noise.mean(axis=0)
    var = noise.var(axis=0)
    # exp(m_i + var_i/2) == exp(m_cash + var_cash/2)  =>  zero lognormal excess mean
    means = 0.003 + var[0] / 2 - var / 2
    return pd.DataFrame(noise + means, columns=COLUMNS, index=pd.RangeIndex(n))


def test_infeasible_resamples_are_nan_and_counted() -> None:
    # Resampled excess means scatter around zero, so some resamples have no positive asset.
    panel = _zero_excess_panel(300, seed=6)
    probs = pd.DataFrame({"low": 1.0, "all": 1.0}, index=panel.index)
    pool = bootstrap_moment_pool(panel, probs, 60, 6.0, make_rng(7))
    result = resampled_allocations(pool, ["low"], np.array([1.0]), np.ones((60, 1, 1)), 12, ASSETS)
    share = result.summary().loc[("low", "equity"), "feasible_share"]
    assert 0.0 < share < 1.0
    assert np.isnan(result.weights[:, 0]).any()


def test_regime_difference_detects_real_difference() -> None:
    panel, probs = _two_regime(gold_high=0.015)
    pool = bootstrap_moment_pool(panel, probs, 100, 6.0, make_rng(8))
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.5, 0.5]), np.broadcast_to(np.eye(2), (100, 2, 2)), 12, ASSETS
    )
    diff = regime_difference(result, high="elevated", low="low")
    assert list(diff.columns) == ["mean_diff", "lower", "upper", "n_used", "regime_dependent"]
    assert bool(diff.loc["gold", "regime_dependent"])
    assert diff.loc["gold", "lower"] > 0


def test_regime_difference_small_when_regimes_identical() -> None:
    panel, probs = _two_regime(gold_high=0.001)
    pool = bootstrap_moment_pool(panel, probs, 100, 6.0, make_rng(9))
    result = resampled_allocations(
        pool, ["low", "elevated"], np.array([0.5, 0.5]), np.broadcast_to(np.eye(2), (100, 2, 2)), 12, ASSETS
    )
    diff = regime_difference(result, high="elevated", low="low")
    assert (diff["mean_diff"].abs() < 0.2).all()


def test_thin_resamples_counted_then_fatal() -> None:
    panel = _panel(np.array([0.003, 0.009, 0.004, 0.005]), 400, seed=10)
    elevated = np.zeros(400)
    elevated[:14] = 1.0  # 14 effective months: resamples often fall below 3 x 4 = 12
    probs = pd.DataFrame({"low": 1 - elevated, "elevated": elevated}, index=panel.index)
    with pytest.raises(ThinRegimeError, match="resamples"):
        bootstrap_moment_pool(panel, probs, 50, 20.0, make_rng(11))


def test_summary_layout() -> None:
    weights = np.array([[[0.6, 0.4]], [[0.4, 0.6]], [[np.nan, np.nan]]])
    summary = ResampledAllocations(("low",), ("equity", "bond"), weights).summary()
    assert summary.loc[("low", "equity"), "mean"] == pytest.approx(0.5)
    assert summary.loc[("low", "equity"), "feasible_share"] == pytest.approx(2 / 3)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_resampled.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.optimize.resampled`).

- [ ] **Step 3: Implement**

`src/inflation_regime/optimize/resampled.py`:
```python
"""Resampled (bootstrap) optimization: allocation uncertainty and the regime-difference test.

Each resample re-estimates regime moments from block-bootstrapped (month, regime-probability)
pairs; regime-model uncertainty enters through transition matrices drawn separately.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inflation_regime.optimize.mixture import mixture_moments
from inflation_regime.optimize.tangency import InfeasibleTangencyError, max_sharpe_weights
from inflation_regime.regimes.moments import ThinRegimeError, regime_moments, simple_excess_moments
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_resampled.py -q`
Expected: all passed. If `test_thin_resamples_counted_then_fatal` does not raise, print `pool.n_failed` and confirm the failure mechanism before changing the fixture — the test must exercise a pool where more than 10% of resamples are thin.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/optimize/resampled.py tests/test_resampled.py
git commit -m "feat: add resampled optimization and regime-difference test" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Portfolio paths and risk metrics

**Files:**
- Create: `src/inflation_regime/optimize/risk.py`, `tests/test_risk.py`

**Interfaces:**
- Produces:
  - `portfolio_returns(log_returns: np.ndarray (n, H, d), columns: Sequence[str], weights: Mapping[str, float], rebalance: str = "monthly") -> np.ndarray (n, H)` — simple nominal returns; `"annual"` lets holdings drift and resets them every 12 months; `ValueError` if weights do not sum to 1.
  - `wealth(returns: np.ndarray) -> np.ndarray` (cumulative product of `1 + r`)
  - `deflate(nominal_wealth: np.ndarray, log_inflation: np.ndarray) -> np.ndarray`
  - `max_drawdown(wealth: np.ndarray) -> np.ndarray` (per path, starting wealth 1 included)
  - `cvar(x: np.ndarray, alpha: float = 0.05) -> float` (mean of the worst `ceil(alpha·n)` outcomes)
  - `RISK_METRICS = ("ann_return_median", "ann_real_return_median", "ann_volatility", "sharpe", "cvar95_real_horizon_return", "max_drawdown_median", "max_drawdown_p95", "prob_real_loss")`
  - `risk_metrics(log_returns, columns, weights, rebalance="monthly", alpha=0.05) -> dict[str, float]` (keys `RISK_METRICS`; volatility/Sharpe pooled over all path-months, population std, annualized ×√12 / ×12; drawdowns on real wealth)
  - `fan_chart(real_wealth: np.ndarray (n, H), quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame` (index `month` 1..H, columns `q05`, `q25`, `q50`, `q75`, `q95`)

- [ ] **Step 1: Write the failing tests**

`tests/test_risk.py`:
```python
import numpy as np
import pytest

from inflation_regime.optimize.risk import (
    RISK_METRICS,
    cvar,
    deflate,
    fan_chart,
    max_drawdown,
    portfolio_returns,
    risk_metrics,
    wealth,
)

COLUMNS = ["inflation", "cash", "a", "b"]


def _constant(n: int, horizon: int, monthly_simple: dict[str, float]) -> np.ndarray:
    values = np.array([np.log1p(monthly_simple.get(c, 0.0)) for c in COLUMNS])
    return np.broadcast_to(values, (n, horizon, len(COLUMNS))).copy()


def test_monthly_rebalance() -> None:
    x = _constant(1, 3, {"a": 0.10, "b": 0.0})
    np.testing.assert_allclose(portfolio_returns(x, COLUMNS, {"a": 0.5, "b": 0.5}), 0.05)


def test_annual_rebalance_drifts_then_resets() -> None:
    x = _constant(1, 13, {"a": 0.10, "b": 0.0})
    r = portfolio_returns(x, COLUMNS, {"a": 0.5, "b": 0.5}, rebalance="annual")[0]
    assert r[0] == pytest.approx(0.05)
    assert r[1] == pytest.approx((0.55 * 1.1 + 0.5) / 1.05 - 1)
    assert r[12] == pytest.approx(0.05)  # reset to target weights after 12 months


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum"):
        portfolio_returns(_constant(1, 2, {}), COLUMNS, {"a": 0.5, "b": 0.4})


def test_wealth_and_deflation() -> None:
    w = wealth(np.full((1, 3), 0.01))
    np.testing.assert_allclose(w, [[1.01, 1.01**2, 1.01**3]])
    real = deflate(np.ones((1, 3)), np.full((1, 3), 0.01))
    np.testing.assert_allclose(real, [[np.exp(-0.01), np.exp(-0.02), np.exp(-0.03)]])


def test_max_drawdown() -> None:
    paths = np.array([[1.1, 0.88, 0.99, 1.2], [0.9, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(max_drawdown(paths), [0.2, 0.1])


def test_cvar() -> None:
    assert cvar(np.arange(1.0, 101.0), 0.05) == pytest.approx(3.0)
    assert cvar(np.array([5.0, -1.0]), 0.05) == pytest.approx(-1.0)


def test_risk_metrics_on_constant_paths() -> None:
    x = _constant(10, 24, {"inflation": 0.002, "cash": 0.005, "a": 0.01})
    m = risk_metrics(x, COLUMNS, {"a": 1.0})
    assert set(m) == set(RISK_METRICS)
    assert m["ann_return_median"] == pytest.approx(1.01**12 - 1)
    assert m["ann_real_return_median"] == pytest.approx((1.01 / 1.002) ** 12 - 1)
    assert m["prob_real_loss"] == 0.0
    assert m["max_drawdown_median"] == pytest.approx(0.0)


def test_sharpe_formula() -> None:
    x = np.zeros((2, 1, 4))
    x[0, 0, 2], x[1, 0, 2] = np.log1p(0.01), np.log1p(0.03)
    m = risk_metrics(x, COLUMNS, {"a": 1.0})
    assert m["sharpe"] == pytest.approx(0.02 * 12 / (0.01 * np.sqrt(12)))


def test_fan_chart() -> None:
    real = np.vstack([np.full(3, v) for v in np.linspace(0.5, 1.5, 101)])
    chart = fan_chart(real)
    assert list(chart.columns) == ["q05", "q25", "q50", "q75", "q95"]
    assert list(chart.index) == [1, 2, 3]
    assert chart.loc[1, "q50"] == pytest.approx(1.0)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_risk.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.optimize.risk`).

- [ ] **Step 3: Implement**

`src/inflation_regime/optimize/risk.py`:
```python
"""Portfolio paths from simulated log returns, and real-terms risk metrics."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

RISK_METRICS = (
    "ann_return_median",
    "ann_real_return_median",
    "ann_volatility",
    "sharpe",
    "cvar95_real_horizon_return",
    "max_drawdown_median",
    "max_drawdown_p95",
    "prob_real_loss",
)


def portfolio_returns(
    log_returns: np.ndarray,
    columns: Sequence[str],
    weights: Mapping[str, float],
    rebalance: str = "monthly",
) -> np.ndarray:
    w = np.array(list(weights.values()), dtype=float)
    if abs(w.sum() - 1.0) > 1e-8:
        raise ValueError(f"portfolio weights must sum to 1, got {w.sum():.6f}")
    cols = list(columns)
    simple = np.expm1(log_returns[..., [cols.index(a) for a in weights]])
    if rebalance == "monthly":
        return np.asarray(simple @ w)
    if rebalance != "annual":
        raise ValueError(f"unknown rebalance rule {rebalance!r}")
    n_paths, horizon, n_assets = simple.shape
    out = np.empty((n_paths, horizon))
    holdings = np.empty((n_paths, n_assets))
    for h in range(horizon):
        if h % 12 == 0:
            holdings[:] = w
        start_value = holdings.sum(axis=1)
        holdings = holdings * (1.0 + simple[:, h])
        out[:, h] = holdings.sum(axis=1) / start_value - 1.0
    return out


def wealth(returns: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + returns, axis=1)


def deflate(nominal_wealth: np.ndarray, log_inflation: np.ndarray) -> np.ndarray:
    return np.asarray(nominal_wealth / np.exp(np.cumsum(log_inflation, axis=1)))


def max_drawdown(wealth_paths: np.ndarray) -> np.ndarray:
    with_start = np.hstack([np.ones((wealth_paths.shape[0], 1)), wealth_paths])
    peaks = np.maximum.accumulate(with_start, axis=1)
    return np.asarray((1.0 - with_start / peaks).max(axis=1))


def cvar(x: np.ndarray, alpha: float = 0.05) -> float:
    ordered = np.sort(np.asarray(x, dtype=float))
    k = max(1, math.ceil(alpha * len(ordered)))
    return float(ordered[:k].mean())


def risk_metrics(
    log_returns: np.ndarray,
    columns: Sequence[str],
    weights: Mapping[str, float],
    rebalance: str = "monthly",
    alpha: float = 0.05,
) -> dict[str, float]:
    cols = list(columns)
    returns = portfolio_returns(log_returns, cols, weights, rebalance)
    excess = returns - np.expm1(log_returns[..., cols.index("cash")])
    nominal = wealth(returns)
    real = deflate(nominal, log_returns[..., cols.index("inflation")])
    years = returns.shape[1] / 12.0
    drawdowns = max_drawdown(real)
    return {
        "ann_return_median": float(np.median(nominal[:, -1]) ** (1 / years) - 1),
        "ann_real_return_median": float(np.median(real[:, -1]) ** (1 / years) - 1),
        "ann_volatility": float(returns.std() * np.sqrt(12)),
        "sharpe": float(excess.mean() * 12 / (excess.std() * np.sqrt(12))),
        "cvar95_real_horizon_return": cvar(real[:, -1] - 1.0, alpha),
        "max_drawdown_median": float(np.median(drawdowns)),
        "max_drawdown_p95": float(np.quantile(drawdowns, 0.95)),
        "prob_real_loss": float(np.mean(real[:, -1] < 1.0)),
    }


def fan_chart(
    real_wealth: np.ndarray, quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)
) -> pd.DataFrame:
    values = np.quantile(real_wealth, quantiles, axis=0).T
    columns = [f"q{round(q * 100):02d}" for q in quantiles]
    index = pd.RangeIndex(1, real_wealth.shape[1] + 1, name="month")
    return pd.DataFrame(values, index=index, columns=columns)
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_risk.py -q`
Expected: all passed.

- [ ] **Step 5: Lint/type-check and commit**

```bash
set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy
git add src/inflation_regime/optimize/risk.py tests/test_risk.py
git commit -m "feat: add portfolio paths and real-terms risk metrics" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Horizon analysis orchestration, `simulate` command, real run

**Files:**
- Create: `src/inflation_regime/stress.py`, `tests/test_stress.py`
- Modify: `src/inflation_regime/cli.py`, `README.md`

**Interfaces:**
- Consumes: everything above; Plan 1 `CoreResults` (+ Task 1 `variant_fits`), `RISKY_ASSETS`, `WRITTEN_COLUMN_NAMES`, `regime_moments`, `unconditional_moments`, `simple_excess_moments`, `VARIANT_SPECS`.
- Produces (`inflation_regime.stress`):
  - `BENCHMARKS = {"60_40": {"equity": 0.6, "bond": 0.4}, "equal_weight": {a: 0.25 for a in RISKY_ASSETS}}`
  - `ENGINES = ("parametric", "bootstrap")`; `SCENARIOS = ("model", "all_low", "all_elevated", "switch")`; `REPLAY = "replay_1970s"` (bootstrap engine only)
  - `@dataclass(frozen=True) HorizonResults(point_allocations, resampled_summary, regime_difference, stress_metrics, fan_charts, uncertainty, degrees_of_freedom)` — all `pd.DataFrame`:
    - `point_allocations`: MultiIndex `(model, question)`, columns `[*RISKY_ASSETS, "status"]`; questions `low, elevated, static, horizon`
    - `resampled_summary`: MultiIndex `(model, question, asset)`, columns `mean, lower, upper, feasible_share`
    - `regime_difference`: MultiIndex `(model, asset)`, columns `mean_diff, lower, upper, n_used, regime_dependent`
    - `stress_metrics`: MultiIndex `(model, engine, scenario, portfolio)`, columns `RISK_METRICS`
    - `fan_charts`: MultiIndex `(model, engine, portfolio, month)`, columns `q05..q95` (scenario `model` only)
    - `uncertainty`: MultiIndex `(model, setting)` with settings `with_parameter_uncertainty`, `shocks_only`; columns `portfolio, p05, p50, p95, interval_width` (terminal real wealth)
    - `degrees_of_freedom`: index `model`, column `df`
  - `run_horizon_analysis(core: CoreResults, cfg: Config) -> HorizonResults`
  - `write_horizon_outputs(results: HorizonResults, out_dir: Path) -> list[Path]` — `horizon_allocations.csv`, `resampled_allocations.csv`, `regime_difference.csv`, `stress_metrics.csv`, `fan_charts.csv`, `uncertainty_decomposition.csv`, `student_t_df.csv`
  - CLI `simulate(config: Path)`.

RNG keys: `make_rng(cfg.seed, model_key, purpose, ...)` with `model_key = list(VARIANT_SPECS).index(model)` and purposes `0` pool, `1` transitions, `2` path assignment, `3` regime paths, `4` engines (`+ scenario index, engine index`), `5` shocks-only run.

- [ ] **Step 1: Write the failing tests**

`tests/test_stress.py`:
```python
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from inflation_regime.cli import app
from inflation_regime.optimize.risk import RISK_METRICS
from inflation_regime.pipeline import run_core
from inflation_regime.stress import (
    BENCHMARKS,
    ENGINES,
    REPLAY,
    SCENARIOS,
    HorizonResults,
    run_horizon_analysis,
    write_horizon_outputs,
)
from tests.builders import (
    make_config,
    make_raw_sources,
    make_synthetic_panel,
    write_config_yaml,
    write_raw_snapshot,
)

SMALL = {
    "n_paths": 300,
    "horizon_months": 24,
    "n_resamples": 20,
    "switch_month": 6,
    "replay_start": "1975-01",
    "replay_end": "1980-12",
}


def _analysis(tmp: Path, simulation: dict) -> HorizonResults:
    cfg = make_config(tmp / "raw", tmp / "out", simulation=simulation)
    core = run_core(make_synthetic_panel(480, seed=7), cfg)
    return run_horizon_analysis(core, cfg)


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> HorizonResults:
    return _analysis(tmp_path_factory.mktemp("stress"), SMALL)


def test_point_allocations(results: HorizonResults) -> None:
    alloc = results.point_allocations
    assert set(alloc.index.get_level_values("model")) == {"full", "mean_only"}
    assert list(alloc.loc["full"].index) == ["low", "elevated", "static", "horizon"]
    weights = alloc.loc["full", ["equity", "bond", "gold", "commodity"]].to_numpy(dtype=float)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)


def test_stress_metrics_cover_every_combination(results: HorizonResults) -> None:
    metrics = results.stress_metrics
    assert list(metrics.columns) == list(RISK_METRICS)
    assert metrics.index.names == ["model", "engine", "scenario", "portfolio"]
    combos = set(metrics.index.droplevel("portfolio"))
    for model in ("full", "mean_only"):
        for engine in ENGINES:
            for scenario in SCENARIOS:
                assert (model, engine, scenario) in combos
        assert (model, "bootstrap", REPLAY) in combos
        assert (model, "parametric", REPLAY) not in combos
    portfolios = set(metrics.index.get_level_values("portfolio"))
    assert set(BENCHMARKS) <= portfolios
    assert {"low", "elevated", "static", "horizon"} <= portfolios


def test_regime_portfolios_win_in_their_own_regime(results: HorizonResults) -> None:
    sharpe = results.stress_metrics["sharpe"]
    for engine in ENGINES:
        hi = sharpe.loc[("full", engine, "all_elevated")]
        lo = sharpe.loc[("full", engine, "all_low")]
        assert hi["elevated"] > hi["low"]
        assert lo["low"] > lo["elevated"]


def test_regime_difference_and_resampled_summary(results: HorizonResults) -> None:
    diff = results.regime_difference
    assert diff.index.names == ["model", "asset"]
    assert bool(diff.loc[("full", "gold"), "regime_dependent"])
    summary = results.resampled_summary
    assert summary.index.names == ["model", "question", "asset"]
    assert (summary["feasible_share"] <= 1.0).all()


def test_parameter_uncertainty_widens_outcomes(results: HorizonResults) -> None:
    u = results.uncertainty
    for model in ("full", "mean_only"):
        width = u.loc[model, "interval_width"]
        assert width["with_parameter_uncertainty"] > width["shocks_only"]


def test_fan_charts_and_df(results: HorizonResults) -> None:
    assert results.fan_charts.index.names == ["model", "engine", "portfolio", "month"]
    assert list(results.fan_charts.columns) == ["q05", "q25", "q50", "q75", "q95"]
    assert (results.degrees_of_freedom["df"] > 2).all()


def test_reproducible(tmp_path: Path) -> None:
    tiny = {**SMALL, "n_paths": 100, "n_resamples": 10, "horizon_months": 12}
    a = _analysis(tmp_path / "a", tiny)
    b = _analysis(tmp_path / "b", tiny)
    pd.testing.assert_frame_equal(a.stress_metrics, b.stress_metrics)
    pd.testing.assert_frame_equal(a.resampled_summary, b.resampled_summary)


def test_without_parameter_uncertainty(tmp_path: Path) -> None:
    out = _analysis(tmp_path, {**SMALL, "n_paths": 100, "parameter_uncertainty": False})
    assert list(out.uncertainty.index.get_level_values("setting").unique()) == ["shocks_only"]


def test_write_outputs_label_proxy(results: HorizonResults, tmp_path: Path) -> None:
    paths = write_horizon_outputs(results, tmp_path)
    assert {p.name for p in paths} == {
        "horizon_allocations.csv",
        "resampled_allocations.csv",
        "regime_difference.csv",
        "stress_metrics.csv",
        "fan_charts.csv",
        "uncertainty_decomposition.csv",
        "student_t_df.csv",
    }
    for p in paths:
        text = p.read_text()
        assert "commodity_spot_proxy" in text or "commodity" not in text
        assert ",commodity," not in text and ",commodity\n" not in text


def test_cli_simulate(tmp_path: Path) -> None:
    cfg = make_config(tmp_path / "raw", tmp_path / "out", simulation={**SMALL, "n_paths": 100})
    write_raw_snapshot(cfg.data.raw_dir, make_raw_sources())
    path = write_config_yaml(cfg, tmp_path / "config.yaml")
    result = CliRunner().invoke(app, ["simulate", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "stress_metrics.csv").exists()
    assert "horizon" in result.output
```

Note: `make_raw_sources()` covers 1973-01..1990-12, so `SMALL`'s replay window (1975–1980) lies inside it.

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_stress.py -q`
Expected: FAIL (`ModuleNotFoundError: inflation_regime.stress`).

- [ ] **Step 3: Implement `stress.py`**

`src/inflation_regime/stress.py`:
```python
"""5-year horizon analysis per regime model: allocations, resampling, simulation, stress tests."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_regime.config import Config
from inflation_regime.data.panel import RISKY_ASSETS
from inflation_regime.optimize.mixture import mixture_moments
from inflation_regime.optimize.resampled import (
    bootstrap_moment_pool,
    regime_difference,
    resampled_allocations,
    weights_or_nan,
)
from inflation_regime.optimize.risk import RISK_METRICS, deflate, fan_chart, portfolio_returns
from inflation_regime.optimize.risk import risk_metrics, wealth
from inflation_regime.pipeline import INFEASIBLE_STATUS, WRITTEN_COLUMN_NAMES, CoreResults
from inflation_regime.regimes.markov import RegimeFit
from inflation_regime.regimes.moments import (
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
)
from inflation_regime.regimes.variants import VARIANT_SPECS
from inflation_regime.rng import make_rng
from inflation_regime.simulate.historical import (
    hard_labels,
    simulate_regime_bootstrap,
    window_labels,
)
from inflation_regime.simulate.regime_paths import (
    constant_regime_paths,
    draw_transition_matrices,
    simulate_regime_paths,
    switch_regime_paths,
)
from inflation_regime.simulate.student_t import fit_pooled_df, simulate_student_t

BENCHMARKS: dict[str, dict[str, float]] = {
    "60_40": {"equity": 0.6, "bond": 0.4},
    "equal_weight": {a: 1.0 / len(RISKY_ASSETS) for a in RISKY_ASSETS},
}
ENGINES = ("parametric", "bootstrap")
SCENARIOS = ("model", "all_low", "all_elevated", "switch")
REPLAY = "replay_1970s"
QUESTIONS = ("static", "horizon")
_POOL, _TRANSITIONS, _ASSIGN, _PATHS, _ENGINE, _SHOCKS_ONLY = range(6)


@dataclass(frozen=True)
class HorizonResults:
    point_allocations: pd.DataFrame
    resampled_summary: pd.DataFrame
    regime_difference: pd.DataFrame
    stress_metrics: pd.DataFrame
    fan_charts: pd.DataFrame
    uncertainty: pd.DataFrame
    degrees_of_freedom: pd.DataFrame


def _point_weights(
    panel: pd.DataFrame, fit: RegimeFit, horizon: int
) -> dict[str, np.ndarray]:
    moments = regime_moments(panel, fit.smoothed)
    simple = [
        simple_excess_moments(*moments.for_regime(label), moments.columns, RISKY_ASSETS)
        for label in fit.labels
    ]
    weights = {label: weights_or_nan(*simple[i]) for i, label in enumerate(fit.labels)}
    static = unconditional_moments(panel)
    weights["static"] = weights_or_nan(
        *simple_excess_moments(*static.for_regime("all"), static.columns, RISKY_ASSETS)
    )
    mu, cov = mixture_moments(
        fit.current_probabilities(),
        fit.transition,
        np.array([s[0] for s in simple]),
        np.array([s[1] for s in simple]),
        horizon,
    )
    weights["horizon"] = weights_or_nan(mu, cov)
    return weights


Row = dict[str, float | str]


def _allocation_rows(model: str, weights: dict[str, np.ndarray]) -> dict[tuple[str, str], Row]:
    rows: dict[tuple[str, str], Row] = {}
    for question, w in weights.items():
        status = INFEASIBLE_STATUS if np.isnan(w).any() else "optimal"
        rows[(model, question)] = {**dict(zip(RISKY_ASSETS, w.tolist(), strict=True)), "status": status}
    return rows


def _portfolios(weights: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    feasible = {
        name: dict(zip(RISKY_ASSETS, w.tolist(), strict=True))
        for name, w in weights.items()
        if not np.isnan(w).any()
    }
    return {**feasible, **BENCHMARKS}


def _terminal_real_wealth(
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


def run_horizon_analysis(core: CoreResults, cfg: Config) -> HorizonResults:
    sim = cfg.simulation
    panel = core.panel
    columns = [str(c) for c in panel.columns]
    history = panel.to_numpy(dtype=float)
    horizon, n_paths = sim.horizon_months, sim.n_paths
    allocation_rows: dict[tuple[str, str], Row] = {}
    summaries: list[pd.DataFrame] = []
    differences: list[pd.DataFrame] = []
    metric_rows: dict[tuple[str, str, str, str], dict[str, float]] = {}
    fans: list[pd.DataFrame] = []
    uncertainty_rows: dict[tuple[str, str], Row] = {}
    dfs: dict[str, float] = {}

    for model in sim.regime_models:
        key = list(VARIANT_SPECS).index(model)
        fit = core.variant_fits[model]
        k = len(fit.labels)
        start = fit.current_probabilities()

        point = _point_weights(panel, fit, horizon)
        allocation_rows.update(_allocation_rows(model, point))

        probs = fit.smoothed.assign(all=1.0)
        pool = bootstrap_moment_pool(
            panel, probs, sim.n_resamples, sim.block_length, make_rng(cfg.seed, key, _POOL)
        )
        m = pool.log_mean.shape[0]
        if sim.parameter_uncertainty:
            transitions = draw_transition_matrices(fit, m, make_rng(cfg.seed, key, _TRANSITIONS))
        else:
            transitions = np.broadcast_to(fit.transition, (m, k, k)).copy()
        resampled = resampled_allocations(pool, fit.labels, start, transitions, horizon, RISKY_ASSETS)
        summaries.append(pd.concat({model: resampled.summary()}, names=["model"]))
        diff = regime_difference(resampled, high=fit.labels[-1], low=fit.labels[0])
        differences.append(pd.concat({model: diff}, names=["model", "asset"]))

        moments = regime_moments(panel, fit.smoothed)
        df = fit_pooled_df(
            history, fit.smoothed.to_numpy(dtype=float), moments.log_mean, moments.log_cov
        )
        dfs[model] = df

        assign = make_rng(cfg.seed, key, _ASSIGN)
        if sim.parameter_uncertainty:
            sim_mean, sim_cov = pool.log_mean[:, :k], pool.log_cov[:, :k]
            pool_index: np.ndarray | None = assign.integers(m, size=n_paths)
            path_transitions = transitions[assign.integers(m, size=n_paths)]
        else:
            sim_mean, sim_cov = moments.log_mean[None], moments.log_cov[None]
            pool_index, path_transitions = None, fit.transition
        scenarios = {
            "model": simulate_regime_paths(
                start, path_transitions, n_paths, horizon, make_rng(cfg.seed, key, _PATHS)
            ),
            "all_low": constant_regime_paths(n_paths, horizon, 0),
            "all_elevated": constant_regime_paths(n_paths, horizon, k - 1),
            "switch": switch_regime_paths(n_paths, horizon, 0, k - 1, sim.switch_month),
        }
        labels = hard_labels(fit.smoothed)
        portfolios = _portfolios(point)
        for si, (scenario, paths) in enumerate(scenarios.items()):
            for ei, engine in enumerate(ENGINES):
                rng = make_rng(cfg.seed, key, _ENGINE, si, ei)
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
                        real = deflate(
                            wealth(portfolio_returns(sims, columns, weights, sim.rebalance)),
                            sims[..., columns.index("inflation")],
                        )
                        chart = fan_chart(real)
                        chart.index = pd.MultiIndex.from_product(
                            [[model], [engine], [name], chart.index],
                            names=["model", "engine", "portfolio", "month"],
                        )
                        fans.append(chart)
        replay_labels = window_labels(pd.DatetimeIndex(panel.index), sim.replay_start, sim.replay_end)
        replay_rng = make_rng(cfg.seed, key, _ENGINE, len(SCENARIOS), 1)
        replay = simulate_regime_bootstrap(
            history, replay_labels, constant_regime_paths(n_paths, horizon, 0),
            sim.block_length, replay_rng,
        )
        for name, weights in portfolios.items():
            metric_rows[(model, "bootstrap", REPLAY, name)] = risk_metrics(
                replay, columns, weights, sim.rebalance
            )

        focus = "horizon" if "horizon" in portfolios else "static"
        if sim.parameter_uncertainty:
            # The main model/parametric run already carries parameter uncertainty.
            uncertainty_rows[(model, "with_parameter_uncertainty")] = _quantile_row(
                focus,
                _terminal_real_wealth(
                    model_parametric, columns, portfolios[focus], sim.rebalance
                )[:, -1],
            )
        shock_rng = make_rng(cfg.seed, key, _SHOCKS_ONLY)
        point_paths = simulate_regime_paths(start, fit.transition, n_paths, horizon, shock_rng)
        shocks_only = simulate_student_t(
            point_paths, moments.log_mean[None], moments.log_cov[None], df, shock_rng
        )
        uncertainty_rows[(model, "shocks_only")] = _quantile_row(
            focus, _terminal_real_wealth(shocks_only, columns, portfolios[focus], sim.rebalance)[:, -1]
        )

    point_allocations = pd.DataFrame.from_dict(allocation_rows, orient="index")
    point_allocations.index = pd.MultiIndex.from_tuples(
        point_allocations.index, names=["model", "question"]
    )
    stress_metrics = pd.DataFrame.from_dict(metric_rows, orient="index")[list(RISK_METRICS)]
    stress_metrics.index = pd.MultiIndex.from_tuples(
        stress_metrics.index, names=["model", "engine", "scenario", "portfolio"]
    )
    uncertainty = pd.DataFrame.from_dict(uncertainty_rows, orient="index")
    uncertainty.index = pd.MultiIndex.from_tuples(uncertainty.index, names=["model", "setting"])
    return HorizonResults(
        point_allocations=point_allocations[[*RISKY_ASSETS, "status"]],
        resampled_summary=pd.concat(summaries),
        regime_difference=pd.concat(differences),
        stress_metrics=stress_metrics,
        fan_charts=pd.concat(fans),
        uncertainty=uncertainty,
        degrees_of_freedom=pd.DataFrame({"df": dfs}).rename_axis("model"),
    )


def _label_proxy(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=WRITTEN_COLUMN_NAMES, index=WRITTEN_COLUMN_NAMES)


def write_horizon_outputs(results: HorizonResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "horizon_allocations.csv": results.point_allocations,
        "resampled_allocations.csv": results.resampled_summary,
        "regime_difference.csv": results.regime_difference,
        "stress_metrics.csv": results.stress_metrics,
        "fan_charts.csv": results.fan_charts,
        "uncertainty_decomposition.csv": results.uncertainty,
        "student_t_df.csv": results.degrees_of_freedom,
    }
    paths = []
    for name, table in tables.items():
        path = out_dir / name
        _label_proxy(table).to_csv(path)
        paths.append(path)
    return paths
```

Note on the uncertainty decomposition: `with_parameter_uncertainty` is the main `model`/`parametric` simulation (kept as `model_parametric` during the loop), so it matches that stress row; `shocks_only` simulates fresh regime paths and shocks from the point estimates and `fit.transition` with its own stream.

- [ ] **Step 4: Add the `simulate` command**

Append to `src/inflation_regime/cli.py` (add `from inflation_regime.stress import run_horizon_analysis, write_horizon_outputs` to the imports):
```python
@app.command()
def simulate(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Core run plus 5-year simulation, resampled allocations, and stress tests."""
    cfg = load_config(config)
    panel = build_panel(load_raw_sources(cfg.data), cfg.data.start)
    core = run_core(panel, cfg)
    write_core_outputs(core, cfg.output_dir)
    results = run_horizon_analysis(core, cfg)
    write_horizon_outputs(results, cfg.output_dir)
    pd.set_option("display.width", 160)
    typer.echo(f"sample: {panel.index[0]:%Y-%m} to {panel.index[-1]:%Y-%m} ({len(panel)} months)")
    typer.echo("point allocations (commodity = spot index proxy):")
    typer.echo(results.point_allocations.round(3).to_string())
    horizon = results.resampled_summary.xs("horizon", level="question")
    typer.echo("resampled horizon allocations (mean, 90% interval):")
    typer.echo(horizon.round(3).to_string())
    typer.echo("regime difference (elevated - low):")
    typer.echo(results.regime_difference.round(3).to_string())
    model_rows = results.stress_metrics.xs(("parametric", "model"), level=("engine", "scenario"))
    typer.echo("5-year stress metrics, model scenario, parametric engine:")
    typer.echo(model_rows.round(3).to_string())
```
and add `import pandas as pd` to the CLI imports.

- [ ] **Step 5: Run tests**

Run: `set -o pipefail; uv run pytest tests/test_stress.py -q 2>&1 | tail -3`
Expected: all passed.

- [ ] **Step 6: Full suite, lint, type-check**

Run: `set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q 2>&1 | tail -1`
Expected: all clean / all passed.

- [ ] **Step 7: Run on real data**

Run: `time uv run inflation-regime simulate`
Expected: completes in a few minutes; prints point allocations for `full` and `mean_only` (four questions each), resampled horizon intervals, the regime-difference table, and stress metrics. Sanity checks to record in the commit body (do not tune anything to make them pass):
- Under `all_elevated`, the `elevated` portfolio's real return beats `60_40`.
- The 90% interval for the full model's elevated gold weight — is 81% inside a wide interval?
- Which assets are `regime_dependent` for each model.
- `uncertainty_decomposition.csv`: how much wider the terminal-wealth interval is with parameter uncertainty.
- Student-t `df` per model (expect roughly 5–10 for monthly asset returns).

- [ ] **Step 8: README and commit**

In `README.md`, insert this line directly after the `uv run inflation-regime run ...` line of the Quickstart code block:
```bash
uv run inflation-regime simulate  # + 5-year Monte Carlo, resampled allocations, stress tests
```
Then:
```bash
git add src/inflation_regime/stress.py src/inflation_regime/cli.py tests/test_stress.py README.md
git commit -m "feat: add horizon analysis, stress tests, and simulate command" -m "<real-run findings from Step 7>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
