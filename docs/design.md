# Inflation Regime Forecasting & Portfolio Stress Testing — Design

**Written:** 2026-09-30 · **Updated:** 2026-12-02 to match the implementation
**Status:** Implemented. Where the build departed from the original design, the text below
describes what the code does and §12 lists the changes.

## 1. Purpose & audience

A rebuild (from scratch) of an academic project, upgraded to a rigorous, well-tested research framework.

- **Engineering:** a clean, reproducible codebase with a clear narrative, where every modeling choice is justified.
- **Methodology:** a write-up that would survive scrutiny, with robustness checks, out-of-sample evidence and honest limitations.

**Research question:** What is the Sharpe-optimal mix of US equities, Treasuries, gold, and commodities under low vs. elevated inflation regimes, and over a realistic 5-year horizon starting today — and are the differences statistically meaningful rather than estimation noise?

**Success criteria**
1. Every result is reproducible from a config file + frozen data snapshot with one command.
2. Each headline claim comes with an uncertainty estimate (confidence intervals on weights, significance tests on differences).
3. Results are shown to be robust (or explicitly not) across regime definitions and simulation engines.
4. Core statistical machinery is validated against known answers (synthetic recovery tests), and walk-forward code is mechanically proven free of look-ahead.
5. The write-up's numbers are generated from code, never hand-copied.

**Non-goals:** live trading, intraday/daily data, transaction-cost modeling, tax effects, a web UI.

## 2. Architecture

Python 3.12, managed with `uv`, `src/` layout. Each subpackage has one responsibility and is testable in isolation.

```
src/inflation_regime/
  config.py      # typed config (pydantic) loaded from YAML; all seeds, dates, sizes
  cli.py         # `inflation-regime fetch|build|run|simulate|forecast|backtest|robustness|report|all`
  data/          # source fetchers, raw-snapshot cache + manifest, panel builder, validation
  regimes/       # Markov-switching model and variants, threshold definitions, regime-weighted moments
  forecast/      # ARIMA baseline, MS forecasts, walk-forward evaluation, DM test
  simulate/      # regime-path generator, parametric Student-t engine, block-bootstrap engine, historical replay
  optimize/      # max-Sharpe (convex), mixture moments, resampled optimization, risk metrics
  stress.py      # 5-year horizon analysis: allocations, resampling, simulation, stress scenarios
  backtest.py    # walk-forward strategy comparison + Sharpe-difference test (backtest_report.py renders it)
  robustness.py  # regime-definition × simulation-setting grid
  report/        # figures, tables, templated REPORT.md rendering, README summary block
configs/base.yaml
data/raw/        # cached downloads + manifest.json (committed)
outputs/         # generated figures/tables (gitignored)
docs/            # REPORT.md, BACKTEST.md, figures/ (rendered, committed)
tests/           # one test module per source module; synthetic-data builders, golden values in tests/golden/
```

**Key dependencies:** pandas, numpy, scipy, statsmodels (MarkovRegression/MarkovAutoregression, ARIMA), scikit-learn (Ledoit-Wolf), cvxpy, matplotlib, pydantic, jinja2, typer. Dev: pytest, pytest-cov, hypothesis, ruff, mypy.

**Data flow:** `fetch` → `data/raw/` snapshot → `build` → validated monthly panel → `run` (regimes + regime-conditional allocations) → `simulate` / `forecast` / `backtest` / `robustness` → `outputs/` → `report` → `docs/REPORT.md`, figures and the README summary. `all` runs every step after `build`.

## 3. Data layer

**Frequency:** monthly, month-end aligned. Daily series are sampled on the last trading day of the month, because monthly averages understate volatility and add spurious autocorrelation. **Sample:** from the first month in which all series are available, not earlier than 1973-01 (configurable), through the latest common month.

| Variable | Source | Construction |
|---|---|---|
| CPI-U (SA) | FRED `CPIAUCSL` (fredgraph CSV, no API key) | Inflation signal & deflator. Months BLS never published (October 2025) are listed in config and filled by geometric interpolation |
| US equities | Ken French Data Library, `F-F_Research_Data_Factors` (monthly) | Total market return = `Mkt-RF` + `RF` (value-weighted NYSE/AMEX/NASDAQ) |
| Cash / risk-free | Ken French `RF` (1-month T-bill return) | Used directly as monthly cash return |
| 10Y Treasury | FRED `DGS10` daily yields, last trading day of month | Constructed total return: buy a par bond at `y_{t-1}` (coupon = `y_{t-1}`), reprice at `y_t` with remaining maturity 10 − 1/12 years, semi-annual compounding; return = price change + one month of accrued coupon |
| Gold | GoldPrice.com daily history (LBMA fixes before 2015, Metals.dev closes after), last close of month | USD/oz price → monthly price return |
| Commodities (proxy) | World Bank Pink Sheet `Total Index` (column set in config) | Monthly-average spot index → monthly return. **Not an investable total return** (omits roll yield and collateral return) and still a monthly average, since no free month-end commodity index reaches back to 1973; labeled as a proxy throughout |

**Reproducibility & integrity**
- Raw downloads cached in `data/raw/` with `manifest.json` (source URL, fetch timestamp, SHA-256). Every step after `fetch` reads only the snapshot; refreshing it is a deliberate `fetch`. Source URLs live in config.
- Panel validation (fails loudly): no missing months within the sample, month-end alignment, plausibility bounds (|monthly return| ≤ 50%, monthly inflation within ±5%), monotone dates, and manifest hashes matching files.

**Return conventions**
- Models and simulation engines operate on monthly **log** returns (and log inflation); portfolio aggregation converts to **simple** returns.
- Sharpe ratios use returns in excess of `RF`. All outcome metrics are also reported in **real** (CPI-deflated) terms.

## 4. Regime and forecasting models

### 4.1 Primary regime model
- 2-state Markov-switching model (`statsmodels` `MarkovRegression`) on monthly annualized log CPI inflation, with **switching mean and switching variance**.
- Estimation: multiple random starts (≥ 20, configurable); keep the highest log-likelihood; warn if the top solutions disagree materially.
- Outputs: smoothed probabilities (historical labeling/moment estimation), filtered probabilities (real-time state; simulation starting point), transition matrix + expected durations.
- Regimes are ordered so state 1 = elevated (higher mean) for stable labeling.

### 4.2 Regime-conditional moments
- Probability-weighted estimation: each month contributes to regime *k*'s mean and covariance with weight equal to its smoothed probability of regime *k*.
- Covariance shrinkage: Ledoit-Wolf applied to the weighted (effective-sample) covariance.
- Variables: inflation, cash, equities, bonds, gold, commodities (jointly, so asset/inflation co-movement is preserved).
- Hard labels (P > 0.5) are used where a discrete state is needed: the bootstrap engine, historical replay, and regime diagnostics.

### 4.3 Alternative regime definitions (robustness)
- **Absolute:** YoY CPI > 4%; sensitivity sweep at 3%, 3.5%, 4%, 4.5%, 5%.
- **Relative ("elevated"):** YoY CPI > trailing *N*-year mean of YoY CPI + margin; *N* ∈ {5, 10, 20}, margin default 0 pp (sweep 0, 0.5, 1 pp).
- **Model variants:** 3-state MS (compared by AIC/BIC); MS with AR(1) dynamics (`MarkovAutoregression`).
- **What the regimes key on:** the primary model is compared with nested variants in which only the mean (`mean_only`) or only the variance (`variance_only`) switches. Information criteria say which restriction the data tolerate, and months elevated under the full model but not under `mean_only` are classified by volatility alone. `mean_only` is carried through simulation and the backtest as a second regime model.
- For threshold definitions, transition matrices are estimated from observed label transitions (count-based), so the same simulation pipeline applies.
- Sanity check reported: estimated elevated periods should include 1973–82 and 2021–23.

### 4.4 Forecast comparison
- **Baseline:** ARIMA on monthly inflation, order selected by AIC on the training window only (max p, q = 3).
- **Challenger:** MS model forecast (regime-probability-weighted mixture).
- **Walk-forward:** expanding window, monthly origins from 1990-01. Models are re-estimated every 12 months (configurable) on data up to the origin only; between re-fits ARIMA is re-applied and the MS model re-filtered with fixed parameters. Horizons 1, 12, 60 months.
- **Metrics:** RMSE, MAE; Diebold-Mariano test with HAC variance (accounts for overlapping multi-step errors); density forecast quality via log predictive score and PIT histograms at h = 12.
- The write-up reports the result whichever model wins; the 60-month horizon has few independent observations and is flagged as low-power.

## 5. Simulation

- **Size:** 10,000 paths × 60 months (configurable). All randomness flows from a single config seed via `numpy.random.Generator` spawning.
- **Regime paths:** initial state drawn from current filtered probabilities; subsequent states from the transition matrix.
- **Parameter uncertainty (default on):** each path draws its own transition matrix (MS models: from the asymptotic distribution of the estimates, rows projected back onto the simplex; threshold definitions: from a Dirichlet distribution on observed transition counts, uniform prior) and its own regime moments (from a pre-computed pool of block-bootstrap re-estimates). A run with it off quantifies estimation vs. shock uncertainty.
- **Engine 1 — parametric (primary):** per-regime multivariate Student-t on the joint log vector; location/scale from §4.2; a single degrees-of-freedom parameter pooled across regimes, estimated by maximum likelihood.
- **Engine 2 — stationary block bootstrap (robustness):** Politis-Romano stationary bootstrap of historical joint months, drawing only from months in the current simulated regime (hard labels); mean block length 6 months, sensitivity at 3 and 12.
- **Portfolio mechanics:** monthly rebalancing to target weights (annual as sensitivity); no transaction costs.

## 6. Optimization

- **Universe:** risky assets = equities, bonds, gold, commodities; cash (`RF`) is the risk-free rate.
- **Constraints:** long-only, fully invested in risky assets; optional per-asset cap (default none).
- **Solver:** max-Sharpe via the standard convex reformulation (minimize yᵀΣy s.t. (μ − r_f)ᵀy = 1, y ≥ 0; w = y / Σy), solved with `cvxpy`. Infeasible case (no asset with positive excess return) is detected and reported, not silently resolved.
- **Three questions:**
  1. **Regime-conditional:** tangency weights using regime *k*'s moments (simple monthly excess-return moments derived from the log-moment model).
  2. **Horizon-optimal:** tangency weights using analytic **mixture moments** over the 60-month horizon: with π_h = π₀Pʰ, pooled mean = avg_h Σ_k π_hk μ_k and pooled second moment = avg_h Σ_k π_hk (Σ_k + μ_k μ_kᵀ), minus the outer product of the mean.
  3. **Static:** tangency weights from unconditional full-sample moments.
- **Resampled optimization:** B = 500 block-bootstrap resamples of (month, regime-probability) pairs; for each, re-estimate the regime moments and re-solve all three questions. Report mean weights and 90% percentile intervals. The MS model is not re-fitted per resample, so the intervals reflect moment-estimation uncertainty conditional on the point fit's regime probabilities and are likely narrower than a full re-fit bootstrap would give; the write-up says so.
- **Regime-difference test:** bootstrap distribution of w_elevated − w_low per asset; an asset's allocation is called regime-dependent only if its 90% interval excludes zero. Multiple comparisons across 4 assets are acknowledged in the write-up.

## 7. Stress tests & risk metrics

**Scenarios** (each portfolio from §6 evaluated under each):
- Model-driven: regime paths from the fitted Markov chain (baseline).
- Forced: low for all 60 months; elevated for all 60 months; low → elevated switch at month 12.
- Historical replay (bootstrap engine only): 1970s-style, drawing only from 1973-01 to 1982-12.

**Metrics per portfolio × scenario:** annualized nominal and real return, volatility, Sharpe, 95% CVaR of 5-year real return, distribution of maximum drawdown (median and 95th percentile), probability of 5-year real loss, terminal real-wealth fan chart.

## 8. Walk-forward backtest

- Training from sample start; first decision 1990-01; annual decision dates.
- At each decision t: re-fit the regime model and moments on data through t − 1 month (CPI for a month is published the following month), nowcast today's regime one step forward, compute horizon-optimal weights, and hold for 12 months with monthly rebalancing. Corruption tests check that nothing published after t affects the decision.
- Fallbacks are recorded in the decision log: static weights if the horizon problem is infeasible or a regime is too thin to estimate, equal weight if static is infeasible too.
- Benchmarks: 60/40 equities/bonds, equal-weight across the 4 risky assets, static optimum (re-estimated on data ≤ t).
- Significance: bootstrap test of Sharpe-ratio differences (stationary bootstrap of paired monthly returns).
- Stated limitation: few regime switches out-of-sample → low statistical power.

## 9. Testing strategy

All tests run offline (`uv run pytest`) against synthetic data and small committed fixtures; live-download tests are marked `network` and skipped by default.

1. **Correctness against known answers**
   - Bond returns: unchanged yield → return ≈ y/12; +100 bp shock → ≈ −modified duration %; matches a direct cash-flow repricing.
   - CVaR, max drawdown, Sharpe, annualization on hand-computed series.
   - Optimizer matches closed-form tangency Σ⁻¹(μ − r_f) normalized when the solution is interior; correct corner solutions when long-only binds; infeasible case raises.
   - Mixture moments: analytic formula matches pooled moments of a large simulation within statistical tolerance.
2. **Statistical recovery tests** (fixed seeds; tolerances derived from theoretical standard errors)
   - MS model recovers known means, variances, transition probabilities from synthetic 2-regime data.
   - Engines reproduce input regime means/covariances; empirical transition frequencies match the input matrix; stationary-bootstrap mean block length matches its parameter.
   - Resampled optimizer is centered on the true optimum for data drawn from known moments.
3. **Integrity and property tests**
   - **Look-ahead guards:** corrupt all data after t; assert forecasts, filtered probabilities, and backtest weights at t are unchanged.
   - `hypothesis`: weights non-negative and sum to 1; Sharpe invariant to return scaling; regime probabilities sum to 1.
   - Data validation rejects malformed panels (gaps, misalignment, out-of-bounds values, hash mismatch).
   - **Golden test:** full pipeline on a small config with a fixed seed reproduces stored summary values.

**Tooling/CI:** ruff (lint + format), mypy (strict on `src/`), pytest with coverage; GitHub Actions on push/PR.

## 10. Outputs & write-up

- `outputs/`: tables (CSV) for every result.
- `docs/REPORT.md` rendered from a Jinja template by `inflation-regime report`, with figures in `docs/figures/` in light and dark variants; all numbers come from generated tables. `docs/BACKTEST.md` is rendered by `backtest`.
- `README.md`: a generated findings summary between markers, quickstart, data sources, and links to the report. (A headline chart is not yet included.)
- **Figures:** regime-probability timeline over CPI; regime-conditional return distributions; allocation bars with CIs per regime; 5-year real-wealth fan charts; stress-test table; ARIMA vs MS forecast comparison; robustness grid (allocations × regime definitions × engines).
- **Report sections:** question & data; regime identification; forecast comparison; simulation design; allocations with uncertainty; stress tests; backtest; robustness; limitations (commodity proxy, low power, no costs, US-only, sample-period dependence).

## 11. Future work

- Tiered analysis adding TIPS and REITs on a ~1997+ sample, labeled low-sample.
- Equity split into value vs growth (Ken French portfolios).
- 3-state model as the primary specification.

## 12. Changes from the original design

- **Month-end sampling for daily series.** The original design used FRED `GS10` and World Bank gold, both monthly averages. Averaging understated volatility by about 15% and added spurious autocorrelation, which inflated Sharpe ratios, so 10Y yields now come from daily `DGS10` and gold from a daily history, each sampled at month-end. The commodity proxy remains a monthly average.
- **Regime decomposition.** Mean-only and variance-only variants were added to test whether the elevated regime reflects the level of inflation or its volatility (§4.3).
- **Forecast re-fit cadence.** Models are re-estimated every 12 origins rather than at every origin, for runtime. The cadence is configurable.
- **Resampling scope.** Resamples re-estimate the regime moments but not the MS model itself (§6).
- **Publication lag in the backtest.** Decisions use data through the previous month, matching when CPI is actually published (§8).
- **CPI gap.** October 2025 CPI was never published and is interpolated (§3).
