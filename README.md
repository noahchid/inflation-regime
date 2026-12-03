# Inflation Regime Forecasting & Portfolio Stress Testing

[![CI](https://github.com/noahchid/inflation-regime/actions/workflows/ci.yml/badge.svg)](https://github.com/noahchid/inflation-regime/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Regime-aware asset allocation across low and elevated US inflation regimes, built on a
Markov-switching inflation model, regime-conditional Monte Carlo simulation, and resampled
Sharpe optimization. See [docs/design.md](docs/design.md) for the design.

<!-- report:summary:start -->
- Over 1973-01 to 2026-08, a 2-state Markov-switching model splits US inflation into a low regime (mean 2.7%) and an elevated regime (mean 6.4%). 51 of its 176 elevated months are not elevated under a model whose regimes differ only in level, so the elevated state partly reflects inflation volatility; the data prefer letting the variance switch (BIC 3296 vs 3363).
- In the elevated regime the optimizer moves into real assets (equities 0.0%, Treasuries 0.0%, gold 80.5%, commodities (spot proxy) 19.5%); the elevated-minus-low weight difference is distinguishable from zero (90% resampled interval) for 0 of 4 assets. Real assets take most of the elevated-regime portfolio under 17 of 18 regime definitions estimated (18 tested). The realistic 5-year mix (equities 37.7%, Treasuries 35.9%, gold 19.7%, commodities (spot proxy) 6.7%) stays close to the regime-blind static optimum (largest weight difference 2.6 pp).
- Out of sample (1990 to 2026), the regime-aware strategy's Sharpe ratio was 0.65 against 0.69 for 60/40 (p = 0.63), with a maximum drawdown of 16.7% against 28.8% and a real return of 4.4% against 6.3%.
- As a forecaster the Markov-switching model does not beat ARIMA: ARIMA is significantly more accurate at 2 of 3 horizons (1m, 60m) and the Markov-switching model at none.

Full write-up: [docs/REPORT.md](docs/REPORT.md) · backtest: [docs/BACKTEST.md](docs/BACKTEST.md)
<!-- report:summary:end -->

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/noahchid/inflation-regime.git
cd inflation-regime
uv sync
uv run inflation-regime fetch   # download raw sources into data/raw (cached, hashed)
uv run inflation-regime build   # build + validate the monthly panel
uv run inflation-regime run     # regimes + regime-conditional max-Sharpe allocations
uv run inflation-regime simulate  # + 5-year Monte Carlo, resampled allocations, stress tests
uv run inflation-regime forecast  # walk-forward ARIMA vs Markov-switching forecast comparison
uv run inflation-regime backtest  # walk-forward regime-aware vs static / 60-40 / equal weight
uv run inflation-regime robustness  # regime definitions x simulation settings grid
uv run inflation-regime all         # everything above, then figures + docs/REPORT.md
uv run pytest                   # offline test suite
```

Commodities use the World Bank Pink Sheet spot price index — a proxy, not an investable
total return.

## Data sources

| Series | Source | Sampling |
|---|---|---|
| CPI-U (SA) | FRED `CPIAUCSL` | monthly |
| US equities, cash (1M T-bill) | Ken French Data Library | month-end returns |
| 10Y Treasury | FRED `DGS10` (daily) → par-bond total return | last trading day of month |
| Gold | [GoldPrice.com](https://goldprice.com/gold-price-history) daily history: LBMA fixes to 2014, Metals.dev closes from 2015 | last close of month |
| Commodities (proxy) | World Bank Pink Sheet `Total Index` | **monthly average** spot index |

Month-end sampling matters: monthly-average prices understate volatility (~15% here) and
add spurious autocorrelation, which inflates Sharpe ratios. The commodity proxy is still a
monthly average — no free month-end commodity index reaches back to 1973 — so treat its
allocation with extra caution.

A snapshot of every raw file is committed under `data/raw/`, with source URLs, fetch
times and SHA-256 hashes in `data/raw/manifest.json`, so results reproduce offline.
`fetch` refreshes it.

## License

Code is released under the [MIT License](LICENSE). The data files in `data/raw/` are not
covered by it; they remain under their providers' terms:

- FRED series (`CPIAUCSL`, `DGS10`) are US government data from the BLS and the Federal
  Reserve Board, retrieved via [FRED](https://fred.stlouisfed.org/).
- Fama/French factors are from the
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- Gold prices are from [GoldPrice.com](https://goldprice.com/gold-price-history), whose
  CSV is licensed CC BY 4.0 (see the footer of `data/raw/gold_daily.csv`).
- Commodity prices are from the World Bank
  [Commodity Price Data (Pink Sheet)](https://www.worldbank.org/en/research/commodity-markets) (CC BY 4.0).

This is a research project, not investment advice.
