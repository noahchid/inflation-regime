# Inflation Regime Forecasting & Portfolio Stress Testing

Regime-aware asset allocation across low and elevated US inflation regimes, built on a
Markov-switching inflation model, regime-conditional Monte Carlo simulation, and resampled
Sharpe optimization. See `docs/superpowers/specs/` for the design.

## Quickstart

```bash
uv sync
uv run inflation-regime fetch   # download raw sources into data/raw (cached, hashed)
uv run inflation-regime build   # build + validate the monthly panel
uv run inflation-regime run     # regimes + regime-conditional max-Sharpe allocations
uv run inflation-regime simulate  # + 5-year Monte Carlo, resampled allocations, stress tests
uv run inflation-regime forecast  # walk-forward ARIMA vs Markov-switching forecast comparison
uv run inflation-regime backtest  # walk-forward regime-aware vs static / 60-40 / equal weight
uv run inflation-regime robustness  # regime definitions x simulation settings grid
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
| Gold | Daily LBMA fixes via [GoldPrice.com](https://goldprice.com/gold-price-history) (CC BY 4.0) | last fix of month |
| Commodities (proxy) | World Bank Pink Sheet `Total Index` | **monthly average** spot index |

Month-end sampling matters: monthly-average prices understate volatility (~15% here) and
add spurious autocorrelation, which inflates Sharpe ratios. The commodity proxy is still a
monthly average — no free month-end commodity index reaches back to 1973 — so treat its
allocation with extra caution.
