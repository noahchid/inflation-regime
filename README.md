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
uv run pytest                   # offline test suite
```

Commodities use the World Bank Pink Sheet spot price index — a proxy, not an investable
total return.
