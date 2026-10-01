import numpy as np
import pandas as pd
import pytest

from inflation_regime.data.bonds import par_bond_returns

IDX = pd.date_range("1990-01-31", periods=2, freq="ME")


def _mod_duration(y: float, maturity: float, f: int = 2) -> float:
    return (1.0 / y) * (1.0 - (1.0 + y / f) ** (-f * maturity))


def test_first_return_is_nan() -> None:
    r = par_bond_returns(pd.Series([6.0, 6.0], index=IDX))
    assert np.isnan(r.iloc[0])


def test_unchanged_yield_earns_carry_only() -> None:
    r = par_bond_returns(pd.Series([6.0, 6.0], index=IDX))
    assert r.iloc[1] == pytest.approx(0.06 / 12, abs=1e-12)


def test_rate_shock_matches_duration_with_positive_convexity() -> None:
    r = par_bond_returns(pd.Series([6.0, 7.0], index=IDX)).iloc[1]
    # First-order approximation uses duration at the starting yield.
    linear = 0.06 / 12 - _mod_duration(0.06, 10 - 1 / 12) * 0.01
    assert linear < r < linear + 0.01  # convexity makes the true return slightly higher


def test_matches_explicit_cash_flow_repricing() -> None:
    # maturity 10 + 1/12 leaves exactly 10 years (20 semiannual coupons) after one month.
    c, y = 0.05, 0.055
    r = par_bond_returns(pd.Series([5.0, 5.5], index=IDX), maturity_years=10 + 1 / 12).iloc[1]
    price = sum((c / 2) / (1 + y / 2) ** k for k in range(1, 21)) + 1 / (1 + y / 2) ** 20
    assert r == pytest.approx(price - 1 + c / 12, abs=1e-12)


def test_nonpositive_yield_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        par_bond_returns(pd.Series([1.0, 0.0], index=IDX))
