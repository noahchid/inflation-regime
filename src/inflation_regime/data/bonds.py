"""Constant-maturity Treasury total returns from yields (par-bond repricing)."""

import numpy as np
import pandas as pd


def par_bond_returns(
    yields_pct: pd.Series, maturity_years: float = 10.0, freq: int = 2
) -> pd.Series:
    """Monthly simple total return of rolling a par bond bought each month at the prior yield.

    Buy a par bond at y_{t-1} (coupon = y_{t-1}); one month later reprice it at y_t with
    `maturity_years - 1/12` years remaining. Return = price change + one month of coupon.
    """
    if (yields_pct.dropna() <= 0).any():
        raise ValueError("yields must be strictly positive for par-bond repricing")
    y_prev = yields_pct.shift(1) / 100.0
    y_now = yields_pct / 100.0
    remaining = maturity_years - 1.0 / 12.0
    discount = (1.0 + y_now / freq) ** (-freq * remaining)
    price = (y_prev / y_now) * (1.0 - discount) + discount
    returns = price - 1.0 + y_prev / 12.0
    return pd.Series(np.asarray(returns, dtype=float), index=yields_pct.index, name="bond")
