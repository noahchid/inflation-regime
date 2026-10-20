import numpy as np
import pandas as pd
import pytest

from inflation_regime.regimes.markov import fit_markov_switching
from inflation_regime.regimes.variants import compare_regime_variants, vol_driven_months
from tests.builders import simulate_markov_chain

P = np.array([[0.98, 0.02], [0.04, 0.96]])


def _series(means: tuple[float, float], sds: tuple[float, float], seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = simulate_markov_chain(P, 1500, rng)
    y = np.array(means)[s] + np.array(sds)[s] * rng.standard_normal(1500)
    return pd.Series(y, index=pd.date_range("1900-01-31", periods=1500, freq="ME"))


LEVEL_ONLY = ((2.0, 7.0), (1.5, 1.5))
VOL_ONLY = ((3.0, 3.0), (1.0, 4.0))


def test_mean_only_fit_shares_variance() -> None:
    fit = fit_markov_switching(_series(*LEVEL_ONLY, seed=1), n_starts=3, switching_variance=False)
    assert fit.variances[0] == pytest.approx(fit.variances[1])
    assert fit.means[0] < fit.means[1]
    assert fit.means[1] == pytest.approx(7.0, abs=0.3)


def test_variance_only_fit_shares_mean_and_orders_by_variance() -> None:
    fit = fit_markov_switching(_series(*VOL_ONLY, seed=2), n_starts=3, switching_mean=False)
    assert fit.means[0] == pytest.approx(fit.means[1])
    assert fit.variances[0] < fit.variances[1]
    assert np.sqrt(fit.variances[1]) == pytest.approx(4.0, abs=0.4)


@pytest.mark.parametrize(
    ("data", "winner", "loser"),
    [(LEVEL_ONLY, "mean_only", "variance_only"), (VOL_ONLY, "variance_only", "mean_only")],
)
def test_bic_identifies_what_actually_switches(
    data: tuple[tuple[float, float], tuple[float, float]], winner: str, loser: str
) -> None:
    comparison = compare_regime_variants(_series(*data, seed=3), n_starts=3, seed=0)
    table = comparison.table
    assert list(table.index) == ["full", "mean_only", "variance_only"]
    assert table.loc[winner, "bic"] < table.loc[loser, "bic"]
    assert table.loc["full", "agreement_with_full"] == pytest.approx(1.0)
    assert set(comparison.fits) == {"full", "mean_only", "variance_only"}


def test_vol_driven_months() -> None:
    idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    full = pd.DataFrame({"low": [0.1, 0.2, 0.9, 0.4], "elevated": [0.9, 0.8, 0.1, 0.6]}, idx)
    mean_only = pd.DataFrame({"low": [0.2, 0.7, 0.9, 0.3], "elevated": [0.8, 0.3, 0.1, 0.7]}, idx)
    out = vol_driven_months(full, mean_only)
    assert list(out.index) == [idx[1]]
    assert list(out.columns) == ["full_p_elevated", "mean_only_p_elevated"]
    assert out.iloc[0].tolist() == [0.8, 0.3]
