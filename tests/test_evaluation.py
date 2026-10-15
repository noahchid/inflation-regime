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


def test_rectangular_kernel() -> None:
    x = make_rng(6).normal(size=300)
    c = x - x.mean()
    n = len(c)
    expected = c @ c / n + 2 * sum(c[j:] @ c[:-j] / n for j in (1, 2))
    assert newey_west_variance(x, 2, kernel="rectangular") == pytest.approx(expected)


def test_diebold_mariano_uses_rectangular_long_run_variance() -> None:
    rng = make_rng(7)
    shocks = rng.normal(size=600)
    e_a = np.convolve(shocks, np.ones(12), mode="valid")  # overlapping 12-step errors
    e_b = 0.9 * e_a + 0.3 * rng.normal(size=len(e_a))
    stat, _ = diebold_mariano(e_a, e_b, 12)
    d = e_a**2 - e_b**2
    n, h = len(d), 12
    manual = d.mean() / np.sqrt(newey_west_variance(d, h - 1, kernel="rectangular") / n)
    manual *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    assert stat == pytest.approx(manual)


def test_diebold_mariano_falls_back_when_rectangular_variance_is_not_positive() -> None:
    d_like = np.tile([1.0, -1.0], 100) + 0.01  # strong negative autocorrelation
    e_a = np.sqrt(np.abs(d_like) + 1.0)
    e_b = np.sqrt(np.abs(d_like) + 1.0 - d_like)
    stat, p = diebold_mariano(e_a, e_b, 3)
    assert np.isfinite(stat) and np.isfinite(p)
