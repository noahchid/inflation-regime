import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf

from inflation_regime.regimes.moments import (
    ThinRegimeError,
    effective_sample_size,
    regime_moments,
    simple_excess_moments,
    unconditional_moments,
    weighted_ledoit_wolf,
    weighted_mean_cov,
)
from tests.builders import make_synthetic_panel


def _data(n: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 4)) @ np.array(
        [[1.0, 0.3, 0.0, 0.0], [0.0, 2.0, 0.5, 0.0], [0.0, 0.0, 3.0, 0.2], [0.0, 0.0, 0.0, 0.5]]
    )


def test_effective_sample_size() -> None:
    assert effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    assert effective_sample_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_weighted_ledoit_wolf_equal_weights_matches_sklearn_on_standardized_data() -> None:
    X = _data()
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / sd
    expected = ledoit_wolf(Z)[0] * np.outer(sd, sd)
    mean, cov = weighted_ledoit_wolf(X, np.ones(len(X)))
    np.testing.assert_allclose(mean, X.mean(axis=0))
    np.testing.assert_allclose(cov, expected, atol=1e-12)


def test_weighted_ledoit_wolf_preserves_variances_and_shrinks_correlations() -> None:
    X = _data()
    _, raw = weighted_mean_cov(X, np.ones(len(X)))
    _, shrunk = weighted_ledoit_wolf(X, np.ones(len(X)))
    np.testing.assert_allclose(np.diag(shrunk), np.diag(raw), rtol=1e-12)
    raw_corr = raw / np.sqrt(np.outer(np.diag(raw), np.diag(raw)))
    shrunk_corr = shrunk / np.sqrt(np.outer(np.diag(shrunk), np.diag(shrunk)))
    off = ~np.eye(4, dtype=bool)
    assert np.all(np.abs(shrunk_corr[off]) <= np.abs(raw_corr[off]) + 1e-12)
    assert np.all(np.linalg.eigvalsh(shrunk) > 0)


def test_zero_weight_rows_are_ignored() -> None:
    X = _data()
    w = np.ones(len(X))
    w[:50] = 0.0
    mean_a, cov_a = weighted_ledoit_wolf(X, w)
    mean_b, cov_b = weighted_ledoit_wolf(X[50:], np.ones(len(X) - 50))
    np.testing.assert_allclose(mean_a, mean_b)
    np.testing.assert_allclose(cov_a, cov_b, atol=1e-12)


def test_regime_moments_with_hard_labels_equal_subset_moments() -> None:
    panel = make_synthetic_panel(400)
    elevated = panel["inflation"] > panel["inflation"].median()
    probs = pd.DataFrame({"low": (~elevated).astype(float), "elevated": elevated.astype(float)})
    m = regime_moments(panel, probs, shrink=False)
    subset = panel[elevated].to_numpy()
    mean, cov = m.for_regime("elevated")
    np.testing.assert_allclose(mean, subset.mean(axis=0))
    np.testing.assert_allclose(cov, np.cov(subset, rowvar=False, ddof=0))
    assert m.effective_n[1] == pytest.approx(elevated.sum())
    assert m.columns == tuple(panel.columns)


def test_thin_regime_raises_with_name() -> None:
    panel = make_synthetic_panel(400)
    w = np.zeros(len(panel))
    w[:10] = 1.0
    probs = pd.DataFrame({"low": 1.0 - w, "elevated": w}, index=panel.index)
    with pytest.raises(ThinRegimeError, match=r"elevated.*10\.0"):
        regime_moments(panel, probs)


def test_unconditional_moments_label() -> None:
    m = unconditional_moments(make_synthetic_panel(240))
    assert m.labels == ("all",)
    assert m.log_cov.shape == (1, 6, 6)


def test_simple_excess_moments_match_monte_carlo() -> None:
    columns = ("cash", "equity", "gold")
    mu = np.array([0.003, 0.008, 0.004])
    cov = np.array([[1e-6, 0.0, 0.0], [0.0, 0.0020, 0.0004], [0.0, 0.0004, 0.0016]])
    rng = np.random.default_rng(0)
    draws = np.expm1(rng.multivariate_normal(mu, cov, size=2_000_000))
    excess = draws[:, 1:] - draws[:, [0]]
    mean, ex_cov = simple_excess_moments(mu, cov, columns, ["equity", "gold"])
    se_mean = excess.std(axis=0) / np.sqrt(len(excess))
    assert np.all(np.abs(mean - excess.mean(axis=0)) < 4 * se_mean)
    np.testing.assert_allclose(ex_cov, np.cov(excess, rowvar=False), rtol=0.01)


def test_simple_excess_moments_zero_variance() -> None:
    columns = ("cash", "equity")
    mean, cov = simple_excess_moments(np.array([0.01, 0.02]), np.zeros((2, 2)), columns, ["equity"])
    assert mean[0] == pytest.approx(np.expm1(0.02) - np.expm1(0.01))
    assert cov[0, 0] == pytest.approx(0.0)
