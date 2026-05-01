"""tests/test_simulator.py — unit tests for the GBM engine."""

import numpy as np
import pytest

from app.simulator import GBMParams, path_stats, simulate_path, simulate_paths


class TestGBMParams:
    def _make(self, **kw):
        base = dict(S0=100.0, mu=0.08, sigma=0.2, T=1.0, steps=252)
        base.update(kw)
        return GBMParams(**base)

    def test_valid(self):
        p = self._make()
        assert p.S0 == 100.0

    def test_invalid_S0(self):
        with pytest.raises(ValueError, match="S0"):
            self._make(S0=0)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError, match="sigma"):
            self._make(sigma=-0.1)

    def test_invalid_T(self):
        with pytest.raises(ValueError, match="T"):
            self._make(T=0)

    def test_invalid_steps(self):
        with pytest.raises(ValueError, match="steps"):
            self._make(steps=1)


class TestSimulatePath:
    def _params(self, **kw):
        base = dict(S0=100.0, mu=0.08, sigma=0.2, T=1.0, steps=252)
        base.update(kw)
        return GBMParams(**base)

    def test_shape(self):
        p = self._params(steps=100)
        t, S = simulate_path(p)
        assert t.shape == (101,)
        assert S.shape == (101,)

    def test_starts_at_S0(self):
        p = self._params()
        _, S = simulate_path(p)
        assert S[0] == pytest.approx(100.0)

    def test_positive_prices(self):
        p = self._params()
        _, S = simulate_path(p, seed=42)
        assert (S > 0).all()

    def test_deterministic_with_seed(self):
        p = self._params(steps=50)
        _, S1 = simulate_path(p, seed=7)
        _, S2 = simulate_path(p, seed=7)
        np.testing.assert_array_equal(S1, S2)

    def test_different_seeds_differ(self):
        p = self._params(steps=50)
        _, S1 = simulate_path(p, seed=1)
        _, S2 = simulate_path(p, seed=2)
        assert not np.allclose(S1, S2)

    def test_time_axis_range(self):
        p = self._params(T=2.0, steps=200)
        t, _ = simulate_path(p)
        assert t[0] == pytest.approx(0.0)
        assert t[-1] == pytest.approx(2.0)


class TestSimulatePaths:
    def _params(self):
        return GBMParams(S0=100.0, mu=0.08, sigma=0.2, T=1.0, steps=50)

    def test_shape(self):
        p = self._params()
        t, paths = simulate_paths(p, n_paths=5)
        assert paths.shape == (5, 51)

    def test_all_start_at_S0(self):
        p = self._params()
        _, paths = simulate_paths(p, n_paths=10, base_seed=0)
        np.testing.assert_allclose(paths[:, 0], 100.0)

    def test_paths_differ(self):
        p = self._params()
        _, paths = simulate_paths(p, n_paths=3, base_seed=0)
        assert not np.allclose(paths[0], paths[1])


class TestPathStats:
    def test_basic(self):
        finals = np.array([90.0, 100.0, 110.0, 120.0, 80.0])
        stats = path_stats(finals, S0=100.0)
        assert "mean" in stats
        assert "prob_profit" in stats
        assert stats["min"] == pytest.approx(80.0)
        assert stats["max"] == pytest.approx(120.0)

    def test_prob_profit(self):
        finals = np.array([110.0, 120.0, 90.0, 95.0])  # 2 of 4 > 100
        stats = path_stats(finals, S0=100.0)
        assert stats["prob_profit"] == pytest.approx(0.5)
