"""tests/test_api.py — pytest suite for the FastAPI Wiener simulator."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------

def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["service"] == "Wiener Process Price Simulator (FastAPI)"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "timestamp" in r.json()


# ---------------------------------------------------------------------------
# /simulate — single path
# ---------------------------------------------------------------------------

class TestSimulateSingle:
    BASE = "/simulate"

    def test_default_params(self):
        r = client.get(self.BASE)
        assert r.status_code == 200
        body = r.json()
        assert body["prices"][0] == pytest.approx(100.0, rel=1e-4)
        assert len(body["prices"]) == 253  # steps + 1

    def test_custom_params(self):
        r = client.get(self.BASE, params={"S0": 50, "mu": 0.05, "sigma": 0.1, "T": 0.5, "steps": 126})
        assert r.status_code == 200
        body = r.json()
        assert body["prices"][0] == pytest.approx(50.0, rel=1e-4)
        assert len(body["prices"]) == 127

    def test_seeded_is_deterministic(self):
        params = {"seed": 42, "steps": 50}
        r1 = client.get(self.BASE, params=params).json()["prices"]
        r2 = client.get(self.BASE, params=params).json()["prices"]
        assert r1 == r2

    def test_different_seeds_differ(self):
        r1 = client.get(self.BASE, params={"seed": 1}).json()["prices"]
        r2 = client.get(self.BASE, params={"seed": 2}).json()["prices"]
        assert r1 != r2

    def test_invalid_S0(self):
        r = client.get(self.BASE, params={"S0": -10})
        assert r.status_code == 422

    def test_invalid_sigma(self):
        r = client.get(self.BASE, params={"sigma": 0})
        assert r.status_code == 422

    def test_pct_change_consistent(self):
        r = client.get(self.BASE, params={"seed": 7}).json()
        expected = (r["final_price"] / r["parameters"]["S0"] - 1) * 100
        assert r["pct_change"] == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------------
# /simulate/multi — multiple paths
# ---------------------------------------------------------------------------

class TestSimulateMulti:
    BASE = "/simulate/multi"

    def test_returns_correct_count(self):
        r = client.get(self.BASE, params={"n_paths": 5, "steps": 10})
        assert r.status_code == 200
        body = r.json()
        assert body["n_paths"] == 5
        assert len(body["paths"]) == 5

    def test_each_path_correct_length(self):
        r = client.get(self.BASE, params={"n_paths": 3, "steps": 20})
        paths = r.json()["paths"]
        for path in paths:
            assert len(path) == 21  # steps + 1

    def test_paths_differ(self):
        r = client.get(self.BASE, params={"n_paths": 5, "steps": 10, "seed": 99})
        paths = r.json()["paths"]
        assert paths[0] != paths[1]

    def test_n_paths_limit(self):
        r = client.get(self.BASE, params={"n_paths": 501})
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# /simulate/stats — Monte Carlo statistics
# ---------------------------------------------------------------------------

class TestSimulateStats:
    BASE = "/simulate/stats"

    def test_fields_present(self):
        r = client.get(self.BASE, params={"n_paths": 100, "steps": 50, "seed": 0})
        assert r.status_code == 200
        body = r.json()
        for field in ("mean_final_price", "std_final_price", "median_final_price",
                      "prob_profit", "percentile_5", "percentile_95"):
            assert field in body

    def test_prob_profit_range(self):
        r = client.get(self.BASE, params={"n_paths": 500, "steps": 50, "seed": 1})
        p = r.json()["prob_profit"]
        assert 0.0 <= p <= 1.0

    def test_min_le_median_le_max(self):
        r = client.get(self.BASE, params={"n_paths": 200, "steps": 50, "seed": 2}).json()
        assert r["min_final_price"] <= r["median_final_price"] <= r["max_final_price"]

    def test_p5_le_p95(self):
        r = client.get(self.BASE, params={"n_paths": 200, "steps": 50, "seed": 3}).json()
        assert r["percentile_5"] <= r["percentile_95"]
