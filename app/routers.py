"""routers.py — FastAPI route definitions."""

from __future__ import annotations

import time
import uuid
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from app.schemas import (
    HealthResponse,
    MultiPathResponse,
    SinglePathResponse,
    StatsResponse,
)
from app.simulator import GBMParams, path_stats, simulate_path, simulate_paths

router = APIRouter()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    """Liveness probe."""
    return HealthResponse(status="ok", timestamp=time.time())


# ---------------------------------------------------------------------------
# Single path
# ---------------------------------------------------------------------------

@router.get("/simulate", response_model=SinglePathResponse, tags=["Simulation"])
def simulate_single(
    S0: float = Query(100.0, gt=0, description="Initial asset price"),
    mu: float = Query(0.08, description="Annualised drift"),
    sigma: float = Query(0.20, gt=0, description="Annualised volatility"),
    T: float = Query(1.0, gt=0, description="Time horizon (years)"),
    steps: int = Query(252, ge=2, le=10_000, description="Time steps"),
    seed: Optional[int] = Query(None, description="RNG seed"),
):
    """Simulate a **single** GBM / Wiener process price path."""
    try:
        params = GBMParams(S0=S0, mu=mu, sigma=sigma, T=T, steps=steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    t, S = simulate_path(params, seed=seed)
    final = float(S[-1])

    return SinglePathResponse(
        simulation_id=str(uuid.uuid4()),
        parameters={"S0": S0, "mu": mu, "sigma": sigma, "T": T, "steps": steps, "seed": seed},
        time_axis=[round(v, 6) for v in t.tolist()],
        prices=[round(v, 6) for v in S.tolist()],
        final_price=round(final, 6),
        pct_change=round((final / S0 - 1) * 100, 4),
        generated_at=time.time(),
    )


# ---------------------------------------------------------------------------
# Multiple paths
# ---------------------------------------------------------------------------

@router.get("/simulate/multi", response_model=MultiPathResponse, tags=["Simulation"])
def simulate_multi(
    S0: float = Query(100.0, gt=0),
    mu: float = Query(0.08),
    sigma: float = Query(0.20, gt=0),
    T: float = Query(1.0, gt=0),
    steps: int = Query(252, ge=2, le=10_000),
    n_paths: int = Query(10, ge=1, le=500, description="Number of independent paths"),
    seed: Optional[int] = Query(None),
):
    """Simulate **multiple** independent GBM paths (Monte Carlo fan)."""
    try:
        params = GBMParams(S0=S0, mu=mu, sigma=sigma, T=T, steps=steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    t, paths = simulate_paths(params, n_paths=n_paths, base_seed=seed)

    return MultiPathResponse(
        simulation_id=str(uuid.uuid4()),
        parameters={"S0": S0, "mu": mu, "sigma": sigma, "T": T, "steps": steps,
                    "n_paths": n_paths, "seed": seed},
        n_paths=n_paths,
        time_axis=[round(v, 6) for v in t.tolist()],
        paths=[[round(v, 6) for v in row] for row in paths.tolist()],
        generated_at=time.time(),
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@router.get("/simulate/stats", response_model=StatsResponse, tags=["Simulation"])
def simulate_stats(
    S0: float = Query(100.0, gt=0),
    mu: float = Query(0.08),
    sigma: float = Query(0.20, gt=0),
    T: float = Query(1.0, gt=0),
    steps: int = Query(252, ge=2, le=10_000),
    n_paths: int = Query(1_000, ge=10, le=50_000, description="Monte Carlo sample size"),
    seed: Optional[int] = Query(None),
):
    """Run a large Monte Carlo simulation; return **summary statistics** of the final-price distribution."""
    try:
        params = GBMParams(S0=S0, mu=mu, sigma=sigma, T=T, steps=steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _, paths = simulate_paths(params, n_paths=n_paths, base_seed=seed)
    finals = paths[:, -1]
    stats = path_stats(finals, S0)

    return StatsResponse(
        simulation_id=str(uuid.uuid4()),
        parameters={"S0": S0, "mu": mu, "sigma": sigma, "T": T,
                    "steps": steps, "n_paths": n_paths, "seed": seed},
        n_paths=n_paths,
        mean_final_price=round(stats["mean"], 6),
        std_final_price=round(stats["std"], 6),
        min_final_price=round(stats["min"], 6),
        max_final_price=round(stats["max"], 6),
        percentile_5=round(stats["p5"], 6),
        percentile_25=round(stats["p25"], 6),
        median_final_price=round(stats["median"], 6),
        percentile_75=round(stats["p75"], 6),
        percentile_95=round(stats["p95"], 6),
        prob_profit=round(stats["prob_profit"], 6),
        generated_at=time.time(),
    )
