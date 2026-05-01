"""schemas.py — Pydantic request / response models."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class SimParams(BaseModel):
    S0: float = Field(100.0, gt=0, description="Initial asset price")
    mu: float = Field(0.08, description="Annualised drift, e.g. 0.08 = 8 %")
    sigma: float = Field(0.20, gt=0, description="Annualised volatility, e.g. 0.20 = 20 %")
    T: float = Field(1.0, gt=0, description="Time horizon in years")
    steps: int = Field(252, ge=2, le=10_000, description="Discrete time steps")
    seed: Optional[int] = Field(None, description="Optional RNG seed for reproducibility")


class SinglePathResponse(BaseModel):
    simulation_id: str
    model: str = "Geometric Brownian Motion (Wiener Process)"
    parameters: dict
    time_axis: List[float]
    prices: List[float]
    final_price: float
    pct_change: float = Field(description="Total % return from S0")
    generated_at: float


class MultiPathResponse(BaseModel):
    simulation_id: str
    model: str = "Geometric Brownian Motion (Wiener Process)"
    parameters: dict
    n_paths: int
    time_axis: List[float]
    paths: List[List[float]]
    generated_at: float


class StatsResponse(BaseModel):
    simulation_id: str
    model: str = "Geometric Brownian Motion (Wiener Process)"
    parameters: dict
    n_paths: int
    mean_final_price: float
    std_final_price: float
    min_final_price: float
    max_final_price: float
    percentile_5: float
    percentile_25: float
    median_final_price: float
    percentile_75: float
    percentile_95: float
    prob_profit: float = Field(description="P(final price > S0)")
    generated_at: float


class HealthResponse(BaseModel):
    status: str
    timestamp: float
