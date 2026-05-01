"""
simulator.py
------------
Core Wiener / Geometric Brownian Motion engine.

The discrete GBM update rule is:

    S(t+dt) = S(t) * exp( (μ - σ²/2)·dt  +  σ·√dt·Z )

where Z ~ N(0,1) is the normalised Wiener increment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GBMParams:
    S0: float       # Initial price        (> 0)
    mu: float       # Annualised drift
    sigma: float    # Annualised volatility (> 0)
    T: float        # Time horizon, years  (> 0)
    steps: int      # Discrete time steps  (>= 2)

    def __post_init__(self) -> None:
        if self.S0 <= 0:
            raise ValueError("S0 must be positive")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if self.T <= 0:
            raise ValueError("T must be positive")
        if self.steps < 2:
            raise ValueError("steps must be >= 2")


# ---------------------------------------------------------------------------
# Single-path simulator
# ---------------------------------------------------------------------------

def simulate_path(
    params: GBMParams,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one GBM price path.

    Returns
    -------
    t : ndarray, shape (steps+1,)  – time axis in years
    S : ndarray, shape (steps+1,)  – simulated prices
    """
    rng = np.random.default_rng(seed)
    dt = params.T / params.steps
    sqrt_dt = math.sqrt(dt)

    # Wiener increments
    Z = rng.standard_normal(params.steps)

    # Log-return per step
    drift_term = (params.mu - 0.5 * params.sigma ** 2) * dt
    diffusion_term = params.sigma * sqrt_dt * Z
    log_returns = drift_term + diffusion_term

    # Cumulative log-price → price
    log_S0 = math.log(params.S0)
    log_prices = np.empty(params.steps + 1)
    log_prices[0] = log_S0
    np.cumsum(log_returns, out=log_prices[1:])
    log_prices[1:] += log_S0

    S = np.exp(log_prices)
    t = np.linspace(0.0, params.T, params.steps + 1)
    return t, S


# ---------------------------------------------------------------------------
# Multi-path (Monte Carlo) simulator
# ---------------------------------------------------------------------------

def simulate_paths(
    params: GBMParams,
    n_paths: int,
    base_seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate *n_paths* independent GBM paths.

    Returns
    -------
    t      : ndarray, shape (steps+1,)
    paths  : ndarray, shape (n_paths, steps+1)
    """
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")

    if base_seed is None:
        base_seed = np.random.default_rng().integers(0, 2 ** 31)

    all_paths = np.empty((n_paths, params.steps + 1))
    t = None
    for i in range(n_paths):
        t, S = simulate_path(params, seed=int(base_seed) + i)
        all_paths[i] = S

    return t, all_paths  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Statistics helper
# ---------------------------------------------------------------------------

def path_stats(finals: np.ndarray, S0: float) -> dict:
    """Compute summary statistics for the distribution of final prices."""
    pcts = np.percentile(finals, [5, 25, 50, 75, 95])
    return {
        "mean": float(finals.mean()),
        "std": float(finals.std()),
        "min": float(finals.min()),
        "max": float(finals.max()),
        "p5": float(pcts[0]),
        "p25": float(pcts[1]),
        "median": float(pcts[2]),
        "p75": float(pcts[3]),
        "p95": float(pcts[4]),
        "prob_profit": float((finals > S0).mean()),
    }
