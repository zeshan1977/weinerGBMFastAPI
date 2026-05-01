"""main.py — FastAPI application factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import router

app = FastAPI(
    title="Wiener Process Price Simulator",
    description=(
        "Simulate stochastic price paths using **Geometric Brownian Motion** (GBM).\n\n"
        "The discrete update rule is:\n\n"
        "```\n"
        "S(t+dt) = S(t) * exp( (μ - σ²/2)·dt  +  σ·√dt·Z )\n"
        "```\n\n"
        "where `Z ~ N(0,1)` is a standard-normal Wiener increment."
    ),
    version="1.0.0",
    contact={"name": "Wiener Sim", "url": "https://github.com/your-org/wiener-fastapi"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", tags=["General"])
def root():
    return {
        "service": "Wiener Process Price Simulator (FastAPI)",
        "version": "1.0.0",
        "docs_ui": "/docs",
        "redoc_ui": "/redoc",
        "endpoints": {
            "health": "GET /health",
            "single_path": "GET /simulate",
            "multi_path": "GET /simulate/multi",
            "statistics": "GET /simulate/stats",
        },
    }
