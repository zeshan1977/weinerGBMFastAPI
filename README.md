# wiener-fastapi

> Simulate stochastic price paths with **Geometric Brownian Motion** (Wiener Process) — served via **FastAPI**.

## Math

The discrete GBM update rule:

```
S(t+dt) = S(t) × exp( (μ − σ²/2)·dt  +  σ·√dt·Z )
```

| Symbol | Meaning |
|--------|---------|
| `S0`   | Initial price |
| `μ`    | Annualised drift (e.g. `0.08` = 8 %) |
| `σ`    | Annualised volatility (e.g. `0.20` = 20 %) |
| `T`    | Time horizon in years |
| `Z`    | Standard-normal Wiener increment `N(0,1)` |

## Project layout

```
wiener-fastapi/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app factory + root route
│   ├── routers.py       # All API endpoints
│   ├── schemas.py       # Pydantic request / response models
│   └── simulator.py     # GBM engine (no framework dependencies)
├── tests/
│   ├── conftest.py
│   ├── test_api.py      # HTTP-level integration tests
│   └── test_simulator.py# Unit tests for the GBM engine
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Clone & enter
git clone https://github.com/your-org/wiener-fastapi.git
cd wiener-fastapi

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Service info |
| `GET` | `/health` | Liveness probe |
| `GET` | `/simulate` | Single GBM price path |
| `GET` | `/simulate/multi` | Multiple independent paths |
| `GET` | `/simulate/stats` | Monte Carlo summary statistics |

### Common query parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `S0` | `100.0` | Initial asset price |
| `mu` | `0.08` | Annualised drift |
| `sigma` | `0.20` | Annualised volatility |
| `T` | `1.0` | Time horizon (years) |
| `steps` | `252` | Discrete time steps |
| `seed` | *(none)* | RNG seed for reproducibility |
| `n_paths` | `10` / `1000` | Paths for `/multi` / `/stats` |

### Example requests

```bash
# Single path, default parameters
curl "http://localhost:8000/simulate"

# Seeded single path (reproducible)
curl "http://localhost:8000/simulate?seed=42&steps=50"

# 20 Monte Carlo paths
curl "http://localhost:8000/simulate/multi?n_paths=20&seed=0"

# Stats over 5 000 paths
curl "http://localhost:8000/simulate/stats?n_paths=5000&mu=0.10&sigma=0.30"
```

## Tests

```bash
pytest                          # run all tests
pytest --cov=app --cov-report=term-missing   # with coverage
```

## Docker

```bash
docker build -t wiener-fastapi .
docker run -p 8000:8000 wiener-fastapi
```

## License

MIT
