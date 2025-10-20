# 🌱 Carbon Emissions Predictor API

A production-grade ML API for predicting CO2 emissions from agricultural practices. Built with FastAPI, MLflow, Docker, and GitHub Actions; deployable on AWS ECS.

## Overview
- FastAPI service with Pydantic validation
- MLflow tracking and local model registry
- Dockerized with multi-stage build and non-root user
- GitHub Actions: CI (lint, type-check, tests) and Docker build; CD to ECS
- JSON structured logging
- Optional: SlowAPI rate limiting and API key auth

## Quick Start
1) Install
```
pip install -r requirements.txt
pip install -r requirements-dev.txt
```
2) Train model
```
python -m src.ml.train --n_estimators 50 --max_depth 12
```
3) Run API
```
uvicorn src.api.main:app --reload
```
Docs: http://localhost:8000/docs

## Docker
```
docker-compose up -d
```

## Testing
```
pytest -v --cov=src
```

## Env Vars
- API_KEY (optional)
- RATE_LIMIT (default 100/minute)
- MLFLOW_TRACKING_URI (default file:./mlruns)

See `docs/AWS_DEPLOYMENT.md` for ECS steps.

GitHub: [atheendre130505](https://github.com/atheendre130505)
