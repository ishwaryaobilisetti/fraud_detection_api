# Fraud Detection API

A production-ready, containerized fraud detection API built with FastAPI, integrating MLflow for experiment tracking and model registry. Demonstrates core MLOps practices for serving machine learning models in production.

## Features

- **RESTful API** — `/health` and `/predict` endpoints with Pydantic validation
- **MLflow Integration** — experiment tracking, metric logging, and model registry
- **Containerized** — multi-stage Docker build with Docker Compose orchestration
- **Persistent MLflow Backend** — PostgreSQL-backed tracking server
- **Comprehensive Testing** — unit tests for prediction logic, integration tests for API endpoints
- **Structured Logging** — request/response logging with Python's logging module

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────┐
│  fraud-api   │────▶│    mlflow    │────▶│    db    │
│  (FastAPI)   │     │  (Tracking)  │     │ (Postgres)│
│  :8000       │     │  :5000       │     │  :5432   │
└──────────────┘     └──────────────┘     └──────────┘
```

## Prerequisites

- Docker & Docker Compose
- Python 3.10+ (for local development)

## Quick Start with Docker Compose

```bash
# 1. Generate synthetic data and train the model
pip install -r requirements.txt
python generate_data.py
python train_model.py

# 2. Start all services
docker-compose up --build

# 3. Access the API
curl http://localhost:8000/api/v1/health

# 4. Make a prediction
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount": 4500.0,
    "time_of_day_hour": 14,
    "num_transactions_1h": 1,
    "avg_transaction_7d": 500.0,
    "location_risk_score": 0.85
  }'
```

## API Endpoints

### Health Check

```
GET /api/v1/health
```

Response:
```json
{
  "status": "ok",
  "message": "Fraud Detection API is running"
}
```

### Predict Fraud

```
POST /api/v1/predict
```

Request:
```json
{
  "transaction_amount": 4500.0,
  "time_of_day_hour": 14,
  "num_transactions_1h": 1,
  "avg_transaction_7d": 500.0,
  "location_risk_score": 0.85
}
```

Response:
```json
{
  "is_fraud": true,
  "fraud_probability": 0.92
}
```

Full OpenAPI docs available at `http://localhost:8000/docs` when running.

## MLflow UI

Access the MLflow Tracking UI at `http://localhost:5000` to view:

- Experiment runs with logged parameters and metrics
- Registered models in the Model Registry
- Model versioning and stage transitions

## Local Development (without Docker)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate data and train model
python generate_data.py
python train_model.py

# Start MLflow server (separate terminal)
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000

# Start FastAPI app (separate terminal)
uvicorn app.main:app --reload --port 8000
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow Tracking Server URI |
| `MODEL_NAME` | `FraudDetectionModel` | Registered model name in MLflow |
| `MODEL_VERSION` | `latest` | Model version to load |
| `APP_NAME` | `Fraud Detection API` | Application name |

## Testing

```bash
# Run all tests
pytest

# Run unit tests only
pytest tests/unit/

# Run integration tests only
pytest tests/integration/

# Run with coverage
pytest --cov=app tests/
```

## Project Structure

```
.
├── app/
│   ├── main.py                  # FastAPI application entry point
│   ├── api/v1/endpoints.py      # API routes
│   ├── services/fraud_service.py  # Model loading & prediction logic
│   ├── models/schemas.py        # Pydantic request/response schemas
│   └── core/config.py           # Environment configuration
├── data/                        # Generated data & model (gitignored)
├── tests/
│   ├── unit/test_fraud_service.py
│   └── integration/test_api.py
├── generate_data.py             # Synthetic data generation
├── train_model.py               # Model training with MLflow logging
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Service orchestration
├── requirements.txt
└── .env.example
```

## Architecture Decisions

- **FastAPI**: Chosen for its async performance, automatic OpenAPI docs, and first-class Pydantic integration for request validation.
- **MLflow**: Industry-standard tool for experiment tracking and model registry, enabling reproducible ML workflows.
- **Docker Compose**: Simplifies local development by orchestrating multiple services (API, MLflow, PostgreSQL) with a single command.
- **PostgreSQL**: Provides a persistent, production-grade backend for MLflow's tracking data.
- **Multi-stage Dockerfile**: Keeps the final image lean by separating build dependencies from runtime dependencies.

## Future Enhancements

- Authentication and API key management
- Request rate limiting
- Prometheus metrics and Grafana dashboards
- CI/CD pipeline with GitHub Actions
- Model A/B testing and canary deployments
- Batch prediction endpoint for bulk processing
- Distributed tracing with OpenTelemetry
