from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def _mock_service():
    mock_svc = MagicMock()
    mock_svc.predict.return_value = (True, 0.9)
    with patch(
        "app.api.v1.endpoints.get_fraud_service", return_value=mock_svc
    ) as mock_get:
        yield mock_get


client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_returns_status_ok(self):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data["status"] == "ok"

    def test_health_returns_message(self):
        response = client.get("/api/v1/health")
        data = response.json()
        assert "message" in data


class TestPredictEndpoint:
    def test_predict_returns_200_with_valid_data(self):
        payload = {
            "transaction_amount": 4500.0,
            "time_of_day_hour": 14,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200

    def test_predict_returns_correct_structure(self):
        payload = {
            "transaction_amount": 4500.0,
            "time_of_day_hour": 14,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        data = response.json()
        assert "is_fraud" in data
        assert "fraud_probability" in data
        assert isinstance(data["is_fraud"], bool)
        assert isinstance(data["fraud_probability"], float)

    def test_predict_returns_correct_values(self):
        payload = {
            "transaction_amount": 4500.0,
            "time_of_day_hour": 14,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        data = response.json()
        assert data["is_fraud"] is True
        assert data["fraud_probability"] == 0.9

    def test_predict_returns_422_for_missing_fields(self):
        payload = {
            "transaction_amount": 4500.0,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_returns_422_for_invalid_amount(self):
        payload = {
            "transaction_amount": -100.0,
            "time_of_day_hour": 14,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_returns_422_for_invalid_hour(self):
        payload = {
            "transaction_amount": 100.0,
            "time_of_day_hour": 25,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_returns_422_for_negative_transactions(self):
        payload = {
            "transaction_amount": 100.0,
            "time_of_day_hour": 12,
            "num_transactions_1h": -1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.85,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_returns_422_for_invalid_risk_score(self):
        payload = {
            "transaction_amount": 100.0,
            "time_of_day_hour": 12,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 1.5,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_returns_500_on_service_error(self, _mock_service):
        _mock_service.return_value.predict.side_effect = Exception("Service error")
        payload = {
            "transaction_amount": 100.0,
            "time_of_day_hour": 12,
            "num_transactions_1h": 1,
            "avg_transaction_7d": 500.0,
            "location_risk_score": 0.5,
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 500
