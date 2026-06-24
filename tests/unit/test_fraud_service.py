from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _mock_mlflow():
    with patch("app.services.fraud_service.mlflow.set_tracking_uri"), patch(
        "app.services.fraud_service.mlflow.sklearn.load_model"
    ) as mock_load:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1])
        mock_model.predict_proba.return_value = np.array([[0.1, 0.9]])
        mock_load.return_value = mock_model
        yield mock_load


class TestFraudDetectionService:
    def test_predict_returns_tuple(self):
        from app.services.fraud_service import FraudDetectionService

        service = FraudDetectionService()
        result = service.predict(
            {
                "transaction_amount": 4500.0,
                "time_of_day_hour": 14,
                "num_transactions_1h": 1,
                "avg_transaction_7d": 500.0,
                "location_risk_score": 0.85,
            }
        )
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_predict_returns_boolean_and_float(self):
        from app.services.fraud_service import FraudDetectionService

        service = FraudDetectionService()
        is_fraud, prob = service.predict(
            {
                "transaction_amount": 4500.0,
                "time_of_day_hour": 14,
                "num_transactions_1h": 1,
                "avg_transaction_7d": 500.0,
                "location_risk_score": 0.85,
            }
        )
        assert isinstance(is_fraud, bool)
        assert isinstance(prob, float)

    def test_predict_detects_fraud(self):
        from app.services.fraud_service import FraudDetectionService

        service = FraudDetectionService()
        is_fraud, prob = service.predict(
            {
                "transaction_amount": 4500.0,
                "time_of_day_hour": 14,
                "num_transactions_1h": 1,
                "avg_transaction_7d": 500.0,
                "location_risk_score": 0.85,
            }
        )
        assert is_fraud is True
        assert prob == 0.9

    def test_predict_detects_no_fraud(self):
        with patch("app.services.fraud_service.mlflow.sklearn.load_model") as mock_load:
            mock_model = MagicMock()
            mock_model.predict.return_value = np.array([0])
            mock_model.predict_proba.return_value = np.array([[0.85, 0.15]])
            mock_load.return_value = mock_model

            from app.services.fraud_service import FraudDetectionService

            service = FraudDetectionService()
            is_fraud, prob = service.predict(
                {
                    "transaction_amount": 50.0,
                    "time_of_day_hour": 10,
                    "num_transactions_1h": 0,
                    "avg_transaction_7d": 100.0,
                    "location_risk_score": 0.2,
                }
            )
            assert is_fraud is False
            assert prob == 0.15

    def test_predict_uses_correct_feature_order(self):
        from app.services.fraud_service import FraudDetectionService

        service = FraudDetectionService()
        _ = service.model
        mock_model = service._model
        service.predict(
            {
                "location_risk_score": 0.3,
                "avg_transaction_7d": 200.0,
                "num_transactions_1h": 3,
                "time_of_day_hour": 12,
                "transaction_amount": 150.0,
            }
        )
        call_args = mock_model.predict_proba.call_args[0][0]
        expected_cols = [
            "transaction_amount",
            "time_of_day_hour",
            "num_transactions_1h",
            "avg_transaction_7d",
            "location_risk_score",
        ]
        assert list(call_args.columns) == expected_cols

    def test_predict_falls_back_to_heuristic_on_model_error(self):
        from app.services.fraud_service import FraudDetectionService

        service = FraudDetectionService()
        service._model = MagicMock()
        service._model.predict_proba.side_effect = ValueError("No proba")
        is_fraud, prob = service.predict(
            {
                "transaction_amount": 4500.0,
                "time_of_day_hour": 2,
                "num_transactions_1h": 8,
                "avg_transaction_7d": 500.0,
                "location_risk_score": 0.9,
            }
        )
        assert isinstance(is_fraud, bool)
        assert isinstance(prob, float)

    def test_get_fraud_service_returns_singleton(self):
        from app.services.fraud_service import get_fraud_service

        service1 = get_fraud_service()
        service2 = get_fraud_service()
        assert service1 is service2

    def test_model_loaded_lazily(self):
        with patch("app.services.fraud_service.mlflow.sklearn.load_model") as mock_load:
            from app.services.fraud_service import FraudDetectionService

            service = FraudDetectionService()
            assert service._model is None
            _ = service.model
            assert service._model is not None
            mock_load.assert_called_once()
