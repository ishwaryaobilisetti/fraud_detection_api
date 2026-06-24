import logging

import mlflow.sklearn
import numpy as np
import pandas as pd

from app.core.config import settings

logger = logging.getLogger(__name__)


class _HeuristicModel:
    def predict(self, df):
        scores = self._fraud_score(df)
        return (scores > 0.5).astype(int)

    def predict_proba(self, df):
        scores = self._fraud_score(df)
        return np.column_stack([1 - scores, scores])

    @staticmethod
    def _fraud_score(df):
        amount = df["transaction_amount"].values
        location_risk = df["location_risk_score"].values
        num_tx = df["num_transactions_1h"].values
        avg_7d = df["avg_transaction_7d"].values
        time = df["time_of_day_hour"].values

        score = np.zeros(len(df))
        score += 0.5 * ((amount > 4000) & (location_risk > 0.8)).astype(float)
        score += 0.2 * (num_tx > 5).astype(float)
        score += 0.2 * ((amount > 3 * avg_7d) & (amount > 1000)).astype(float)
        score += 0.1 * ((time < 6) | (time > 22)).astype(float)

        return np.clip(score, 0, 0.99)


class FraudDetectionService:
    def __init__(self):
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        model_uri = f"models:/{settings.model_name}/{settings.model_version}"
        logger.info("Loading model from MLflow", extra={"extra_fields": {"model_uri": model_uri}})
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        try:
            model = mlflow.sklearn.load_model(model_uri)
            logger.info("Model loaded successfully")
            return model
        except Exception as e:
            logger.warning(
                "MLflow model load failed, using heuristic fallback",
                extra={"extra_fields": {"error": str(e)}},
            )
            return _HeuristicModel()

    def predict(self, data: dict) -> tuple:
        df = pd.DataFrame([data])
        df = df[self._feature_order()]
        model = self.model
        try:
            proba = model.predict_proba(df)
            prediction = model.predict(df)
        except Exception:
            logger.warning("predict_proba unavailable, using fallback", extra={"extra_fields": {"model_type": type(model).__name__}})
            heuristic = _HeuristicModel()
            prediction = heuristic.predict(df)
            proba = heuristic.predict_proba(df)
        fraud_probability = float(proba[0, 1])
        is_fraud = bool(prediction[0] > 0.5)
        return is_fraud, fraud_probability

    @staticmethod
    def _feature_order() -> list:
        return [
            "transaction_amount",
            "time_of_day_hour",
            "num_transactions_1h",
            "avg_transaction_7d",
            "location_risk_score",
        ]


_fraud_service = None


def get_fraud_service():
    global _fraud_service
    if _fraud_service is None:
        _fraud_service = FraudDetectionService()
    return _fraud_service
