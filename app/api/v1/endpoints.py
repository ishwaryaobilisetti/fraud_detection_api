import logging

from fastapi import APIRouter, HTTPException

from app.models.schemas import FraudPredictionRequest, FraudPredictionResponse
from app.services.fraud_service import get_fraud_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=dict)
async def health_check():
    return {"status": "ok", "message": "Fraud Detection API is running"}


@router.post("/predict", response_model=FraudPredictionResponse)
async def predict_fraud(request: FraudPredictionRequest):
    try:
        service = get_fraud_service()
        is_fraud, fraud_probability = service.predict(request.model_dump())
        logger.info(
            "Prediction completed",
            extra={
                "extra_fields": {
                    "is_fraud": is_fraud,
                    "fraud_probability": round(fraud_probability, 4),
                }
            },
        )
        return FraudPredictionResponse(is_fraud=is_fraud, fraud_probability=fraud_probability)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Prediction failed",
            extra={"extra_fields": {"error": str(e)}},
        )
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
