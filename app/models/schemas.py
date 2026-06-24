from pydantic import BaseModel, Field


class FraudPredictionRequest(BaseModel):
    transaction_amount: float = Field(..., gt=0, description="Amount of the transaction")
    time_of_day_hour: int = Field(..., ge=0, le=23, description="Hour of the day (0-23)")
    num_transactions_1h: int = Field(..., ge=0, description="Number of transactions in the last hour")
    avg_transaction_7d: float = Field(..., gt=0, description="Average transaction amount in the last 7 days")
    location_risk_score: float = Field(..., ge=0, le=1, description="Risk score associated with the transaction location")


class FraudPredictionResponse(BaseModel):
    is_fraud: bool = Field(..., description="True if the transaction is detected as fraud, False otherwise")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probability of fraud for the transaction")
