from typing import List

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: List[float] = Field(
        ...,
        description="Exactly 78 CICIDS2017 numeric features in model feature order"
    )


class PredictionResponse(BaseModel):
    predicted_class_index: int
    predicted_class: str
    confidence: float
    anomaly_score: float
    risk_level: str
    anomaly_level: str
    classification_malicious: bool
    risk_reason: str
