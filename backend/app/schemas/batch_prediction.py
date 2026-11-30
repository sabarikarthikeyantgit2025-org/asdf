from typing import List
from pydantic import BaseModel


class BatchPredictionItem(BaseModel):
    row_index: int
    predicted_class_index: int
    predicted_class: str
    confidence: float
    anomaly_score: float
    risk_level: str
    anomaly_level: str
    classification_malicious: bool
    risk_reason: str


class BatchPredictionResponse(BaseModel):
    total_rows: int
    successful_rows: int
    failed_rows: int
    predictions: List[BatchPredictionItem]
