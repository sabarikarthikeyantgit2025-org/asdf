from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.database import PredictionRecord
from backend.app.database_dependency import get_db


router = APIRouter(
    prefix="/history",
    tags=["Prediction History"],
)


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    predicted_class_index: int
    predicted_class: str
    confidence: float
    anomaly_score: float
    risk_level: str
    anomaly_level: str
    classification_malicious: bool
    risk_reason: str


class HistoryResponse(BaseModel):
    total_records: int
    records: List[HistoryItem]


@router.get(
    "",
    response_model=HistoryResponse,
)
def get_prediction_history(
    limit: int = 50,
    db: Session = Depends(get_db),
):
    limit = max(1, min(limit, 100))

    records = (
        db.query(PredictionRecord)
        .order_by(PredictionRecord.id.desc())
        .limit(limit)
        .all()
    )

    items = [
        HistoryItem(
            id=record.id,
            created_at=record.created_at,
            predicted_class_index=record.predicted_class_index,
            predicted_class=record.predicted_class,
            confidence=record.confidence,
            anomaly_score=record.anomaly_score,
            risk_level=record.risk_level,
            anomaly_level=record.anomaly_level,
            classification_malicious=record.classification_malicious,
            risk_reason=record.risk_reason,
        )
        for record in records
    ]

    return HistoryResponse(
        total_records=len(items),
        records=items,
    )
