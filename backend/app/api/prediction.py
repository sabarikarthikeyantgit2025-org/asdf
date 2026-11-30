from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import PredictionRecord
from backend.app.database_dependency import get_db
from backend.app.schemas.prediction import PredictionRequest, PredictionResponse
from backend.app.services.model_service import NeuroShieldModelService
from backend.app.services.risk_service import RiskScoringService


router = APIRouter(prefix="/predict", tags=["Prediction"])

CICIDS2017_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack – Brute Force",
    "Web Attack – Sql Injection",
    "Web Attack – XSS",
]


@router.post(
    "",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
):
    model_service = NeuroShieldModelService()
    risk_service = RiskScoringService()

    try:
        result = model_service.predict(request.features)

        predicted_index = result["predicted_class_index"]

        if not 0 <= predicted_index < len(CICIDS2017_CLASSES):
            raise ValueError(
                f"Invalid predicted class index: {predicted_index}"
            )

        predicted_class = CICIDS2017_CLASSES[predicted_index]

        confidence = result["confidence"]
        anomaly_score = result["anomaly_score"]

        risk = risk_service.calculate_risk(
            predicted_class=predicted_class,
            confidence=confidence,
            anomaly_score=anomaly_score,
        )

        record = PredictionRecord(
            predicted_class_index=predicted_index,
            predicted_class=predicted_class,
            confidence=confidence,
            anomaly_score=anomaly_score,
            risk_level=risk["risk_level"],
            anomaly_level=risk["anomaly_level"],
            classification_malicious=risk[
                "classification_malicious"
            ],
            risk_reason=risk["reason"],
        )

        db.add(record)
        db.commit()

        return PredictionResponse(
            predicted_class_index=predicted_index,
            predicted_class=predicted_class,
            confidence=confidence,
            anomaly_score=anomaly_score,
            risk_level=risk["risk_level"],
            anomaly_level=risk["anomaly_level"],
            classification_malicious=risk[
                "classification_malicious"
            ],
            risk_reason=risk["reason"],
        )

    except ValueError as exc:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc
