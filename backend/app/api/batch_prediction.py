import io

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.schemas.batch_prediction import (
    BatchPredictionItem,
    BatchPredictionResponse,
)
from backend.app.services.model_service import NeuroShieldModelService
from backend.app.services.risk_service import RiskScoringService


router = APIRouter(prefix="/predict", tags=["Batch Prediction"])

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
    "/batch",
    response_model=BatchPredictionResponse,
)
async def predict_batch(
    file: UploadFile = File(...),
):
    """
    Run batch predictions on a CSV file.

    The CSV must contain exactly the 78 CICIDS2017
    model features in the frozen checkpoint feature order.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A CSV file is required.",
        )

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported.",
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty.",
            )

        dataframe = pd.read_csv(io.BytesIO(contents))

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to read CSV file: {exc}",
        ) from exc

    model_service = NeuroShieldModelService()
    risk_service = RiskScoringService()

    expected_features = model_service.feature_names

    missing_features = [
        feature
        for feature in expected_features
        if feature not in dataframe.columns
    ]

    extra_features = [
        column
        for column in dataframe.columns
        if column not in expected_features
    ]

    if missing_features or extra_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "CSV feature schema does not match the frozen CICIDS2017 model.",
                "expected_feature_count": len(expected_features),
                "actual_column_count": len(dataframe.columns),
                "missing_features": missing_features,
                "extra_columns": extra_features,
            },
        )

    dataframe = dataframe[expected_features]

    if dataframe.empty:
        raise HTTPException(
            status_code=400,
            detail="The CSV contains no data rows.",
        )

    predictions = []
    failed_rows = 0

    for row_index, row in dataframe.iterrows():

        try:
            features = pd.to_numeric(
                row,
                errors="raise",
            ).tolist()

            result = model_service.predict(features)

            predicted_index = result["predicted_class_index"]

            if not 0 <= predicted_index < len(CICIDS2017_CLASSES):
                raise ValueError(
                    f"Invalid predicted class index: {predicted_index}"
                )

            predicted_class = CICIDS2017_CLASSES[predicted_index]

            risk = risk_service.calculate_risk(
                predicted_class=predicted_class,
                confidence=result["confidence"],
                anomaly_score=result["anomaly_score"],
            )

            predictions.append(
                BatchPredictionItem(
                    row_index=int(row_index),
                    predicted_class_index=predicted_index,
                    predicted_class=predicted_class,
                    confidence=result["confidence"],
                    anomaly_score=result["anomaly_score"],
                    risk_level=risk["risk_level"],
                    anomaly_level=risk["anomaly_level"],
                    classification_malicious=risk[
                        "classification_malicious"
                    ],
                    risk_reason=risk["reason"],
                )
            )

        except Exception:
            failed_rows += 1

    return BatchPredictionResponse(
        total_rows=len(dataframe),
        successful_rows=len(predictions),
        failed_rows=failed_rows,
        predictions=predictions,
    )
