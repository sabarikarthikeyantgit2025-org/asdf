from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel
import os
import secrets

router = APIRouter(prefix="/admin", tags=["admin"])

ADMIN_USERNAME = os.getenv("NEUROSHIELD_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("NEUROSHIELD_ADMIN_PASSWORD", "NeuroShield@2026")

_active_tokens = set()


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/login")
def admin_login(request: LoginRequest):
    if (
        not secrets.compare_digest(request.username, ADMIN_USERNAME)
        or not secrets.compare_digest(request.password, ADMIN_PASSWORD)
    ):
        raise HTTPException(status_code=401, detail="Invalid admin credentials")

    token = secrets.token_urlsafe(32)
    _active_tokens.add(token)

    return {
        "authenticated": True,
        "role": "admin",
        "token": token,
    }


def require_admin(authorization: str | None):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Admin authentication required")

    token = authorization[7:].strip()

    if token not in _active_tokens:
        raise HTTPException(status_code=401, detail="Invalid or expired admin session")

    return True


@router.post("/logout")
def admin_logout(authorization: str | None = Header(default=None)):
    require_admin(authorization)

    token = authorization[7:].strip()
    _active_tokens.discard(token)

    return {
        "authenticated": False,
        "message": "Admin session ended",
    }


@router.get("/status")
def admin_status(authorization: str | None = Header(default=None)):
    require_admin(authorization)

    return {
        "authenticated": True,
        "role": "admin",
        "access": "protected",
    }


@router.get("/model-results")
def admin_model_results(authorization: str | None = Header(default=None)):
    require_admin(authorization)

    return {
        "project": "NeuroShield",
        "access": "admin",
        "mode": "read-only",
        "training": False,
        "checkpoint_modification": False,
        "dataset_modification": False,
        "models": [
            {
                "version": "V1",
                "dataset": "CICIDS2017",
                "architecture": "CNN + Autoencoder",
                "validation_f1": 0.5625539858112535,
                "status": "Active",
            },
            {
                "version": "V2",
                "dataset": "CICIDS2018",
                "architecture": "CNN + Autoencoder",
                "validation_f1": 0.7674911722487141,
                "status": "Archived",
            },
            {
                "version": "V3",
                "dataset": "CICIoT2023",
                "architecture": "CNN + Autoencoder",
                "validation_f1": 0.6783625864816897,
                "status": "Archived",
            },
            {
                "version": "V4",
                "dataset": "UNSW-NB15",
                "architecture": "CNN + Autoencoder",
                "validation_f1": 0.2995012460239207,
                "status": "Archived",
            },
            {
                "version": "V5",
                "dataset": "Zero-Day Experiment",
                "architecture": "MLP Autoencoder",
                "validation_f1": None,
                "status": "Experimental",
            },
            {
                "version": "V6",
                "dataset": "Zero-Day Experiment",
                "architecture": "MLP Classifier",
                "validation_f1": None,
                "status": "Experimental",
            },
            {
                "version": "V7",
                "dataset": "Zero-Day Experiment",
                "architecture": "Random Forest",
                "validation_f1": None,
                "status": "Experimental",
            },
        ],
    }
