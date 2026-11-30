from fastapi import APIRouter

from backend.app.services.model_service import NeuroShieldModelService

router = APIRouter(
    prefix="/model",
    tags=["Model"]
)

model_service = NeuroShieldModelService()


@router.get("/status")
def model_status():
    return model_service.status()
