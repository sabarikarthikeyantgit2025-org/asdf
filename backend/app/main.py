from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.model import router as model_router
from backend.app.api.prediction import router as prediction_router
from backend.app.api.batch_prediction import router as batch_prediction_router
from backend.app.api.history import router as history_router
from backend.app.api.admin import router as admin_router

app = FastAPI(
    title="NeuroShield API",
    version="1.0.0",
    description="NeuroShield cybersecurity detection API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(model_router)
app.include_router(prediction_router)
app.include_router(batch_prediction_router)
app.include_router(history_router)
app.include_router(admin_router)


@app.get("/")
def root():
    return {
        "project": "NeuroShield",
        "status": "running",
        "version": "1.0.0",
    }

