from __future__ import annotations

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.model_service import ModelService, get_model_service
from backend.schemas import (
    CustomerFeatures,
    FeatureMetadata,
    HealthResponse,
    PredictionResponse,
)


app = FastAPI(
    title="Bank Marketing Prediction API",
    description="Predicts whether a customer will subscribe to a term deposit.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Bank Marketing Prediction API",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health(service: ModelService = Depends(get_model_service)) -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=service.model is not None)


@app.get("/features", response_model=FeatureMetadata)
def features(service: ModelService = Depends(get_model_service)) -> FeatureMetadata:
    return FeatureMetadata(**service.get_feature_metadata())


@app.post("/predict", response_model=PredictionResponse)
def predict(
    customer: CustomerFeatures,
    service: ModelService = Depends(get_model_service),
) -> PredictionResponse:
    return PredictionResponse(**service.predict(customer))
