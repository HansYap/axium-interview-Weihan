from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 30,
                "job": "management",
                "marital": "married",
                "education": "tertiary",
                "default": "no",
                "balance": 1476,
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "day": 3,
                "month": "jun",
                "duration": 199,
                "campaign": 4,
                "pdays": -1,
                "previous": 0,
                "poutcome": "unknown",
            }
        }
    )

    age: int = Field(..., ge=0)
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int = Field(..., ge=1, le=31)
    month: str
    duration: int = Field(..., ge=0)
    campaign: int = Field(..., ge=0)
    pdays: int
    previous: int = Field(..., ge=0)
    poutcome: str

    @field_validator(
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "poutcome",
        mode="before",
    )
    @classmethod
    def normalize_text(cls, value: object) -> str:
        if value is None:
            raise ValueError("Value is required.")

        normalized = str(value).strip().lower()
        if not normalized:
            raise ValueError("Value cannot be empty.")

        return normalized


class PredictionResponse(BaseModel):
    prediction: str
    prediction_code: int
    probability: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class FeatureMetadata(BaseModel):
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    categorical_options: dict[str, list[str]]
