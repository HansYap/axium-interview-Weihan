from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.schemas import CustomerFeatures


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "bank_marketing_model.pkl"
DATA_PATH = ROOT_DIR / "data" / "bank.csv"


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH, data_path: Path = DATA_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run scripts/train_model.py first."
            )

        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.feature_columns: list[str] = artifact["feature_columns"]
        self.categorical_features: list[str] = artifact["categorical_features"]
        self.numeric_features: list[str] = artifact["numeric_features"]
        self.prediction_mapping: dict[int, str] = artifact["prediction_mapping"]
        self.categorical_options = self._load_categorical_options(data_path)

    def _load_categorical_options(self, data_path: Path) -> dict[str, list[str]]:
        if not data_path.exists():
            return {feature: [] for feature in self.categorical_features}

        df = pd.read_csv(data_path, sep=";")
        options: dict[str, list[str]] = {}

        for feature in self.categorical_features:
            values = df[feature].dropna().astype(str).str.strip().str.lower().unique()
            options[feature] = sorted(values.tolist())

        return options

    def get_feature_metadata(self) -> dict[str, Any]:
        return {
            "feature_columns": self.feature_columns,
            "categorical_features": self.categorical_features,
            "numeric_features": self.numeric_features,
            "categorical_options": self.categorical_options,
        }

    def predict(self, customer: CustomerFeatures) -> dict[str, Any]:
        payload = customer.model_dump()
        row = pd.DataFrame([payload], columns=self.feature_columns)

        prediction_code = int(self.model.predict(row)[0])
        prediction_label = self.prediction_mapping[prediction_code].title()

        probability = {"no": 0.0, "yes": 0.0}
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(row)[0]
            classes = [int(label) for label in self.model.classes_]
            probability = {
                self.prediction_mapping[class_code]: round(float(prob), 4)
                for class_code, prob in zip(classes, probabilities, strict=True)
            }

        return {
            "prediction": prediction_label,
            "prediction_code": prediction_code,
            "probability": probability,
        }


@lru_cache(maxsize=1)
def get_model_service() -> ModelService:
    return ModelService()
