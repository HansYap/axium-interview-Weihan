from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "bank.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "bank_marketing_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
RANDOM_STATE = 42
MIN_ACCURACY = 0.75


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH, sep=";")

    if "y" not in df.columns:
        raise ValueError("Expected target column 'y' in the dataset.")

    features = df.drop(columns=["y"])
    target = df["y"].map({"no": 0, "yes": 1})

    if target.isna().any():
        raise ValueError("Target column contains values other than 'yes' or 'no'.")

    return features, target.astype(int)


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    categorical_features = features.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_features = features.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["no", "yes"],
            output_dict=True,
            zero_division=0,
        ),
    }

    return metrics


def save_artifacts(model: Pipeline, features: pd.DataFrame, metrics: dict) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    categorical_features = features.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_features = features.select_dtypes(exclude=["object", "string"]).columns.tolist()

    artifact = {
        "model": model,
        "feature_columns": features.columns.tolist(),
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "target_mapping": {"no": 0, "yes": 1},
        "prediction_mapping": {0: "no", 1: "yes"},
    }

    joblib.dump(artifact, MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def print_metrics(metrics: dict) -> None:
    print("\nModel evaluation")
    print("----------------")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 score:  {metrics['f1']:.4f}")
    print(f"Confusion matrix [[tn, fp], [fn, tp]]: {metrics['confusion_matrix']}")


def main() -> None:
    features, target = load_data()

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    model = build_pipeline(features)
    model.fit(x_train, y_train)

    metrics = evaluate_model(model, x_test, y_test)
    print_metrics(metrics)

    if metrics["accuracy"] < MIN_ACCURACY:
        raise RuntimeError(
            f"Model accuracy {metrics['accuracy']:.4f} is below required "
            f"{MIN_ACCURACY:.2f}."
        )

    save_artifacts(model, features, metrics)
    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
