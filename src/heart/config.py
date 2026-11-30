"""Paths and column lists shared by every part of the project."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
RAW_PATH = ROOT / "data" / "raw" / "processed.cleveland.data"
PROCESSED_PATH = ROOT / "data" / "processed" / "heart.csv"

# Everything training writes lives under artifacts/ (git-ignored).
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACTS_DIR / "model" / "model.joblib"))
MLFLOW_URI = f"sqlite:///{ARTIFACTS_DIR / 'mlflow.db'}"
EXPERIMENT = "heart-disease"

RAW_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]  # fmt: skip
TARGET = "target"

# ca = number of major vessels (0-3): a count, so it is treated as a number.
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
