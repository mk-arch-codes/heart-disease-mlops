"""Load the saved model and score patients. Used by the API and from the command line.

Run: python -m heart.predict path/to/patient.json
"""

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from heart.config import FEATURES, MODEL_PATH

HIGH_RISK_FROM = 0.75  # probability at or above this is "high" risk


def load_bundle(path: Path = MODEL_PATH) -> dict[str, Any]:
    """The saved file is a dict: pipeline, threshold, model_name, version, metrics."""
    return joblib.load(path)


def risk_band(probability: float, threshold: float) -> str:
    if probability < threshold:
        return "low"
    return "high" if probability >= HIGH_RISK_FROM else "medium"


def predict_one(bundle: dict[str, Any], patient: dict[str, Any]) -> dict[str, Any]:
    row = pd.DataFrame([patient], columns=FEATURES)
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = bundle["threshold"]
    prediction = int(probability >= threshold)
    return {
        "prediction": prediction,
        "label": "heart disease" if prediction else "no heart disease",
        "probability_of_disease": round(probability, 4),
        "confidence": round(probability if prediction else 1 - probability, 4),
        "risk_band": risk_band(probability, threshold),
        "threshold": threshold,
        "model": bundle["model_name"],
        "model_version": bundle["version"],
    }


if __name__ == "__main__":
    patient = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(predict_one(load_bundle(), patient), indent=2))
