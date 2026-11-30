"""HTTP API for the heart-disease model.

Run: uvicorn heart.api:app --port 8000
"""

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field

from heart.config import MODEL_PATH
from heart.predict import load_bundle, predict_one

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("heart.api")

PREDICTIONS = Counter(
    "heart_predictions_total", "Predictions served, by risk band", ["risk_band", "model_version"]
)


class Patient(BaseModel):
    """One patient's values, using the UCI column names. Ranges reject typos, not rare cases."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 63,
                "sex": 1,
                "cp": 1,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 3,
                "ca": 0,
                "thal": 6,
            }  # fmt: skip
        }
    )

    age: int = Field(ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(description="Chest pain type (1-4)")
    trestbps: float = Field(ge=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Resting ECG result (0-2)")
    thalach: float = Field(ge=50, le=250, description="Max heart rate achieved")
    exang: Literal[0, 1] = Field(description="Exercise-induced angina")
    oldpeak: float = Field(ge=-5, le=10, description="ST depression from exercise")
    slope: Literal[1, 2, 3] = Field(description="Slope of peak exercise ST segment")
    ca: int | None = Field(default=None, ge=0, le=3, description="Major vessels coloured (0-3)")
    thal: Literal[3, 6, 7] | None = Field(
        default=None, description="3 normal, 6 fixed, 7 reversible defect"
    )


class Prediction(BaseModel):
    prediction: Literal[0, 1]
    label: str
    probability_of_disease: float
    confidence: float
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    model: str
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle(MODEL_PATH)
    log.info(json.dumps({"event": "model_loaded", "version": app.state.bundle["version"]}))
    yield


app = FastAPI(title="Heart Disease Risk API", version="1.0.0", lifespan=lifespan)
Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(app)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info(
        json.dumps(
            {
                "event": "request",
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - start) * 1000, 2),
                "client": request.client.host if request.client else None,
            }
        )
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": app.state.bundle["version"]}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> dict:
    result = predict_one(app.state.bundle, patient.model_dump())
    PREDICTIONS.labels(result["risk_band"], result["model_version"]).inc()
    log.info(json.dumps({"event": "prediction", **result}))  # outcome only, no patient values
    return result
