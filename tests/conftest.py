import json
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from heart.config import FEATURES, TARGET
from heart.data import load_processed
from heart.pipeline import build_pipeline

SAMPLE = json.loads((Path(__file__).parent / "sample_patient.json").read_text())


@pytest.fixture(scope="session")
def df():
    return load_processed()


@pytest.fixture(scope="session")
def bundle(df):
    """A quickly trained model so tests do not depend on `make train` having run."""
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(df[FEATURES], df[TARGET])
    return {"pipeline": pipe, "threshold": 0.4, "model_name": "test-lr", "version": "test"}


@pytest.fixture
def client(bundle, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import heart.api

    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setattr(heart.api, "MODEL_PATH", path)
    with TestClient(heart.api.app) as c:
        yield c
