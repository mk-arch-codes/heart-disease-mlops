import numpy as np
from sklearn.ensemble import RandomForestClassifier

from heart.config import FEATURES, TARGET
from heart.pipeline import build_pipeline
from heart.predict import predict_one, risk_band
from heart.train import pick_threshold
from tests.conftest import SAMPLE


def test_pipeline_fills_missing_values_and_predicts_probabilities(df):
    X = df[FEATURES].copy()
    X.loc[:5, ["ca", "thal", "chol"]] = np.nan
    pipe = build_pipeline(RandomForestClassifier(n_estimators=10, random_state=0))
    proba = pipe.fit(X, df[TARGET]).predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_pipeline_learns_something(bundle, df):
    acc = (bundle["pipeline"].predict(df[FEATURES]) == df[TARGET]).mean()
    assert acc > 0.75


def test_pick_threshold_reaches_target_recall():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.3, 0.5, 0.7, 0.8, 0.8, 0.9, 0.9, 0.95, 0.95, 0.99])
    t = pick_threshold(y, p, 0.9)
    assert ((p >= t) & (y == 1)).sum() / y.sum() >= 0.9
    assert t == 0.5  # highest cut-off that still keeps 9 of 10 sick patients


def test_risk_band_edges():
    assert risk_band(0.39, 0.4) == "low"
    assert risk_band(0.4, 0.4) == "medium"
    assert risk_band(0.75, 0.4) == "high"


def test_predict_one_output(bundle):
    out = predict_one(bundle, SAMPLE)
    assert out["prediction"] in (0, 1)
    p = out["probability_of_disease"]
    assert out["confidence"] == (p if out["prediction"] else round(1 - p, 4))
    assert out["prediction"] == int(p >= bundle["threshold"])
    assert out["risk_band"] in ("low", "medium", "high")
