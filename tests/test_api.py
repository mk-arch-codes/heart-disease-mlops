from tests.conftest import SAMPLE


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_patient(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["confidence"] <= 1
    assert body["risk_band"] in ("low", "medium", "high")


def test_predict_accepts_missing_ca_and_thal(client):
    patient = {k: v for k, v in SAMPLE.items() if k not in ("ca", "thal")}
    assert client.post("/predict", json=patient).status_code == 200


def test_predict_rejects_bad_input(client):
    assert client.post("/predict", json={**SAMPLE, "age": 500}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "cp": 9}).status_code == 422
    assert client.post("/predict", json={"age": 50}).status_code == 422


def test_metrics_count_predictions(client):
    client.post("/predict", json=SAMPLE)
    text = client.get("/metrics").text
    assert "heart_predictions_total" in text
    assert 'handler="/predict"' in text
