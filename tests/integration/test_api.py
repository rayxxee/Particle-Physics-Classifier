"""Integration tests for the FastAPI REST backend."""

from __future__ import annotations

import os

os.environ["TESTING"] = "1"

import pytest
from fastapi.testclient import TestClient

from src.serving.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient):
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert len(body["available_models"]) >= 6
    assert "X-Request-ID" in resp.headers
    assert "X-Process-Time" in resp.headers


def test_models_and_compare_endpoints(client: TestClient):
    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert models_data["count"] >= 6

    compare_resp = client.get("/v1/compare")
    assert compare_resp.status_code == 200
    compare_data = compare_resp.json()
    assert len(compare_data["leaderboard"]) >= 6
    assert "roc_curves" in compare_data


@pytest.mark.parametrize(
    "model_name", ["mlp", "xgboost", "lightgbm", "gnn", "transformer", "normalizing_flow"]
)
def test_predict_all_models(client: TestClient, model_name: str):
    payload = {"features": [0.5] * 28, "model": model_name}
    resp = client.post("/v1/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["label"] in ("signal", "background")
    assert body["model"] == model_name


def test_predict_batch_and_cache(client: TestClient):
    payload = {"events": [[0.2] * 28, [1.1] * 28], "model": "mlp"}
    resp = client.post("/v1/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 2
    assert len(body["latencies_ms"]) == 2

    # Second identical single predict should hit LRU cache
    single = {"features": [0.42] * 28, "model": "mlp"}
    r1 = client.post("/v1/predict", json=single).json()
    r2 = client.post("/v1/predict", json=single).json()
    assert r1["cached"] is False
    assert r2["cached"] is True


def test_predict_validation_422(client: TestClient):
    bad_len = client.post("/v1/predict", json={"features": [0.1, 0.2]})
    assert bad_len.status_code == 422

    bad_str = client.post("/v1/predict", json={"features": [0.0] * 27 + ["not_a_number"]})
    assert bad_str.status_code == 422

    bad_inf = client.post(
        "/v1/predict",
        content='{"features": [' + ",".join(["0.0"] * 27 + ["Infinity"]) + "]}",
        headers={"Content-Type": "application/json"},
    )
    assert bad_inf.status_code == 422


def test_explain_xgboost_and_transformer(client: TestClient):
    r_xgb = client.post(
        "/v1/explain", json={"features": [0.3] * 28, "model": "xgboost", "top_k": 5}
    )
    assert r_xgb.status_code == 200
    b_xgb = r_xgb.json()
    assert len(b_xgb["top_features"]) == 5
    assert len(b_xgb["physics_notes"]) >= 1
    assert len(b_xgb["shap_values"]) >= 28

    r_trf = client.post(
        "/v1/explain", json={"features": [0.3] * 28, "model": "transformer", "top_k": 4}
    )
    assert r_trf.status_code == 200
    b_trf = r_trf.json()
    assert b_trf["attention"] is not None
    assert "mean_attention" in b_trf["attention"]


def test_data_summary_and_monitoring_endpoints(client: TestClient):
    data_resp = client.get("/v1/data/summary")
    assert data_resp.status_code == 200
    data_body = data_resp.json()
    assert "histograms" in data_body
    assert "global_shap_importance" in data_body

    drift_resp = client.post("/v1/monitoring/check-drift")
    assert drift_resp.status_code == 200
    assert "data_drift" in drift_resp.json()

    mon_resp = client.get("/v1/monitoring/summary")
    assert mon_resp.status_code == 200
    assert "latency" in mon_resp.json()

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "inference_latency_seconds" in metrics_resp.text


def test_retrain_endpoint(client: TestClient):
    resp = client.post("/v1/retrain", json={"model": "mlp", "backend": "colab"})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    status_resp = client.get(f"/v1/retrain/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["job_id"] == job_id
