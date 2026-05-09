"""
Smoke tests for the FastAPI inference server.
Uses FastAPI TestClient — no running server required.

Run locally:
    cd mlops/api
    MODELS_DIR=../../models pytest test_api.py -v
"""

import os
import pytest
from pathlib import Path

# Point to the models dir at repo root before importing the app
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("MODELS_DIR", str(REPO_ROOT / "models"))

from fastapi.testclient import TestClient
from main import app, models

client = TestClient(app)


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models_loaded():
    r = client.get("/health")
    assert r.json()["models_loaded"] > 0, "No models loaded — check MODELS_DIR"


def test_root_lists_models():
    r = client.get("/")
    assert r.status_code == 200
    assert "models_loaded" in r.json()


def test_benchmark_returns_data():
    r = client.get("/benchmark")
    assert r.status_code == 200
    data = r.json()
    assert "models" in data
    assert len(data["models"]) > 0


def test_classes_endpoint():
    r = client.get("/classes")
    assert r.status_code == 200
    assert r.json()["count"] == 4


def test_metrics_structure():
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "uptime_seconds" in data
    assert "total_predictions" in data
    assert "per_model" in data


@pytest.mark.parametrize("model_name", list(models.keys()))
def test_predict_single_all_models(model_name):
    r = client.post("/predict", json={
        "front_distance": 1.5,
        "left_distance":  0.7,
        "model":          model_name,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["action"] in ["Move-Forward", "Sharp-Right-Turn", "Slight-Left-Turn", "Slight-Right-Turn"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["inference_ms"] >= 0.0


def test_predict_batch():
    r = client.post("/predict/batch", json={
        "samples": [[1.5, 0.7], [0.3, 0.4], [2.0, 1.2]],
        "model":   "Random Forest",
    })
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3


def test_predict_unknown_model_returns_404():
    r = client.post("/predict", json={
        "front_distance": 1.0,
        "left_distance":  0.5,
        "model":          "NonExistentModel",
    })
    assert r.status_code == 404


def test_predict_batch_wrong_shape_returns_422():
    r = client.post("/predict/batch", json={
        "samples": [[1.5, 0.7, 9.9]],   # 3 values instead of 2
        "model":   "Random Forest",
    })
    assert r.status_code == 422
