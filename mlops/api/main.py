"""
FastAPI Inference Server — ANN-Guided Wall-Following Robot
==========================================================
Endpoints:
  GET  /              — welcome
  GET  /health        — health check
  GET  /models        — list loaded models + metadata
  GET  /benchmark     — full benchmark table as JSON
  GET  /metrics       — inference counts, latency stats, uptime
  POST /predict       — single sample prediction
  POST /predict/batch — batch prediction
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR     = Path(os.getenv("MODELS_DIR", "/app/models"))
BENCHMARK_PATH = MODELS_DIR / "benchmark_results.csv"

MODEL_FILES = {
    "MLP":               "mlp_pipeline.pkl",
    "Random Forest":     "random_forest_pipeline.pkl",
    "SVM":               "svm_pipeline.pkl",
    "Gradient Boosting": "gradient_boosting_pipeline.pkl",
}

CLASS_NAMES = ["Move-Forward", "Sharp-Right-Turn", "Slight-Left-Turn", "Slight-Right-Turn"]

# ── Load models at startup ─────────────────────────────────────────────────────
models        = {}
label_encoder = None

for name, fname in MODEL_FILES.items():
    path = MODELS_DIR / fname
    if path.exists():
        models[name] = joblib.load(path)

le_path = MODELS_DIR / "label_encoder.pkl"
if le_path.exists():
    label_encoder = joblib.load(le_path)
    CLASS_NAMES = list(label_encoder.classes_)

# ── In-memory metrics ──────────────────────────────────────────────────────────
SERVER_START = time.time()
_inference_count   = defaultdict(int)    # model_name -> total predictions served
_total_latency_ms  = defaultdict(float)  # model_name -> cumulative latency
_request_count     = {"predict": 0, "predict_batch": 0}

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Wall-Following Robot — ML Inference API",
    description=(
        "REST API for the ANN-guided autonomous wall-following robot.\n\n"
        "Send ultrasonic sensor readings and receive the predicted navigation "
        "action with confidence scores.\n\n"
        "**Project:** AI 2002 · Umer Iqbal (i242528) · NUCES Islamabad"
    ),
    version="1.0.0",
    contact={"name": "Umer Iqbal", "email": "i242528@isb.nu.edu.pk"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic schemas ───────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    front_distance: float = Field(..., ge=0.0, le=10.0, example=1.5,
                                  description="Front ultrasonic sensor reading (metres)")
    left_distance:  float = Field(..., ge=0.0, le=10.0, example=0.7,
                                  description="Left ultrasonic sensor reading (metres)")
    model:          str   = Field("Random Forest", example="Random Forest",
                                  description="Model to use for inference")

class PredictResponse(BaseModel):
    model:           str
    action:          str
    confidence:      float
    probabilities:   dict
    inference_ms:    float
    front_distance:  float
    left_distance:   float

class BatchRequest(BaseModel):
    samples: List[List[float]] = Field(
        ..., example=[[1.5, 0.7], [0.4, 0.5], [2.1, 0.8]],
        description="List of [front_distance, left_distance] pairs"
    )
    model:   str = Field("Random Forest", example="Random Forest")

class BatchResponse(BaseModel):
    model:        str
    count:        int
    total_ms:     float
    predictions:  List[dict]

# ── Helper ─────────────────────────────────────────────────────────────────────
def run_inference(model_name: str, front: float, left: float):
    if model_name not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {list(models.keys())}"
        )
    pipeline = models[model_name]
    x        = np.array([[front, left]], dtype=np.float32)

    t0        = time.perf_counter()
    pred_enc  = pipeline.predict(x)[0]
    pred_prob = pipeline.predict_proba(x)[0]
    elapsed   = (time.perf_counter() - t0) * 1000

    _inference_count[model_name]  += 1
    _total_latency_ms[model_name] += elapsed

    if label_encoder is not None:
        action = str(label_encoder.inverse_transform([pred_enc])[0])
    else:
        action = CLASS_NAMES[pred_enc] if pred_enc < len(CLASS_NAMES) else str(pred_enc)

    classes = label_encoder.classes_ if label_encoder else CLASS_NAMES
    probs   = {cls: round(float(p), 4) for cls, p in zip(classes, pred_prob)}

    return action, float(pred_prob.max()), probs, round(elapsed, 3)

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
def root():
    return {
        "project":     "ANN-Guided Wall-Following Robot",
        "phase":       "Phase 4 — MLOps",
        "student":     "Umer Iqbal (i242528)",
        "course":      "AI 2002 – Artificial Intelligence, NUCES Islamabad",
        "models_loaded": list(models.keys()),
        "docs":        "/docs",
    }


@app.get("/health", tags=["Info"])
def health():
    return {
        "status":        "ok",
        "models_loaded": len(models),
        "models":        list(models.keys()),
    }


@app.get("/models", tags=["Info"])
def list_models():
    model_info = []
    benchmark  = None

    if BENCHMARK_PATH.exists():
        benchmark = pd.read_csv(BENCHMARK_PATH, index_col=0).to_dict(orient="index")

    for name in models:
        info = {"name": name, "status": "loaded"}
        if benchmark and name in benchmark:
            info.update(benchmark[name])
        model_info.append(info)

    return {"count": len(model_info), "models": model_info}


@app.get("/benchmark", tags=["Info"])
def get_benchmark():
    if not BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark file not found. Run Phase 1 notebook first.")
    df = pd.read_csv(BENCHMARK_PATH, index_col=0)
    return {
        "models":  df.index.tolist(),
        "metrics": df.columns.tolist(),
        "data":    df.to_dict(orient="index"),
    }


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(req: PredictRequest):
    """
    Predict the navigation action for a single sensor reading.

    - **front_distance**: metres to obstacle directly ahead
    - **left_distance**: metres to wall on the left
    - **model**: which model to use (default: Random Forest)

    Returns the predicted action, confidence score, and per-class probabilities.
    """
    _request_count["predict"] += 1
    action, confidence, probs, ms = run_inference(
        req.model, req.front_distance, req.left_distance
    )
    return PredictResponse(
        model=req.model,
        action=action,
        confidence=round(confidence, 4),
        probabilities=probs,
        inference_ms=ms,
        front_distance=req.front_distance,
        left_distance=req.left_distance,
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Inference"])
def predict_batch(req: BatchRequest):
    """
    Predict navigation actions for multiple sensor readings at once.

    Each sample must be **[front_distance, left_distance]**.
    Returns a list of predictions in the same order as input.
    """
    _request_count["predict_batch"] += 1
    if req.model not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{req.model}' not found. Available: {list(models.keys())}"
        )

    pipeline = models[req.model]
    X        = np.array(req.samples, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] != 2:
        raise HTTPException(
            status_code=422,
            detail="Each sample must have exactly 2 values: [front_distance, left_distance]"
        )

    t0        = time.perf_counter()
    preds_enc = pipeline.predict(X)
    probs_all = pipeline.predict_proba(X)
    total_ms  = round((time.perf_counter() - t0) * 1000, 3)

    _inference_count[req.model]  += len(X)
    _total_latency_ms[req.model] += total_ms

    classes = label_encoder.classes_ if label_encoder else CLASS_NAMES
    results = []
    for i, (enc, prob_row) in enumerate(zip(preds_enc, probs_all)):
        action = str(label_encoder.inverse_transform([enc])[0]) if label_encoder else str(enc)
        results.append({
            "index":          i,
            "front_distance": float(X[i, 0]),
            "left_distance":  float(X[i, 1]),
            "action":         action,
            "confidence":     round(float(prob_row.max()), 4),
            "probabilities":  {cls: round(float(p), 4) for cls, p in zip(classes, prob_row)},
        })

    return BatchResponse(
        model=req.model,
        count=len(results),
        total_ms=total_ms,
        predictions=results,
    )


@app.get("/metrics", tags=["Info"])
def get_metrics():
    """
    Runtime inference metrics — counts, latency averages, and server uptime.
    Resets when the container restarts (in-memory only).
    """
    uptime_s = round(time.time() - SERVER_START, 1)
    per_model = {}
    for name in models:
        count = _inference_count[name]
        per_model[name] = {
            "inference_count":   count,
            "avg_latency_ms":    round(_total_latency_ms[name] / count, 4) if count else 0.0,
            "total_latency_ms":  round(_total_latency_ms[name], 3),
        }
    return {
        "uptime_seconds":        uptime_s,
        "total_predictions":     sum(_inference_count.values()),
        "requests": {
            "predict_single":    _request_count["predict"],
            "predict_batch":     _request_count["predict_batch"],
        },
        "per_model": per_model,
    }


@app.get("/classes", tags=["Info"])
def get_classes():
    return {"classes": CLASS_NAMES, "count": len(CLASS_NAMES)}
