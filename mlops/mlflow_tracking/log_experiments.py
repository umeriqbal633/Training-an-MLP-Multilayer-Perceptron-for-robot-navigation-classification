"""
log_experiments.py
==================
Loads all 4 Phase 1 trained models and logs their metrics,
parameters, and artifacts to MLflow.

Run once after Phase 1 to populate the MLflow experiment tracker:
    python log_experiments.py

Then view results at: http://localhost:5000
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
from sklearn.preprocessing import label_binarize

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR  = Path(os.getenv("MODELS_DIR",  "/app/models"))
DATA_PATH   = Path(os.getenv("DATA_PATH",   "/app/data/wall_following_2sensor.csv"))
MLFLOW_URI  = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT  = "wall-following-robot-ANN"
SEED        = 42

MODEL_FILES = {
    "MLP":               "mlp_pipeline.pkl",
    "Random Forest":     "random_forest_pipeline.pkl",
    "SVM":               "svm_pipeline.pkl",
    "Gradient Boosting": "gradient_boosting_pipeline.pkl",
}

# ── Setup MLflow ──────────────────────────────────────────────────────────────
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)

# ── Load dataset ──────────────────────────────────────────────────────────────
print(f"Loading dataset from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
feature_cols = df.columns[:-1].tolist()
target_col   = df.columns[-1]

le_path = MODELS_DIR / "label_encoder.pkl"
le      = joblib.load(le_path) if le_path.exists() else None

X = df[feature_cols].values
y = le.transform(df[target_col].values) if le else df[target_col].values
class_names = le.classes_ if le else sorted(df[target_col].unique())
n_classes   = len(class_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
print(f"Dataset: {len(df)} samples | {len(feature_cols)} features | {n_classes} classes\n")

# ── Log each model ─────────────────────────────────────────────────────────────
for model_name, fname in MODEL_FILES.items():
    model_path = MODELS_DIR / fname
    if not model_path.exists():
        print(f"[SKIP] {model_name} — file not found: {model_path}")
        continue

    print(f"[{model_name}] Loading and evaluating...")
    pipeline = joblib.load(model_path)

    # Inference
    t0        = time.perf_counter()
    y_pred    = pipeline.predict(X_test)
    y_prob    = pipeline.predict_proba(X_test)
    infer_ms  = (time.perf_counter() - t0) / len(X_test) * 1000

    # Metrics
    test_acc     = accuracy_score(y_test, y_pred)
    train_acc    = accuracy_score(y_train, pipeline.predict(X_train))
    macro_f1     = f1_score(y_test, y_pred, average="macro")
    weighted_f1  = f1_score(y_test, y_pred, average="weighted")
    roc_auc      = roc_auc_score(y_test_bin, y_prob, multi_class="ovr", average="macro")
    gap          = train_acc - test_acc
    cm           = confusion_matrix(y_test, y_pred)

    # Extract best params from GridSearch (stored in pipeline)
    params = {}
    clf = pipeline.named_steps.get("clf", pipeline.named_steps.get("mlp", None))
    if clf is not None:
        params = {k: str(v) for k, v in clf.get_params().items()
                  if not k.startswith("base_estimator")}

    # ── MLflow run ────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=model_name):

        # Tags
        mlflow.set_tags({
            "model_type":  model_name,
            "project":     "wall-following-robot",
            "student":     "Umer Iqbal (i242528)",
            "course":      "AI 2002",
            "phase":       "Phase 1 — ML Core",
            "dataset":     DATA_PATH.name,
            "n_samples":   len(df),
            "n_features":  len(feature_cols),
            "n_classes":   n_classes,
        })

        # Parameters
        mlflow.log_params(params)
        mlflow.log_params({
            "features":    ", ".join(feature_cols),
            "classes":     ", ".join(class_names),
            "test_size":   0.20,
            "random_seed": SEED,
        })

        # Metrics
        mlflow.log_metrics({
            "train_accuracy":    round(train_acc,   4),
            "test_accuracy":     round(test_acc,    4),
            "train_test_gap":    round(gap,         4),
            "macro_f1":          round(macro_f1,    4),
            "weighted_f1":       round(weighted_f1, 4),
            "roc_auc_ovr":       round(roc_auc,     4),
            "inference_ms_per_sample": round(infer_ms, 4),
        })

        # Log per-class F1
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
        for cls in class_names:
            safe_cls = cls.replace(" ", "_").replace("-", "_")
            mlflow.log_metric(f"f1_{safe_cls}", round(report[cls]["f1-score"], 4))

        # Save confusion matrix as CSV artifact
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        cm_path = f"/tmp/{model_name.replace(' ', '_')}_confusion_matrix.csv"
        cm_df.to_csv(cm_path)
        mlflow.log_artifact(cm_path, "confusion_matrices")

        # Log the sklearn model
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=f"wall_follower_{model_name.replace(' ', '_').lower()}",
        )

        print(f"  Test Acc={test_acc*100:.2f}%  F1={macro_f1:.4f}  AUC={roc_auc:.4f}  ✅ Logged")

print(f"\nAll experiments logged to MLflow at {MLFLOW_URI}")
print(f"Open the MLflow UI: http://localhost:5000")
