"""Shared helpers — model loading, prediction, data loading."""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')
DATA_PATH  = os.path.join(BASE_DIR, '..', 'data', 'wall_following_2sensor.csv')

MODEL_FILES = {
    'MLP':                'mlp_pipeline.pkl',
    'Random Forest':      'random_forest_pipeline.pkl',
    'SVM':                'svm_pipeline.pkl',
    'Gradient Boosting':  'gradient_boosting_pipeline.pkl',
}

CLASS_COLORS = {
    'Move-Forward':      '#00FF88',
    'Sharp-Right-Turn':  '#FF4B4B',
    'Slight-Left-Turn':  '#FFD700',
    'Slight-Right-Turn': '#00BFFF',
}

ACCENT  = '#00FF88'
BG_DARK = '#0E1117'
BG_CARD = '#1A1D27'


@st.cache_resource
def load_models():
    """Load all model pipelines from disk. Cached across reruns."""
    models = {}
    for name, fname in MODEL_FILES.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            models[name] = joblib.load(path)
        else:
            st.warning(f'Model not found: {path}  — run Phase 1 notebook first.')
    return models


@st.cache_resource
def load_label_encoder():
    path = os.path.join(MODELS_DIR, 'label_encoder.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        return df
    return None


@st.cache_data
def load_benchmark():
    path = os.path.join(MODELS_DIR, 'benchmark_results.csv')
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return None


def predict_single(model, feature_values: list):
    """Predict class + probabilities for a single sample."""
    x = np.array(feature_values, dtype=np.float32).reshape(1, -1)
    pred_enc  = model.predict(x)[0]
    pred_prob = model.predict_proba(x)[0]
    return pred_enc, pred_prob


def get_feature_cols(df: pd.DataFrame):
    return df.columns[:-1].tolist()


def get_target_col(df: pd.DataFrame):
    return df.columns[-1]
