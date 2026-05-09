"""Model Comparison — benchmark table, confusion matrices, ROC curves."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize
from utils import load_models, load_label_encoder, load_dataset, load_benchmark, CLASS_COLORS, ACCENT

st.set_page_config(page_title='Model Comparison', page_icon='📊', layout='wide')

with st.sidebar:
    st.markdown("## 📊 Model Comparison")
    st.markdown("Side-by-side benchmark of all 4 trained models.")
    st.markdown("---")
    st.page_link("app.py",                        label="🏠  Home")
    st.page_link("pages/1_Live_Inference.py",     label="⚡  Live Inference")
    st.page_link("pages/2_Batch_Predict.py",      label="📂  Batch Predict")
    st.page_link("pages/3_Model_Comparison.py",   label="📊  Model Comparison")
    st.page_link("pages/4_SHAP_Explorer.py",      label="🔍  SHAP Explorer")

st.markdown(f"<h2 style='color:{ACCENT}'>📊 Model Comparison</h2>", unsafe_allow_html=True)
st.markdown("Full benchmark of MLP · Random Forest · SVM · Gradient Boosting.")
st.markdown("---")

models    = load_models()
le        = load_label_encoder()
df        = load_dataset()
benchmark = load_benchmark()

if not models:
    st.error("No models found. Run the Phase 1 notebook first.")
    st.stop()

class_names  = le.classes_ if le else list(CLASS_COLORS.keys())
n_classes    = len(class_names)
feature_cols = df.columns[:-1].tolist() if df is not None else ['front_distance', 'left_distance']
target_col   = df.columns[-1] if df is not None else 'action'

# ── 1. Benchmark Table ─────────────────────────────────────────────────────────
st.markdown("### 📋 Benchmark Table")

if benchmark is not None:
    metric_cols = [c for c in benchmark.columns]
    st.dataframe(
        benchmark.style
        .highlight_max(
            subset=[c for c in ['CV Acc (%)', 'Test Acc (%)', 'Macro F1', 'Weighted F1', 'ROC-AUC (OvR)'] if c in benchmark.columns],
            color='#1a4a2e'
        )
        .highlight_min(
            subset=[c for c in ['Gap (%)', 'Train Time (s)', 'Infer (ms/smp)'] if c in benchmark.columns],
            color='#1a4a2e'
        )
        .format("{:.4f}"),
        use_container_width=True,
    )
    st.caption("Green = best value per column.")

    # ── 2. Metric bar charts ───────────────────────────────────────────────────
    st.markdown("### 📈 Metric Comparison Charts")
    chart_metrics = [c for c in ['CV Acc (%)', 'Test Acc (%)', 'Macro F1', 'ROC-AUC (OvR)'] if c in benchmark.columns]
    cols = st.columns(len(chart_metrics))

    model_colors = ['#00FF88', '#00BFFF', '#FFD700', '#FF4B4B']

    for col_ui, metric in zip(cols, chart_metrics):
        with col_ui:
            fig = go.Figure(go.Bar(
                x=benchmark.index.tolist(),
                y=benchmark[metric].values,
                marker_color=model_colors,
                text=[f"{v:.3f}" for v in benchmark[metric].values],
                textposition='outside',
            ))
            fig.update_layout(
                title=metric,
                plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
                font=dict(color='#FAFAFA', size=11),
                yaxis=dict(range=[benchmark[metric].min() * 0.997,
                                  benchmark[metric].max() * 1.005]),
                height=280,
                margin=dict(l=5, r=5, t=40, b=5),
                xaxis_tickangle=-20,
            )
            st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Benchmark CSV not found. Run Phase 1 notebook to generate it.")

# ── 3. Compute predictions on test set ────────────────────────────────────────
if df is not None:
    from sklearn.model_selection import train_test_split
    X = df[feature_cols].values
    y = le.transform(df[target_col].values) if le else df[target_col].values
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    # ── 4. Confusion matrices ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔲 Confusion Matrices (Test Set)")

    cm_cols = st.columns(len(models))
    for col_ui, (name, model) in zip(cm_cols, models.items()):
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        acc    = (y_pred == y_test).mean() * 100

        fig_cm = px.imshow(
            cm,
            labels=dict(x='Predicted', y='True', color='Count'),
            x=list(class_names),
            y=list(class_names),
            color_continuous_scale='Blues',
            text_auto=True,
            title=f"{name}<br><sup>Acc={acc:.2f}%</sup>",
            template='plotly_dark',
            aspect='equal',
        )
        fig_cm.update_layout(
            plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
            font=dict(color='#FAFAFA', size=10),
            height=300,
            margin=dict(l=5, r=5, t=60, b=5),
            xaxis_tickangle=-20,
            coloraxis_showscale=False,
        )
        with col_ui:
            st.plotly_chart(fig_cm, use_container_width=True)

    # ── 5. ROC curves ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📉 ROC Curves — Multi-Class (One-vs-Rest, Test Set)")

    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
    roc_cols   = st.columns(len(models))

    for col_ui, (name, model) in zip(roc_cols, models.items()):
        y_prob = model.predict_proba(X_test)
        fig_roc = go.Figure()
        auc_vals = []
        cls_colors = ['#00FF88', '#FF4B4B', '#FFD700', '#00BFFF']

        for i, cls_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            auc_val = roc_auc_score(y_test_bin[:, i], y_prob[:, i])
            auc_vals.append(auc_val)
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{cls_name} ({auc_val:.3f})',
                line=dict(color=cls_colors[i % len(cls_colors)], width=2),
            ))

        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines',
            line=dict(color='grey', dash='dash', width=1),
            showlegend=False,
        ))

        macro_auc = np.mean(auc_vals)
        fig_roc.update_layout(
            title=f"{name}<br><sup>Macro AUC={macro_auc:.4f}</sup>",
            xaxis=dict(title='FPR', range=[0, 1]),
            yaxis=dict(title='TPR', range=[0, 1.02]),
            plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
            font=dict(color='#FAFAFA', size=9),
            legend=dict(font=dict(size=8), bgcolor='#1A1D27'),
            height=320,
            margin=dict(l=5, r=5, t=60, b=5),
        )
        with col_ui:
            st.plotly_chart(fig_roc, use_container_width=True)
else:
    st.warning("Dataset not found. Cannot compute confusion matrices or ROC curves.")
