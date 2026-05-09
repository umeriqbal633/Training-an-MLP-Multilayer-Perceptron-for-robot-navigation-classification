"""SHAP Explorer — global feature importance + per-sample waterfall."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from utils import load_models, load_label_encoder, load_dataset, CLASS_COLORS, ACCENT

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

st.set_page_config(page_title='SHAP Explorer', page_icon='🔍', layout='wide')

with st.sidebar:
    st.markdown("## 🔍 SHAP Explorer")
    st.markdown("Understand **why** the model makes each decision.")
    st.markdown("---")
    st.page_link("app.py",                        label="🏠  Home")
    st.page_link("pages/1_Live_Inference.py",     label="⚡  Live Inference")
    st.page_link("pages/2_Batch_Predict.py",      label="📂  Batch Predict")
    st.page_link("pages/3_Model_Comparison.py",   label="📊  Model Comparison")
    st.page_link("pages/4_SHAP_Explorer.py",      label="🔍  SHAP Explorer")

st.markdown(f"<h2 style='color:{ACCENT}'>🔍 SHAP Explorer</h2>", unsafe_allow_html=True)
st.markdown("Explain **why** the model predicted each class — globally and for individual samples.")
st.markdown("---")

if not SHAP_OK:
    st.error("SHAP not installed. Run: `pip install shap`")
    st.stop()

models = load_models()
le     = load_label_encoder()
df     = load_dataset()

if not models or df is None:
    st.error("Models or dataset not found. Run Phase 1 notebook first.")
    st.stop()

class_names  = le.classes_ if le else list(CLASS_COLORS.keys())
feature_cols = df.columns[:-1].tolist()
target_col   = df.columns[-1]

from sklearn.model_selection import train_test_split
X = df[feature_cols].values
y = le.transform(df[target_col].values) if le else df[target_col].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# ── Model selection — only tree models for TreeExplainer ─────────────────────
tree_models = {k: v for k, v in models.items() if k in ('Random Forest', 'Gradient Boosting')}
all_models  = models

col_left, col_right = st.columns([1, 2])
with col_left:
    model_name = st.selectbox(
        "Select model for SHAP",
        list(tree_models.keys()) if tree_models else list(all_models.keys()),
        help="Tree models (RF, GB) use fast TreeExplainer. Others use slower KernelExplainer."
    )
    sample_size = st.slider("Background/sample size", 50, 500, 200, step=50,
                            help="More samples = more accurate but slower")

model    = models[model_name]
clf      = model.named_steps['clf']
scaler   = model.named_steps['scaler']
X_tr_sc  = scaler.transform(X_train)
X_te_sc  = scaler.transform(X_test)

# ── Compute SHAP values ────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Computing SHAP values...")
def compute_shap(model_name, sample_size):
    clf_    = models[model_name].named_steps['clf']
    sc_     = models[model_name].named_steps['scaler']
    X_bg    = sc_.transform(X_train)
    X_samp  = X_bg[np.random.choice(len(X_bg), min(sample_size, len(X_bg)), replace=False)]

    if model_name in ('Random Forest', 'Gradient Boosting'):
        explainer   = shap.TreeExplainer(clf_)
        shap_vals   = explainer.shap_values(X_samp)
        base_vals   = explainer.expected_value
    else:
        bg      = shap.sample(X_bg, 50)
        explainer   = shap.KernelExplainer(clf_.predict_proba, bg)
        shap_vals   = explainer.shap_values(X_samp, nsamples=50)
        base_vals   = explainer.expected_value

    return shap_vals, base_vals, X_samp

shap_values, base_values, X_sample = compute_shap(model_name, sample_size)

# Normalise shap_values to list-of-arrays format
if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    shap_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
elif isinstance(shap_values, list):
    shap_list = shap_values
else:
    shap_list = [shap_values]

n_classes_shap = len(shap_list)

# ── Tab layout ─────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🌐 Global Importance", "🔬 Single Sample Explanation"])

# ── Tab 1: Global importance ───────────────────────────────────────────────────
with tab1:
    st.markdown("#### Mean |SHAP| per feature — averaged across all sampled predictions")
    st.caption(f"Model: **{model_name}** · Samples: {len(X_sample)}")

    cls_colors_list = ['#00FF88', '#FF4B4B', '#FFD700', '#00BFFF']
    fig_global = go.Figure()

    for i in range(min(n_classes_shap, len(class_names))):
        mean_abs = np.abs(shap_list[i]).mean(axis=0)
        fig_global.add_trace(go.Bar(
            name=class_names[i],
            x=feature_cols,
            y=mean_abs,
            marker_color=cls_colors_list[i % len(cls_colors_list)],
            text=[f"{v:.4f}" for v in mean_abs],
            textposition='outside',
        ))

    fig_global.update_layout(
        barmode='group',
        title=f'Global SHAP Feature Importance — {model_name}',
        xaxis_title='Feature',
        yaxis_title='Mean |SHAP value|',
        plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
        font=dict(color='#FAFAFA'),
        legend=dict(bgcolor='#1A1D27'),
        height=400,
    )
    st.plotly_chart(fig_global, use_container_width=True)

    # SHAP summary via matplotlib (beeswarm) for each class
    st.markdown("#### SHAP Beeswarm — select class")
    cls_sel = st.selectbox("Class to inspect", list(class_names[:n_classes_shap]), key='beeswarm_cls')
    cls_idx = list(class_names).index(cls_sel)

    if cls_idx < len(shap_list):
        fig_bee, ax = plt.subplots(figsize=(8, 3))
        fig_bee.patch.set_facecolor('#1A1D27')
        ax.set_facecolor('#1A1D27')
        shap.summary_plot(
            shap_list[cls_idx], X_sample,
            feature_names=feature_cols,
            show=False, plot_size=None,
            color_bar=True,
        )
        ax.tick_params(colors='white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')
        plt.tight_layout()
        st.pyplot(fig_bee, use_container_width=True)
        plt.close(fig_bee)

# ── Tab 2: Single sample waterfall ────────────────────────────────────────────
with tab2:
    st.markdown("#### Pick a test sample and see exactly why the model made its decision")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        sample_idx = st.number_input(
            "Test sample index", min_value=0, max_value=len(X_test) - 1,
            value=0, step=1,
        )
        if st.button("🎲 Random sample"):
            sample_idx = int(np.random.randint(0, len(X_test)))
            st.rerun()

        x_single = X_te_sc[[sample_idx]]
        true_label = class_names[y_test[sample_idx]]
        pred_label = class_names[model.predict(X_test[[sample_idx]])[0]]
        pred_probs = model.predict_proba(X_test[[sample_idx]])[0]

        correct = true_label == pred_label
        badge_color = '#00FF88' if correct else '#FF4B4B'
        st.markdown(
            f"<div style='background:{badge_color}22; border-left:3px solid {badge_color}; "
            f"padding:10px; border-radius:6px; margin-top:8px;'>"
            f"<b>True:</b> {true_label}<br>"
            f"<b>Predicted:</b> {pred_label}<br>"
            f"<b>{'✅ Correct' if correct else '❌ Wrong'}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Feature values:**")
        for col, val in zip(feature_cols, X_test[sample_idx]):
            st.markdown(f"- `{col}` = **{val:.4f}**")

    with col_b:
        # SHAP waterfall for each class
        if model_name in ('Random Forest', 'Gradient Boosting'):
            explainer_single = shap.TreeExplainer(clf)
        else:
            bg_small = shap.sample(X_tr_sc, 50)
            explainer_single = shap.KernelExplainer(clf.predict_proba, bg_small)

        sv_single = explainer_single.shap_values(x_single)

        if isinstance(sv_single, np.ndarray) and sv_single.ndim == 3:
            sv_single_list = [sv_single[:, :, i] for i in range(sv_single.shape[2])]
        elif isinstance(sv_single, list):
            sv_single_list = sv_single
        else:
            sv_single_list = [sv_single]

        base_ev = explainer_single.expected_value
        if not hasattr(base_ev, '__len__'):
            base_ev = [base_ev] * len(sv_single_list)

        cls_to_show = st.selectbox("Class waterfall", list(class_names[:len(sv_single_list)]), key='wfall_cls')
        ci = list(class_names).index(cls_to_show)

        if ci < len(sv_single_list):
            sv_row = sv_single_list[ci][0]
            base   = float(base_ev[ci]) if hasattr(base_ev, '__len__') else float(base_ev)
            output = base + sv_row.sum()

            sorted_idx  = np.argsort(np.abs(sv_row))[::-1]
            feat_labels = [feature_cols[j] for j in sorted_idx]
            shap_vals_s = [sv_row[j] for j in sorted_idx]
            bar_colors  = ['#00FF88' if v >= 0 else '#FF4B4B' for v in shap_vals_s]

            fig_wf = go.Figure(go.Bar(
                x=shap_vals_s,
                y=feat_labels,
                orientation='h',
                marker_color=bar_colors,
                text=[f"{v:+.4f}" for v in shap_vals_s],
                textposition='outside',
            ))
            fig_wf.add_vline(x=0, line_width=1, line_color='white', opacity=0.4)
            fig_wf.update_layout(
                title=f'SHAP Waterfall — "{cls_to_show}"<br>'
                      f'<sup>base={base:.4f}  output={output:.4f}</sup>',
                xaxis_title='SHAP value (impact on model output)',
                plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
                font=dict(color='#FAFAFA'),
                height=320,
                yaxis=dict(autorange='reversed'),
            )
            st.plotly_chart(fig_wf, use_container_width=True)
            st.caption("Green bars push the prediction **toward** this class. Red bars push **away**.")
