"""Batch Predict — upload CSV, predict all rows, download results."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from utils import load_models, load_label_encoder, load_dataset, CLASS_COLORS, ACCENT

st.set_page_config(page_title='Batch Predict', page_icon='📂', layout='wide')

with st.sidebar:
    st.markdown("## 📂 Batch Predict")
    st.markdown("Upload a CSV of sensor readings and download predictions.")
    st.markdown("---")
    st.page_link("app.py",                        label="🏠  Home")
    st.page_link("pages/1_Live_Inference.py",     label="⚡  Live Inference")
    st.page_link("pages/2_Batch_Predict.py",      label="📂  Batch Predict")
    st.page_link("pages/3_Model_Comparison.py",   label="📊  Model Comparison")
    st.page_link("pages/4_SHAP_Explorer.py",      label="🔍  SHAP Explorer")

st.markdown(f"<h2 style='color:{ACCENT}'>📂 Batch Predict</h2>", unsafe_allow_html=True)
st.markdown("Upload a CSV of sensor readings — get predictions for every row instantly.")
st.markdown("---")

models = load_models()
le     = load_label_encoder()
df_ref = load_dataset()

if not models:
    st.error("No models found. Run the Phase 1 notebook first.")
    st.stop()

class_names  = le.classes_ if le else list(CLASS_COLORS.keys())
feature_cols = df_ref.columns[:-1].tolist() if df_ref is not None else ['front_distance', 'left_distance']

# ── Model selector ─────────────────────────────────────────────────────────────
selected_model_name = st.selectbox("Model to use for predictions", list(models.keys()))
model = models[selected_model_name]

# ── Sample CSV download ────────────────────────────────────────────────────────
st.markdown("#### 1. Download a sample CSV to see the expected format")
if df_ref is not None:
    sample_csv = df_ref[feature_cols].head(10).to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download sample_input.csv (10 rows)",
        data=sample_csv,
        file_name='sample_input.csv',
        mime='text/csv',
    )

st.markdown("#### 2. Upload your CSV")
st.caption(f"Required columns: `{', '.join(feature_cols)}` — one row per sensor reading.")

uploaded = st.file_uploader("Choose a CSV file", type=['csv'])

if uploaded is not None:
    try:
        input_df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

    # Validate columns
    missing_cols = [c for c in feature_cols if c not in input_df.columns]
    if missing_cols:
        st.error(f"Missing columns in uploaded file: {missing_cols}")
        st.stop()

    st.markdown("#### 3. Preview uploaded data")
    st.dataframe(input_df[feature_cols].head(20), use_container_width=True)
    st.caption(f"Total rows: **{len(input_df):,}**")

    st.markdown("#### 4. Run predictions")
    if st.button("🚀 Run Batch Predictions", type='primary'):
        with st.spinner("Running predictions..."):
            X_input  = input_df[feature_cols].values
            preds    = model.predict(X_input)
            probs    = model.predict_proba(X_input)
            labels   = le.inverse_transform(preds) if le else [class_names[p] for p in preds]

            results_df = input_df[feature_cols].copy()
            results_df['predicted_action']    = labels
            results_df['confidence (%)']      = (probs.max(axis=1) * 100).round(2)
            for i, cls in enumerate(class_names):
                results_df[f'prob_{cls}'] = (probs[:, i] * 100).round(2)

        st.success(f"✅ Predicted {len(results_df):,} rows using **{selected_model_name}**")

        # Results table
        st.markdown("#### 5. Results")
        st.dataframe(results_df, use_container_width=True, height=300)

        # Download button
        out_csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download predictions.csv",
            data=out_csv,
            file_name='predictions.csv',
            mime='text/csv',
        )

        st.markdown("---")

        # Predicted class distribution
        col_chart, col_pie = st.columns(2)

        with col_chart:
            dist = results_df['predicted_action'].value_counts().reset_index()
            dist.columns = ['Action', 'Count']
            fig_bar = px.bar(
                dist, x='Action', y='Count',
                color='Action',
                color_discrete_map=CLASS_COLORS,
                title='Predicted Class Distribution',
                template='plotly_dark',
                text='Count',
            )
            fig_bar.update_traces(textposition='outside')
            fig_bar.update_layout(
                plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
                showlegend=False, height=350,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_pie:
            fig_pie = px.pie(
                dist, names='Action', values='Count',
                color='Action',
                color_discrete_map=CLASS_COLORS,
                title='Predicted Class Proportion',
                template='plotly_dark',
                hole=0.35,
            )
            fig_pie.update_layout(
                plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27', height=350,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Confidence distribution
        st.markdown("#### Confidence Distribution")
        fig_conf = px.histogram(
            results_df, x='confidence (%)',
            nbins=30,
            color='predicted_action',
            color_discrete_map=CLASS_COLORS,
            title='Model Confidence Across All Predictions',
            template='plotly_dark',
            barmode='overlay',
            opacity=0.75,
        )
        fig_conf.update_layout(
            plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27', height=320,
        )
        st.plotly_chart(fig_conf, use_container_width=True)

else:
    st.info("Upload a CSV file above to get started.")
    if df_ref is not None:
        st.markdown("**Expected format:**")
        st.dataframe(df_ref[feature_cols].head(5), use_container_width=True)
