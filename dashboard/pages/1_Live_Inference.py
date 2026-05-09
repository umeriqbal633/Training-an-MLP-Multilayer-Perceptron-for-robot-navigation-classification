"""Live Inference — real-time prediction from sensor sliders."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from utils import load_models, load_dataset, load_label_encoder, predict_single, CLASS_COLORS, ACCENT

st.set_page_config(page_title='Live Inference', page_icon='⚡', layout='wide')


# ── Robot top-down visualisation ───────────────────────────────────────────────
def _build_robot_viz(front: float, left: float, action: str, color: str) -> go.Figure:
    """Return a Plotly figure: top-down robot view with live sensor beams."""
    ROBOT_R      = 0.18
    MAX_RANGE    = 5.0
    DANGER_FRONT = 0.6
    DANGER_LEFT  = 0.4

    # Motion vector per action (robot faces +y = north)
    motion = {
        'Move-Forward':      ( 0.00,  0.55),
        'Slight-Left-Turn':  (-0.40,  0.40),
        'Slight-Right-Turn': ( 0.40,  0.40),
        'Sharp-Right-Turn':  ( 0.55,  0.00),
    }
    dx, dy      = motion.get(action, (0.0, 0.55))
    front_wall  = '#FF4B4B' if front < DANGER_FRONT else '#4a4f60'
    left_wall   = '#FF4B4B' if left  < DANGER_LEFT  else '#4a4f60'
    theta       = np.linspace(0, 2 * np.pi, 72)

    fig = go.Figure()

    # faint range rings for spatial reference
    for r in [1.0, 2.0, 3.0, 4.0]:
        fig.add_trace(go.Scatter(
            x=r * np.cos(theta), y=r * np.sin(theta),
            mode='lines', line=dict(color='#252836', width=1),
            showlegend=False, hoverinfo='skip',
        ))

    # left sensor beam
    fig.add_trace(go.Scatter(
        x=[-ROBOT_R, -left], y=[0, 0],
        mode='lines', line=dict(color='#FFD700', width=2, dash='dot'),
        name='Left sensor',
    ))
    fig.add_trace(go.Scatter(           # left wall
        x=[-left, -left], y=[-0.4, 0.4],
        mode='lines', line=dict(color=left_wall, width=5),
        showlegend=False, hoverinfo='skip',
    ))
    fig.add_annotation(
        x=-(left / 2), y=-0.32, text=f'{left:.2f} m',
        showarrow=False, font=dict(color='#FFD700', size=11),
    )

    # front sensor beam
    fig.add_trace(go.Scatter(
        x=[0, 0], y=[ROBOT_R, front],
        mode='lines', line=dict(color='#00BFFF', width=2, dash='dot'),
        name='Front sensor',
    ))
    fig.add_trace(go.Scatter(           # front wall
        x=[-0.4, 0.4], y=[front, front],
        mode='lines', line=dict(color=front_wall, width=5),
        showlegend=False, hoverinfo='skip',
    ))
    fig.add_annotation(
        x=0.30, y=front / 2, text=f'{front:.2f} m',
        showarrow=False, font=dict(color='#00BFFF', size=11),
    )

    # robot body
    fig.add_trace(go.Scatter(
        x=ROBOT_R * np.cos(theta), y=ROBOT_R * np.sin(theta),
        fill='toself', fillcolor=color + '33',
        line=dict(color=color, width=2.5),
        mode='lines', showlegend=False, hoverinfo='skip',
    ))
    # facing dot (shows robot orientation)
    fig.add_trace(go.Scatter(
        x=[0], y=[ROBOT_R * 0.55],
        mode='markers', marker=dict(color=color, size=7),
        showlegend=False, hoverinfo='skip',
    ))

    # predicted motion arrow
    fig.add_annotation(
        x=dx, y=dy, ax=0, ay=0,
        xref='x', yref='y', axref='x', ayref='y',
        showarrow=True, arrowhead=3,
        arrowsize=1.8, arrowwidth=3, arrowcolor=color,
    )

    fig.update_layout(
        title=dict(text=f'Robot View — <b>{action}</b>',
                   font=dict(color=color, size=13), x=0.02),
        xaxis=dict(range=[-MAX_RANGE * 0.55,  MAX_RANGE * 0.55],
                   showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-0.65, MAX_RANGE * 0.65],
                   showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor='x'),
        plot_bgcolor='#1A1D27', paper_bgcolor='#1A1D27',
        font=dict(color='#FAFAFA'),
        height=390,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor='#1A1D27', font=dict(size=11),
                    x=0.01, y=0.01, xanchor='left', yanchor='bottom'),
    )
    return fig

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Live Inference")
    st.markdown("Adjust sensor sliders and watch the prediction update instantly.")
    st.markdown("---")
    st.page_link("app.py",                        label="🏠  Home")
    st.page_link("pages/1_Live_Inference.py",     label="⚡  Live Inference")
    st.page_link("pages/2_Batch_Predict.py",      label="📂  Batch Predict")
    st.page_link("pages/3_Model_Comparison.py",   label="📊  Model Comparison")
    st.page_link("pages/4_SHAP_Explorer.py",      label="🔍  SHAP Explorer")

st.markdown(f"<h2 style='color:{ACCENT}'>⚡ Live Inference</h2>", unsafe_allow_html=True)
st.markdown("Move the sliders — the model predicts the robot's action in real time.")
st.markdown("---")

# ── Load resources ─────────────────────────────────────────────────────────────
models = load_models()
le     = load_label_encoder()
df     = load_dataset()

if not models:
    st.error("No models found. Run the Phase 1 notebook first.")
    st.stop()

class_names = le.classes_ if le else list(CLASS_COLORS.keys())
feature_cols = df.columns[:-1].tolist() if df is not None else ['front_distance', 'left_distance']

# ── Controls ───────────────────────────────────────────────────────────────────
ctrl_col, result_col = st.columns([1, 1.6])

with ctrl_col:
    st.markdown("### 🎛️ Sensor Inputs")
    selected_model_name = st.selectbox("Select Model", list(models.keys()), index=0)

    sensor_values = []
    sensor_ranges = {}
    if df is not None:
        for col in feature_cols:
            sensor_ranges[col] = (float(df[col].min()), float(df[col].max()), float(df[col].mean()))
    else:
        sensor_ranges = {f: (0.0, 5.0, 1.5) for f in feature_cols}

    for col in feature_cols:
        mn, mx, mean = sensor_ranges[col]
        val = st.slider(
            label=f"{col.replace('_', ' ').title()} (m)",
            min_value=mn, max_value=mx, value=mean,
            step=0.01, key=f"slider_{col}",
        )
        sensor_values.append(val)

    st.markdown("---")
    st.markdown("**Current sensor reading:**")
    for col, val in zip(feature_cols, sensor_values):
        st.markdown(f"- `{col}` = **{val:.3f} m**")

# ── Prediction ─────────────────────────────────────────────────────────────────
model = models[selected_model_name]
pred_enc, pred_prob = predict_single(model, sensor_values)
pred_label = class_names[pred_enc]
pred_color = CLASS_COLORS.get(pred_label, ACCENT)

with result_col:
    st.markdown("### 🎯 Prediction")

    # Big prediction badge
    st.markdown(
        f"""
        <div style='background:{pred_color}22; border:2px solid {pred_color};
                    border-radius:12px; padding:24px; text-align:center; margin-bottom:16px;'>
            <div style='font-size:0.9rem; color:#aaa; margin-bottom:4px;'>
                {selected_model_name} predicts
            </div>
            <div style='font-size:2.2rem; font-weight:800; color:{pred_color};'>
                {pred_label}
            </div>
            <div style='font-size:1rem; color:#ccc; margin-top:6px;'>
                Confidence: {pred_prob[pred_enc]*100:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Confidence bar chart
    fig_conf = go.Figure()
    sorted_idx = np.argsort(pred_prob)[::-1]
    for i in sorted_idx:
        color = CLASS_COLORS.get(class_names[i], '#888')
        fig_conf.add_trace(go.Bar(
            x=[pred_prob[i] * 100],
            y=[class_names[i]],
            orientation='h',
            marker_color=color,
            text=f"{pred_prob[i]*100:.1f}%",
            textposition='outside',
            showlegend=False,
        ))
    fig_conf.update_layout(
        title='Class Confidence (%)',
        xaxis=dict(range=[0, 110], title='Probability (%)'),
        yaxis=dict(autorange='reversed'),
        plot_bgcolor='#1A1D27',
        paper_bgcolor='#1A1D27',
        font=dict(color='#FAFAFA'),
        height=220,
        margin=dict(l=10, r=40, t=40, b=10),
    )
    st.plotly_chart(fig_conf, use_container_width=True)

# ── Robot view + Sensor space scatter ─────────────────────────────────────────
st.markdown("---")
viz_col, scatter_col = st.columns([1, 1.4])

with viz_col:
    st.markdown("### 🤖 Robot View")
    st.caption("Top-down view. Beams show live sensor readings. Arrow = predicted motion. Red wall = danger zone.")
    fig_robot = _build_robot_viz(sensor_values[0], sensor_values[1], pred_label, pred_color)
    st.plotly_chart(fig_robot, use_container_width=True)

with scatter_col:
    if df is not None and len(feature_cols) >= 2:
        st.markdown("### 🗺️ Sensor Space")
        st.caption("★ shows where your input falls among all training samples.")

        fig_scatter = px.scatter(
            df,
            x=feature_cols[0],
            y=feature_cols[1],
            color=df.columns[-1],
            color_discrete_map=CLASS_COLORS,
            opacity=0.35,
            size_max=6,
            template='plotly_dark',
            labels={feature_cols[0]: feature_cols[0].replace('_', ' ').title(),
                    feature_cols[1]: feature_cols[1].replace('_', ' ').title()},
        )
        fig_scatter.add_trace(go.Scatter(
            x=[sensor_values[0]],
            y=[sensor_values[1]],
            mode='markers+text',
            marker=dict(symbol='star', size=22, color=pred_color,
                        line=dict(width=2, color='white')),
            text=['Your Input'],
            textposition='top center',
            textfont=dict(color=pred_color, size=13),
            name='Your Input',
            showlegend=True,
        ))
        fig_scatter.update_layout(
            plot_bgcolor='#1A1D27',
            paper_bgcolor='#1A1D27',
            font=dict(color='#FAFAFA'),
            height=390,
            legend=dict(bgcolor='#1A1D27'),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
