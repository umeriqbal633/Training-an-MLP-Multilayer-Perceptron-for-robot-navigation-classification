"""Home page — project overview and quick-start stats."""

import streamlit as st
from utils import load_models, load_dataset, load_benchmark, CLASS_COLORS, ACCENT

st.set_page_config(
    page_title='Wall-Following Robot — AI Dashboard',
    page_icon='🤖',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"## 🤖 Wall-Following Robot")
    st.markdown("**AI 2002 · Portfolio Project**")
    st.markdown("---")
    st.markdown("### Navigation")
    st.page_link("app.py",                        label="🏠  Home",              icon=None)
    st.page_link("pages/1_Live_Inference.py",     label="⚡  Live Inference",    icon=None)
    st.page_link("pages/2_Batch_Predict.py",      label="📂  Batch Predict",     icon=None)
    st.page_link("pages/3_Model_Comparison.py",   label="📊  Model Comparison",  icon=None)
    st.page_link("pages/4_SHAP_Explorer.py",      label="🔍  SHAP Explorer",     icon=None)
    st.markdown("---")
    st.markdown("**Student:** Umer Iqbal  \n**ID:** i242528  \n**Course:** AI 2002")

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <h1 style='text-align:center; color:{ACCENT}; font-size:2.8rem; margin-bottom:0;'>
        🤖 ANN-Guided Wall-Following Robot
    </h1>
    <p style='text-align:center; color:#888; font-size:1.1rem; margin-top:6px;'>
        From Training to ROS2 Simulation · Phase 2: Interactive ML Dashboard
    </p>
    """,
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)

# ── Quick-stats row ────────────────────────────────────────────────────────────
models    = load_models()
df        = load_dataset()
benchmark = load_benchmark()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Models Loaded", f"{len(models)} / 4")
with col2:
    n_samples = len(df) if df is not None else "—"
    st.metric("Dataset Samples", f"{n_samples:,}" if isinstance(n_samples, int) else n_samples)
with col3:
    if benchmark is not None and 'Test Acc (%)' in benchmark.columns:
        best_acc = benchmark['Test Acc (%)'].max()
        st.metric("Best Test Accuracy", f"{best_acc:.2f}%")
    else:
        st.metric("Best Test Accuracy", "Run Phase 1")
with col4:
    st.metric("Navigation Classes", "4")

st.markdown("---")

# ── Project overview ───────────────────────────────────────────────────────────
left, right = st.columns([1.4, 1])

with left:
    st.markdown("### 📋 Project Overview")
    st.markdown("""
    This dashboard is **Phase 2** of a full end-to-end robotics AI project.

    A **Multilayer Perceptron (MLP)** — and three competing models — were trained on
    ultrasonic sensor readings from a mobile robot navigating a maze.
    The robot must classify the correct action from 4 choices in real time.

    | Phase | Description | Status |
    |-------|-------------|--------|
    | **Phase 1** | ML Core — EDA, 4-model benchmark, SHAP, export | ✅ Complete |
    | **Phase 2** | This dashboard — live inference, batch predict, explainability | ✅ Running |
    | **Phase 3** | ROS2 + Gazebo simulation | 🔜 Next |
    | **Phase 4** | MLflow + FastAPI + Docker | 🔜 Planned |
    """)

with right:
    st.markdown("### 🎯 Navigation Actions")
    for cls, color in CLASS_COLORS.items():
        st.markdown(
            f"<div style='background:{color}22; border-left:4px solid {color}; "
            f"padding:8px 14px; border-radius:4px; margin-bottom:6px; color:{color}; "
            f"font-weight:600;'>{cls}</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── Benchmark preview ──────────────────────────────────────────────────────────
if benchmark is not None:
    st.markdown("### 📊 Model Benchmark (from Phase 1)")
    display_cols = [c for c in ['CV Acc (%)', 'Test Acc (%)', 'Macro F1', 'ROC-AUC (OvR)', 'Train Time (s)']
                    if c in benchmark.columns]
    st.dataframe(
        benchmark[display_cols].style
        .highlight_max(subset=['CV Acc (%)', 'Test Acc (%)', 'Macro F1', 'ROC-AUC (OvR)'],
                       color='#1a4a2e')
        .highlight_min(subset=['Train Time (s)'], color='#1a4a2e')
        .format("{:.4f}"),
        use_container_width=True,
    )
    st.caption("Green = best value per column. Full comparison → Model Comparison page.")
else:
    st.info("Run the Phase 1 notebook first to generate benchmark results.")

st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#555; font-size:0.85rem;'>"
    "Umer Iqbal · i242528 · AI 2002 – Artificial Intelligence · NUCES Islamabad"
    "</p>",
    unsafe_allow_html=True,
)
