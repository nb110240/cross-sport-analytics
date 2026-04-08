"""Streamlit dashboard — main app entry point.

Run with: streamlit run src/dashboard/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Sports Analytics — Cross-Sport Player Analysis",
    page_icon="🏀⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme CSS
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: #1a1a2e;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #2d2d44;
    }
</style>
""", unsafe_allow_html=True)

st.title("Transferable Performance Models")
st.subheader("Can ML Insights Cross Sports?")

st.markdown("""
This dashboard explores player value and impact across **NBA** and **soccer** using
a unified analytical framework. Select a page from the sidebar to explore.

**Pages:**
- **NBA Explorer** — Dive into NBA player stats, shot charts, and impact predictions
- **Soccer Explorer** — Explore soccer player stats, pass networks, and xG analysis
- **Cross-Sport Comparison** — Compare players across sports using unified dimensions
- **Model Insights** — SHAP explanations, model performance, and breakout predictions
""")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Home", "NBA Explorer", "Soccer Explorer", "Cross-Sport Comparison", "Model Insights"],
)

if page == "NBA Explorer":
    from src.dashboard.pages.nba_explorer import render
    render()
elif page == "Soccer Explorer":
    from src.dashboard.pages.soccer_explorer import render
    render()
elif page == "Cross-Sport Comparison":
    from src.dashboard.pages.cross_sport import render
    render()
elif page == "Model Insights":
    from src.dashboard.pages.model_insights import render
    render()
else:
    # Home page stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Research Questions", "3")
    with col2:
        st.metric("ML Models", "3")
    with col3:
        st.metric("Unified Dimensions", "6")
