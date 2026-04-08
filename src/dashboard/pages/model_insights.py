"""Model Insights dashboard page."""

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path


def render():
    st.header("Model Insights & Explainability")

    models_dir = Path("models")

    # Model performance
    st.subheader("Model Performance Comparison")

    tab1, tab2, tab3 = st.tabs(["Impact Model", "Clustering", "Breakout Predictor"])

    with tab1:
        model_path = models_dir / "impact_model.joblib"
        if model_path.exists():
            data = joblib.load(model_path)
            st.write(f"**Best Model:** {data.get('name', 'N/A')}")
            st.write(f"**Features:** {', '.join(data.get('features', []))}")
        else:
            st.info("Impact model not yet trained. Run: `make train`")

    with tab2:
        model_path = models_dir / "clustering_model.joblib"
        if model_path.exists():
            data = joblib.load(model_path)
            st.write(f"**Optimal Clusters (k):** {data.get('best_k', 'N/A')}")
            st.write(f"**Features:** {', '.join(data.get('features', []))}")
        else:
            st.info("Clustering model not yet trained. Run: `make train`")

    with tab3:
        model_path = models_dir / "breakout_model.joblib"
        if model_path.exists():
            data = joblib.load(model_path)
            st.write(f"**Best Model:** {data.get('name', 'N/A')}")
            st.write(f"**Features:** {', '.join(data.get('features', []))}")
        else:
            st.info("Breakout model not yet trained. Run: `make train`")

    # SHAP summary
    st.subheader("SHAP Feature Importance")
    fig_dir = Path("reports/figures/cross_sport")
    shap_fig = fig_dir / "shap_summary.png"
    if shap_fig.exists():
        st.image(str(shap_fig), caption="SHAP Summary Plot")
    else:
        st.info("SHAP plots will appear here after model training.")

    # Breakout predictions
    st.subheader("Breakout Predictions for Upcoming Season")
    unified_path = Path("data/unified/unified_features.parquet")
    breakout_path = models_dir / "breakout_model.joblib"

    if unified_path.exists() and breakout_path.exists():
        df = pd.read_parquet(unified_path)
        model_data = joblib.load(breakout_path)
        model = model_data["model"]
        features = model_data["features"]

        available = [f for f in features if f in df.columns]
        if available:
            X = df[available].fillna(0).values
            try:
                probs = model.predict_proba(X)[:, 1]
                df["breakout_probability"] = probs
                top = df.nlargest(20, "breakout_probability")[
                    ["player_name", "sport", "season", "breakout_probability"]
                ]
                top.columns = ["Player", "Sport", "Season", "Breakout Prob"]
                top["Breakout Prob"] = top["Breakout Prob"].apply(lambda x: f"{x:.1%}")
                st.dataframe(top, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    else:
        st.info("Run the full pipeline to see breakout predictions.")
