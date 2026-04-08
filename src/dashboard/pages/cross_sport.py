"""Cross-Sport Comparison dashboard page."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

from src.features.unified_features import UNIFIED_DIMENSIONS


def load_unified_data():
    """Load unified cross-sport features."""
    path = Path("data/unified/unified_features.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def render():
    st.header("Cross-Sport Player Comparison")

    df = load_unified_data()
    if df.empty:
        st.warning("No unified data found. Run the feature engineering pipeline first.")
        return

    col1, col2 = st.columns(2)

    # NBA player selector
    nba_players = sorted(df[df["sport"] == "NBA"]["player_name"].unique())
    soccer_players = sorted(df[df["sport"] == "Soccer"]["player_name"].unique())

    with col1:
        st.subheader("NBA Player")
        nba_selected = st.selectbox("Select NBA Player", nba_players)

    with col2:
        st.subheader("Soccer Player")
        soccer_selected = st.selectbox("Select Soccer Player", soccer_players)

    # Get stats
    nba_stats = df[(df["player_name"] == nba_selected) & (df["sport"] == "NBA")]
    soccer_stats = df[(df["player_name"] == soccer_selected) & (df["sport"] == "Soccer")]

    if nba_stats.empty or soccer_stats.empty:
        return

    nba_latest = nba_stats.iloc[-1]
    soccer_latest = soccer_stats.iloc[-1]

    # Side-by-side radar
    st.subheader("Unified Dimension Comparison")
    fig = go.Figure()

    dims = UNIFIED_DIMENSIONS
    dim_labels = [d.replace("_", " ").title() for d in dims]

    fig.add_trace(go.Scatterpolar(
        r=[nba_latest.get(d, 0) for d in dims] + [nba_latest.get(dims[0], 0)],
        theta=dim_labels + [dim_labels[0]],
        fill="toself",
        name=f"{nba_selected} (NBA)",
        line_color="#1D428A",
        opacity=0.7,
    ))

    fig.add_trace(go.Scatterpolar(
        r=[soccer_latest.get(d, 0) for d in dims] + [soccer_latest.get(dims[0], 0)],
        theta=dim_labels + [dim_labels[0]],
        fill="toself",
        name=f"{soccer_selected} (Soccer)",
        line_color="#2E8B57",
        opacity=0.7,
    ))

    fig.update_layout(
        polar=dict(bgcolor="#1a1a2e"),
        paper_bgcolor="#0e1117",
        font_color="white",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Most similar players in the other sport
    st.subheader("Most Similar Players")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Soccer players most similar to {nba_selected}:**")
        nba_vec = nba_latest[dims].values.astype(float)
        soccer_df = df[df["sport"] == "Soccer"].copy()
        soccer_df["distance"] = soccer_df[dims].apply(
            lambda row: ((row.values.astype(float) - nba_vec) ** 2).sum() ** 0.5, axis=1
        )
        similar = soccer_df.nsmallest(5, "distance")[["player_name", "distance"]]
        similar.columns = ["Player", "Distance"]
        st.dataframe(similar, use_container_width=True, hide_index=True)

    with col2:
        st.markdown(f"**NBA players most similar to {soccer_selected}:**")
        soccer_vec = soccer_latest[dims].values.astype(float)
        nba_df = df[df["sport"] == "NBA"].copy()
        nba_df["distance"] = nba_df[dims].apply(
            lambda row: ((row.values.astype(float) - soccer_vec) ** 2).sum() ** 0.5, axis=1
        )
        similar = nba_df.nsmallest(5, "distance")[["player_name", "distance"]]
        similar.columns = ["Player", "Distance"]
        st.dataframe(similar, use_container_width=True, hide_index=True)
