"""NBA Explorer dashboard page."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


def load_nba_data():
    """Load processed NBA data."""
    path = Path("data/processed/nba/player_features.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def render():
    st.header("NBA Player Explorer")

    df = load_nba_data()
    if df.empty:
        st.warning("No NBA data found. Run the data pipeline first: `make data`")
        st.code("python -m src.data.nba_collector", language="bash")
        return

    # Player selector
    players = sorted(df["PLAYER_NAME"].unique())
    selected = st.selectbox("Select Player", players)
    player_data = df[df["PLAYER_NAME"] == selected]

    if player_data.empty:
        return

    # Stats overview
    st.subheader(f"{selected} — Season Stats")
    latest = player_data.sort_values("SEASON").iloc[-1]

    cols = st.columns(4)
    stat_display = {
        "PTS_PER36": "PTS/36",
        "AST_PER36": "AST/36",
        "REB_PER36": "REB/36",
        "TS_PCT": "TS%",
    }
    for i, (col_name, label) in enumerate(stat_display.items()):
        if col_name in latest.index:
            val = latest[col_name]
            display = f"{val:.1f}" if "PER36" in col_name else f"{val:.1%}"
            cols[i].metric(label, display)

    # Radar chart
    st.subheader("Player Profile")
    radar_stats = ["PTS_PER36", "AST_PER36", "REB_PER36", "STL_PER36", "BLK_PER36", "TS_PCT"]
    available_stats = [s for s in radar_stats if s in latest.index]

    if available_stats:
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[latest[s] for s in available_stats],
            theta=[s.replace("_PER36", "/36").replace("_PCT", "%") for s in available_stats],
            fill="toself",
            name=selected,
            line_color="#1D428A",
        ))
        fig.update_layout(
            polar=dict(bgcolor="#1a1a2e"),
            paper_bgcolor="#0e1117",
            font_color="white",
            showlegend=False,
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Season trends
    st.subheader("Season Trends")
    if len(player_data) > 1:
        trend_stat = st.selectbox("Stat to track", available_stats)
        fig = px.line(
            player_data.sort_values("SEASON"),
            x="SEASON", y=trend_stat,
            title=f"{selected} — {trend_stat} Over Time",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
