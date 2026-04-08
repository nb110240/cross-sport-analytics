"""Soccer Explorer dashboard page."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


def load_soccer_data():
    """Load processed soccer data."""
    path = Path("data/processed/soccer/player_seasons.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def render():
    st.header("Soccer Player Explorer")

    df = load_soccer_data()
    if df.empty:
        st.warning("No soccer data found. Run the data pipeline first: `make data`")
        st.code("python -m src.data.soccer_collector", language="bash")
        return

    player_col = "player" if "player" in df.columns else df.columns[0]

    # Player selector
    players = sorted(df[player_col].unique())
    selected = st.selectbox("Select Player", players)
    player_data = df[df[player_col] == selected]

    if player_data.empty:
        return

    # Stats overview
    st.subheader(f"{selected} — Per 90 Stats")
    latest = player_data.iloc[-1]

    cols = st.columns(4)
    stat_display = {
        "goals_p90": "Goals/90",
        "assists_p90": "Assists/90",
        "xg_p90": "xG/90",
        "key_passes_p90": "Key Passes/90",
    }
    for i, (col_name, label) in enumerate(stat_display.items()):
        if col_name in latest.index:
            cols[i].metric(label, f"{latest[col_name]:.2f}")

    # Radar chart
    st.subheader("Player Profile")
    radar_stats = ["goals_p90", "assists_p90", "xg_p90", "passes_p90",
                   "tackle_p90", "interception_p90"]
    available = [s for s in radar_stats if s in latest.index]

    if available:
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[latest[s] for s in available],
            theta=[s.replace("_p90", "/90") for s in available],
            fill="toself",
            name=selected,
            line_color="#2E8B57",
        ))
        fig.update_layout(
            polar=dict(bgcolor="#1a1a2e"),
            paper_bgcolor="#0e1117",
            font_color="white",
            showlegend=False,
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Competition breakdown
    if "competition_name" in df.columns:
        st.subheader("Competition Breakdown")
        comp_stats = player_data.groupby("competition_name").agg(
            matches=("matches_with_events", "sum"),
            goals=("goals_p90", "mean"),
            assists=("assists_p90", "mean"),
        ).reset_index()
        st.dataframe(comp_stats, use_container_width=True)
