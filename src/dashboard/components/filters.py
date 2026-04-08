"""Reusable sidebar filter components."""

import streamlit as st
import pandas as pd


def season_filter(df: pd.DataFrame, season_col: str = "SEASON") -> pd.DataFrame:
    """Add a season multi-select filter to the sidebar."""
    if season_col not in df.columns:
        return df
    seasons = sorted(df[season_col].unique())
    selected = st.sidebar.multiselect("Seasons", seasons, default=seasons)
    return df[df[season_col].isin(selected)]


def minutes_filter(df: pd.DataFrame, min_col: str = "MIN",
                   games_col: str = "GP") -> pd.DataFrame:
    """Add a minimum minutes slider to the sidebar."""
    if min_col not in df.columns:
        return df
    min_minutes = st.sidebar.slider("Min Total Minutes", 0, 3000, 500, step=100)
    if games_col in df.columns:
        return df[(df[min_col] * df[games_col]) >= min_minutes]
    return df[df[min_col] >= min_minutes]


def sport_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Add a sport selector to the sidebar."""
    if "sport" not in df.columns:
        return df
    sport = st.sidebar.selectbox("Sport", ["All", "NBA", "Soccer"])
    if sport != "All":
        return df[df["sport"] == sport]
    return df
