"""Reusable chart components for the dashboard."""

import plotly.graph_objects as go
import pandas as pd

from src.features.unified_features import UNIFIED_DIMENSIONS


DARK_LAYOUT = dict(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#1a1a2e",
    font_color="white",
)


def radar_chart(stats: dict, name: str, color: str = "#1D428A",
                dimensions: list[str] | None = None) -> go.Figure:
    """Create a radar chart for a set of stats."""
    dimensions = dimensions or list(stats.keys())
    labels = [d.replace("_", " ").title() for d in dimensions]
    values = [stats.get(d, 0) for d in dimensions]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name=name,
        line_color=color,
    ))
    fig.update_layout(
        polar=dict(bgcolor="#1a1a2e"),
        **DARK_LAYOUT,
        showlegend=False,
        height=400,
    )
    return fig


def comparison_bar(df: pd.DataFrame, x_col: str, y_col: str,
                   color_col: str | None = None, title: str = "") -> go.Figure:
    """Create a horizontal bar chart for comparisons."""
    import plotly.express as px

    fig = px.bar(
        df, x=y_col, y=x_col, color=color_col,
        orientation="h", title=title, template="plotly_dark",
    )
    fig.update_layout(**DARK_LAYOUT)
    return fig
