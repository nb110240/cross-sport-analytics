"""Soccer-specific visualizations using mplsoccer.

Pitch maps, pass networks, pressure heatmaps, and shot maps.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import COLORS, set_style


def plot_shot_map(shots_df: pd.DataFrame, title: str = "",
                  save_path: str | None = None):
    """Plot shots on a soccer pitch colored by xG.

    Args:
        shots_df: DataFrame with location (list/array with x,y),
                  shot_statsbomb_xg, and shot_outcome columns.
        title: Plot title.
        save_path: Path to save figure.
    """
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(12, 8))

    if shots_df.empty:
        ax.set_title(title or "Shot Map", fontsize=14)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Extract x, y from location column
    if "location" in shots_df.columns:
        locs = shots_df["location"].apply(lambda x: x if isinstance(x, (list, np.ndarray)) else [60, 40])
        x = locs.apply(lambda loc: loc[0])
        y = locs.apply(lambda loc: loc[1])
    else:
        x = shots_df.get("x", pd.Series([60] * len(shots_df)))
        y = shots_df.get("y", pd.Series([40] * len(shots_df)))

    xg = shots_df.get("shot_statsbomb_xg", pd.Series([0.1] * len(shots_df)))
    goals = shots_df.get("shot_outcome", pd.Series([""] * len(shots_df))) == "Goal"

    # Non-goals
    pitch.scatter(x[~goals], y[~goals], s=xg[~goals] * 500 + 20,
                  c=COLORS["neutral"], alpha=0.6, edgecolors="white", ax=ax, zorder=2)

    # Goals
    pitch.scatter(x[goals], y[goals], s=xg[goals] * 500 + 20,
                  c=COLORS["soccer_secondary"], alpha=0.9, edgecolors="white",
                  marker="*", ax=ax, zorder=3)

    ax.set_title(title or "Shot Map (★ = Goals)", fontsize=14, color="white", pad=10)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def plot_pass_network(passes_df: pd.DataFrame, lineup: list[str] | None = None,
                      title: str = "", save_path: str | None = None):
    """Plot a pass network on a soccer pitch.

    Args:
        passes_df: DataFrame with player, pass_recipient, location columns.
        lineup: List of starting XI player names.
        title: Plot title.
        save_path: Path to save figure.
    """
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(12, 8))

    if passes_df.empty:
        ax.set_title(title or "Pass Network", fontsize=14)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Compute average positions
    if "location" in passes_df.columns:
        passes_df = passes_df.copy()
        locs = passes_df["location"].apply(
            lambda x: x if isinstance(x, (list, np.ndarray)) else [60, 40]
        )
        passes_df["x"] = locs.apply(lambda loc: loc[0])
        passes_df["y"] = locs.apply(lambda loc: loc[1])

    avg_pos = passes_df.groupby("player").agg(
        x=("x", "mean"), y=("y", "mean"), count=("player", "count")
    ).reset_index()

    # Filter to starting XI if provided
    if lineup:
        avg_pos = avg_pos[avg_pos["player"].isin(lineup)]

    # Draw nodes
    pitch.scatter(avg_pos["x"], avg_pos["y"], s=avg_pos["count"] * 3 + 50,
                  color=COLORS["soccer_primary"], edgecolors="white",
                  linewidth=1.5, ax=ax, zorder=3)

    # Draw pass connections
    if "pass_recipient" in passes_df.columns:
        pass_pairs = passes_df.groupby(["player", "pass_recipient"]).size().reset_index(name="count")
        pass_pairs = pass_pairs[pass_pairs["count"] >= 3]  # Filter weak connections

        for _, row in pass_pairs.iterrows():
            passer = avg_pos[avg_pos["player"] == row["player"]]
            receiver = avg_pos[avg_pos["player"] == row["pass_recipient"]]
            if passer.empty or receiver.empty:
                continue
            pitch.lines(
                passer["x"].values[0], passer["y"].values[0],
                receiver["x"].values[0], receiver["y"].values[0],
                lw=row["count"] / 5, color="white", alpha=0.4, ax=ax, zorder=2,
            )

    ax.set_title(title or "Pass Network", fontsize=14, color="white", pad=10)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def plot_pressure_heatmap(events_df: pd.DataFrame, team: str = "",
                          save_path: str | None = None):
    """Plot pressure events as a heatmap on the pitch."""
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(12, 8))

    pressures = events_df[events_df["type"] == "Pressure"]
    if pressures.empty:
        ax.set_title(f"{team} Pressure Heatmap", fontsize=14)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    if "location" in pressures.columns:
        locs = pressures["location"].apply(
            lambda x: x if isinstance(x, (list, np.ndarray)) else [60, 40]
        )
        x = locs.apply(lambda loc: loc[0])
        y = locs.apply(lambda loc: loc[1])
    else:
        x = pressures.get("x", pd.Series([60] * len(pressures)))
        y = pressures.get("y", pd.Series([40] * len(pressures)))

    pitch.kdeplot(x, y, ax=ax, cmap="YlOrRd", fill=True, levels=50, alpha=0.7)
    ax.set_title(f"{team} Pressure Heatmap", fontsize=14, color="white", pad=10)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
