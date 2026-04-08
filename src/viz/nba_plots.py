"""NBA-specific visualizations.

Shot charts, radar charts, stat distributions, and trend plots.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle, Arc

from src.viz.style import COLORS, FIG_MEDIUM, set_style


def draw_court(ax=None, color="white", lw=1.5):
    """Draw a basketball court on a matplotlib axes."""
    if ax is None:
        ax = plt.gca()

    # Court outline
    ax.add_patch(Rectangle((-250, -47.5), 500, 470, fill=False, color=color, lw=lw))

    # Hoop
    ax.add_patch(Circle((0, 0), 7.5, fill=False, color=color, lw=lw))

    # Backboard
    ax.plot([-30, 30], [-7.5, -7.5], color=color, lw=lw)

    # Paint
    ax.add_patch(Rectangle((-80, -47.5), 160, 190, fill=False, color=color, lw=lw))

    # Free throw circle
    ax.add_patch(Arc((0, 142.5), 120, 120, theta1=0, theta2=180, color=color, lw=lw))

    # Three-point line
    ax.add_patch(Arc((0, 0), 475, 475, theta1=22, theta2=158, color=color, lw=lw))
    ax.plot([-220, -220], [-47.5, 92.5], color=color, lw=lw)
    ax.plot([220, 220], [-47.5, 92.5], color=color, lw=lw)

    # Restricted area
    ax.add_patch(Arc((0, 0), 80, 80, theta1=0, theta2=180, color=color, lw=lw))

    ax.set_xlim(-250, 250)
    ax.set_ylim(-47.5, 422.5)
    ax.set_aspect("equal")
    ax.axis("off")

    return ax


def plot_shot_chart(shots_df: pd.DataFrame, player_name: str = "",
                    save_path: str | None = None):
    """Create a hexbin shot chart on a basketball court.

    Args:
        shots_df: DataFrame with LOC_X, LOC_Y, SHOT_MADE_FLAG columns.
        player_name: Player name for title.
        save_path: Path to save figure.
    """
    set_style(dark=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.patch.set_facecolor("#1a1a2e")

    draw_court(ax)

    if not shots_df.empty and "LOC_X" in shots_df.columns:
        hexbin = ax.hexbin(
            shots_df["LOC_X"], shots_df["LOC_Y"],
            C=shots_df.get("SHOT_MADE_FLAG", None),
            reduce_C_function=np.mean if "SHOT_MADE_FLAG" in shots_df.columns else None,
            gridsize=25, cmap="YlOrRd", mincnt=1, extent=(-250, 250, -47.5, 422.5),
        )
        cb = fig.colorbar(hexbin, ax=ax, shrink=0.7)
        cb.set_label("FG%" if "SHOT_MADE_FLAG" in shots_df.columns else "Frequency")

    ax.set_title(f"{player_name} Shot Chart", fontsize=16, color="white", pad=15)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def plot_player_radar(stats: dict, player_name: str = "",
                      categories: list[str] | None = None,
                      save_path: str | None = None):
    """Create a radar chart for a player's stats.

    Args:
        stats: Dict of {stat_name: value} (values should be 0-100 percentile).
        player_name: Player name for title.
        categories: Stat names to include (default: all keys in stats).
        save_path: Path to save figure.
    """
    categories = categories or list(stats.keys())
    values = [stats.get(c, 0) for c in categories]

    # Close the radar
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, values, color=COLORS["nba_primary"], alpha=0.25)
    ax.plot(angles, values, color=COLORS["nba_primary"], linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_title(f"{player_name}", fontsize=14, pad=20)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_stat_distributions(df: pd.DataFrame, stat_col: str, group_col: str = "POSITION",
                            save_path: str | None = None):
    """Plot stat distribution by position/group."""
    import seaborn as sns

    set_style()
    fig, ax = plt.subplots(figsize=FIG_MEDIUM)
    sns.violinplot(data=df, x=group_col, y=stat_col, ax=ax,
                   palette="Set2", inner="box")
    ax.set_title(f"{stat_col} Distribution by {group_col}")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
