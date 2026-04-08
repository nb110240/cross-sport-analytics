"""Cross-sport comparison visualizations.

UMAP embeddings, side-by-side radar charts, feature importance comparisons.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import COLORS, SPORT_COLORS, CLUSTER_PALETTE, FIG_MEDIUM, FIG_LARGE, set_style
from src.features.unified_features import UNIFIED_DIMENSIONS


def plot_umap_embedding(embedding: np.ndarray, labels: pd.Series,
                        sport: pd.Series, player_names: pd.Series | None = None,
                        save_path: str | None = None):
    """Plot UMAP 2D embedding colored by cluster and shaped by sport.

    Args:
        embedding: Nx2 UMAP coordinates.
        labels: Cluster labels.
        sport: Sport labels ("NBA" or "Soccer").
        player_names: Optional names for hover annotation.
        save_path: Path to save figure.
    """
    set_style()
    fig, ax = plt.subplots(figsize=FIG_LARGE)

    for sport_name, marker in [("NBA", "o"), ("Soccer", "s")]:
        mask = sport == sport_name
        for cluster in sorted(labels[mask].unique()):
            cmask = mask & (labels == cluster)
            ax.scatter(
                embedding[cmask, 0], embedding[cmask, 1],
                c=CLUSTER_PALETTE[cluster % len(CLUSTER_PALETTE)],
                marker=marker, s=40, alpha=0.7,
                label=f"{sport_name} - Cluster {cluster}" if cluster < 4 else "",
                edgecolors="white", linewidth=0.3,
            )

    ax.set_xlabel("UMAP 1", fontsize=12)
    ax.set_ylabel("UMAP 2", fontsize=12)
    ax.set_title("Cross-Sport Player Clustering (UMAP)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_cross_sport_radar(player1_stats: dict, player2_stats: dict,
                           player1_name: str, player2_name: str,
                           dimensions: list[str] | None = None,
                           save_path: str | None = None):
    """Side-by-side radar chart comparing an NBA and soccer player.

    Args:
        player1_stats: Dict of dimension -> z-score for player 1 (NBA).
        player2_stats: Dict of dimension -> z-score for player 2 (Soccer).
        player1_name: Name of NBA player.
        player2_name: Name of soccer player.
        dimensions: Dimensions to plot. Defaults to UNIFIED_DIMENSIONS.
        save_path: Path to save figure.
    """
    dimensions = dimensions or UNIFIED_DIMENSIONS
    labels = [d.replace("_", "\n") for d in dimensions]

    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]

    vals1 = [player1_stats.get(d, 0) for d in dimensions] + [player1_stats.get(dimensions[0], 0)]
    vals2 = [player2_stats.get(d, 0) for d in dimensions] + [player2_stats.get(dimensions[0], 0)]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    ax.fill(angles, vals1, color=COLORS["nba_primary"], alpha=0.15)
    ax.plot(angles, vals1, color=COLORS["nba_primary"], linewidth=2, label=f"{player1_name} (NBA)")

    ax.fill(angles, vals2, color=COLORS["soccer_primary"], alpha=0.15)
    ax.plot(angles, vals2, color=COLORS["soccer_primary"], linewidth=2,
            label=f"{player2_name} (Soccer)")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(f"{player1_name} vs {player2_name}", fontsize=14, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance_comparison(nba_importance: dict, soccer_importance: dict,
                                       save_path: str | None = None):
    """Side-by-side feature importance bar charts for NBA vs Soccer models."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # NBA
    features = list(nba_importance.keys())
    values = list(nba_importance.values())
    sorted_idx = np.argsort(values)
    ax1.barh([features[i] for i in sorted_idx], [values[i] for i in sorted_idx],
             color=COLORS["nba_primary"], alpha=0.8)
    ax1.set_title("NBA — Feature Importance", fontsize=13)
    ax1.set_xlabel("SHAP |value|")

    # Soccer
    features = list(soccer_importance.keys())
    values = list(soccer_importance.values())
    sorted_idx = np.argsort(values)
    ax2.barh([features[i] for i in sorted_idx], [values[i] for i in sorted_idx],
             color=COLORS["soccer_primary"], alpha=0.8)
    ax2.set_title("Soccer — Feature Importance", fontsize=13)
    ax2.set_xlabel("SHAP |value|")

    plt.suptitle("Cross-Sport Feature Importance Comparison", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
