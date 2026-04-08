"""Consistent plot styling for all visualizations."""

import matplotlib.pyplot as plt
import matplotlib as mpl

# Color palette
COLORS = {
    "nba_primary": "#1D428A",       # NBA blue
    "nba_secondary": "#C8102E",     # NBA red
    "soccer_primary": "#2E8B57",    # Soccer green
    "soccer_secondary": "#FFD700",  # Gold
    "accent": "#FF6B35",
    "neutral": "#6C757D",
    "bg_dark": "#1a1a2e",
    "bg_light": "#f8f9fa",
    "text_dark": "#212529",
    "text_light": "#e0e0e0",
}

SPORT_COLORS = {"NBA": COLORS["nba_primary"], "Soccer": COLORS["soccer_primary"]}

CLUSTER_PALETTE = [
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9A6324",
]

# Figure sizes
FIG_SMALL = (8, 6)
FIG_MEDIUM = (12, 8)
FIG_LARGE = (16, 10)
FIG_WIDE = (14, 6)


def set_style(dark: bool = False):
    """Set global matplotlib style."""
    if dark:
        plt.style.use("dark_background")
        mpl.rcParams.update({
            "figure.facecolor": COLORS["bg_dark"],
            "axes.facecolor": COLORS["bg_dark"],
            "text.color": COLORS["text_light"],
        })
    else:
        plt.style.use("seaborn-v0_8-whitegrid")

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
