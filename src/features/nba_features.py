"""NBA-specific feature engineering.

Computes per-36 stats, shooting percentages, assist ratios,
rebound rates, and merges advanced metrics.
"""

import numpy as np
import pandas as pd


def compute_shooting_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute shooting efficiency features."""
    df = df.copy()

    # True Shooting %
    fga = df.get("FGA", 0)
    fta = df.get("FTA", 0)
    pts = df.get("PTS", 0)
    tsa = 2 * (fga + 0.44 * fta)
    df["TS_PCT"] = np.where(tsa > 0, pts / tsa, 0)

    # Effective FG%
    fg = df.get("FGM", 0)
    fg3 = df.get("FG3M", 0)
    df["EFG_PCT"] = np.where(fga > 0, (fg + 0.5 * fg3) / fga, 0)

    # Free throw rate
    df["FTA_RATE"] = np.where(fga > 0, fta / fga, 0)

    # 3-point attempt rate
    fg3a = df.get("FG3A", 0)
    df["FG3A_RATE"] = np.where(fga > 0, fg3a / fga, 0)

    return df


def compute_per36_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-36-minute stats."""
    df = df.copy()
    mins = df["MIN"] * df["GP"]
    rate_cols = ["PTS", "AST", "REB", "OREB", "DREB", "STL", "BLK", "TOV", "FGA", "FTA"]

    for col in rate_cols:
        if col in df.columns:
            total = df[col] * df["GP"]
            df[f"{col}_PER36"] = np.where(mins > 0, total / mins * 36, 0)

    return df


def compute_playmaking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute playmaking-related features."""
    df = df.copy()

    ast = df.get("AST", 0)
    tov = df.get("TOV", 0)
    df["AST_TO_TOV"] = np.where(tov > 0, ast / tov, ast)

    return df


def compute_all_nba_features(player_stats: pd.DataFrame,
                              advanced_stats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the full NBA feature matrix.

    Args:
        player_stats: Per-game player stats with SEASON column.
        advanced_stats: Optional advanced stats to merge.

    Returns:
        One row per player-season with ~25 features.
    """
    df = player_stats.copy()

    # Core features
    df = compute_shooting_features(df)
    df = compute_per36_stats(df)
    df = compute_playmaking_features(df)

    # Merge advanced stats if available
    if advanced_stats is not None and not advanced_stats.empty:
        merge_cols = ["PLAYER_ID", "SEASON"]
        adv_cols = [c for c in advanced_stats.columns if c not in df.columns or c in merge_cols]
        df = df.merge(advanced_stats[adv_cols], on=merge_cols, how="left")

    # Select final feature columns
    id_cols = ["PLAYER_ID", "PLAYER_NAME", "SEASON", "TEAM_ABBREVIATION", "GP", "MIN"]

    feature_cols = [
        # Scoring
        "PTS_PER36", "TS_PCT", "EFG_PCT", "FTA_RATE", "FG3A_RATE",
        # Playmaking
        "AST_PER36", "AST_TO_TOV",
        # Rebounding
        "REB_PER36", "OREB_PER36", "DREB_PER36",
        # Defense
        "STL_PER36", "BLK_PER36",
        # Volume
        "FGA_PER36",
    ]

    # Add advanced stats columns if present
    advanced_feature_cols = [
        "OFF_RATING", "DEF_RATING", "NET_RATING", "AST_PCT", "AST_RATIO",
        "OREB_PCT", "DREB_PCT", "REB_PCT", "USG_PCT", "PACE", "PIE",
    ]
    for col in advanced_feature_cols:
        if col in df.columns:
            feature_cols.append(col)

    available_cols = [c for c in id_cols + feature_cols if c in df.columns]
    result = df[available_cols].copy()

    return result
