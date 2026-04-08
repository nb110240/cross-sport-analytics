"""Soccer-specific feature engineering.

Computes per-90-minute stats from StatsBomb event data.
"""

import numpy as np
import pandas as pd


def compute_per90_stats(df: pd.DataFrame, minutes_col: str = "minutes_played") -> pd.DataFrame:
    """Convert counting stats to per-90-minute rates."""
    df = df.copy()

    # Approximate minutes from matches (90 per match as estimate if no minutes column)
    if minutes_col not in df.columns:
        df[minutes_col] = df.get("matches_with_events", 1) * 75  # conservative estimate

    mins = df[minutes_col]

    counting_cols = [
        "shots", "goals", "xg", "passes", "pass_completions", "assists",
        "key_passes", "carries", "pressure", "tackle", "interception", "block",
    ]

    for col in counting_cols:
        if col in df.columns:
            df[f"{col}_p90"] = np.where(mins > 0, df[col] / mins * 90, 0)

    return df


def compute_passing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute passing efficiency features."""
    df = df.copy()

    passes = df.get("passes", 0)
    completions = df.get("pass_completions", 0)
    df["pass_completion_pct"] = np.where(passes > 0, completions / passes * 100, 0)

    return df


def compute_shooting_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute shooting quality features."""
    df = df.copy()

    shots = df.get("shots", 0)
    goals = df.get("goals", 0)
    xg = df.get("xg", 0)

    df["xg_per_shot"] = np.where(shots > 0, xg / shots, 0)
    df["goal_conversion_rate"] = np.where(shots > 0, goals / shots, 0)
    df["goals_minus_xg"] = goals - xg  # overperformance

    return df


def compute_defensive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute combined defensive metrics."""
    df = df.copy()

    for col in ["pressure", "tackle", "interception", "block"]:
        if col not in df.columns:
            df[col] = 0

    df["defensive_actions"] = df["pressure"] + df["tackle"] + df["interception"] + df["block"]

    mins = df.get("minutes_played", df.get("matches_with_events", 1) * 75)
    df["defensive_actions_p90"] = np.where(mins > 0, df["defensive_actions"] / mins * 90, 0)

    return df


def compute_all_soccer_features(player_stats: pd.DataFrame) -> pd.DataFrame:
    """Build the full soccer feature matrix.

    Args:
        player_stats: Aggregated player-season stats from StatsBomb.

    Returns:
        One row per player-season with ~25 features.
    """
    df = player_stats.copy()

    # Lowercase column names for consistency
    df.columns = [c.lower() for c in df.columns]

    df = compute_per90_stats(df)
    df = compute_passing_features(df)
    df = compute_shooting_features(df)
    df = compute_defensive_features(df)

    # Goal contributions
    goals_p90 = df.get("goals_p90", 0)
    assists_p90 = df.get("assists_p90", 0)
    df["goal_contributions_p90"] = goals_p90 + assists_p90

    # Select final columns
    id_cols = ["player", "competition_id", "season_id", "competition_name",
               "season_name", "matches_with_events"]

    feature_cols = [
        # Scoring
        "goals_p90", "xg_p90", "shots_p90", "xg_per_shot", "goal_conversion_rate",
        "goals_minus_xg",
        # Playmaking
        "assists_p90", "key_passes_p90",
        # Passing
        "passes_p90", "pass_completion_pct",
        # Carrying
        "carries_p90",
        # Defense
        "pressure_p90", "tackle_p90", "interception_p90", "block_p90",
        "defensive_actions_p90",
        # Combined
        "goal_contributions_p90",
    ]

    available_cols = [c for c in id_cols + feature_cols if c in df.columns]
    return df[available_cols].copy()
