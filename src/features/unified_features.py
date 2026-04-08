"""Cross-sport unified feature engineering.

Maps NBA and soccer features into 6 abstract dimensions
using z-score normalization within each sport.
"""

import numpy as np
import pandas as pd
from scipy import stats


# Mapping: unified dimension -> sport-specific columns
NBA_DIMENSION_MAP = {
    "SCORING_EFFICIENCY": ["TS_PCT", "EFG_PCT"],
    "SCORING_VOLUME": ["PTS_PER36", "FGA_PER36"],
    "PLAYMAKING": ["AST_PER36", "AST_TO_TOV"],
    "DEFENSIVE_IMPACT": ["STL_PER36", "BLK_PER36"],
    "PROGRESSION": ["AST_PCT", "PACE"],
    "OVERALL_IMPACT": ["NET_RATING", "PIE"],
}

SOCCER_DIMENSION_MAP = {
    "SCORING_EFFICIENCY": ["xg_per_shot", "goal_conversion_rate"],
    "SCORING_VOLUME": ["shots_p90", "xg_p90"],
    "PLAYMAKING": ["assists_p90", "key_passes_p90"],
    "DEFENSIVE_IMPACT": ["pressure_p90", "tackle_p90", "interception_p90"],
    "PROGRESSION": ["carries_p90", "passes_p90"],
    "OVERALL_IMPACT": ["goal_contributions_p90", "defensive_actions_p90"],
}

UNIFIED_DIMENSIONS = [
    "SCORING_EFFICIENCY",
    "SCORING_VOLUME",
    "PLAYMAKING",
    "DEFENSIVE_IMPACT",
    "PROGRESSION",
    "OVERALL_IMPACT",
]


def _zscore_columns(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Compute mean z-score across multiple columns.

    Each column is z-scored independently, then averaged to produce
    a single dimension score.
    """
    available = [c for c in columns if c in df.columns]
    if not available:
        return pd.Series(0.0, index=df.index)

    z_scores = pd.DataFrame(index=df.index)
    for col in available:
        vals = pd.to_numeric(df[col], errors="coerce")
        z = stats.zscore(vals, nan_policy="omit")
        z_scores[col] = pd.Series(z, index=df.index)

    return z_scores.mean(axis=1).fillna(0)


def compute_unified_dimensions(
    nba_features: pd.DataFrame, soccer_features: pd.DataFrame
) -> pd.DataFrame:
    """Map both sports into unified 6-dimension feature space.

    Each dimension is a z-score (mean=0, std=1) within sport,
    so +2.0 means elite in that dimension regardless of sport.

    Returns:
        DataFrame with player identifiers, sport label, and 6 dimension scores.
    """
    records = []

    # NBA
    for dim in UNIFIED_DIMENSIONS:
        cols = NBA_DIMENSION_MAP.get(dim, [])
        nba_features[dim] = _zscore_columns(nba_features, cols)

    for _, row in nba_features.iterrows():
        record = {
            "player_name": row.get("PLAYER_NAME", "Unknown"),
            "player_id": str(row.get("PLAYER_ID", "")),
            "season": row.get("SEASON", ""),
            "sport": "NBA",
        }
        for dim in UNIFIED_DIMENSIONS:
            record[dim] = row.get(dim, 0)
        records.append(record)

    # Soccer
    for dim in UNIFIED_DIMENSIONS:
        cols = SOCCER_DIMENSION_MAP.get(dim, [])
        soccer_features[dim] = _zscore_columns(soccer_features, cols)

    for _, row in soccer_features.iterrows():
        record = {
            "player_name": row.get("player", "Unknown"),
            "player_id": "",
            "season": row.get("season_name", ""),
            "sport": "Soccer",
        }
        for dim in UNIFIED_DIMENSIONS:
            record[dim] = row.get(dim, 0)
        records.append(record)

    unified = pd.DataFrame(records)

    # Ensure dimensions are float
    for dim in UNIFIED_DIMENSIONS:
        unified[dim] = pd.to_numeric(unified[dim], errors="coerce").fillna(0)

    return unified
