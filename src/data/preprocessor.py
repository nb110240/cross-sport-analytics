"""Data preprocessing utilities.

Handles cleaning, null handling, type casting, and filtering
for both NBA and soccer datasets.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_numeric_columns(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Convert columns to numeric, coercing errors to NaN."""
    if columns is None:
        columns = df.select_dtypes(include=["object"]).columns.tolist()

    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def filter_minimum_minutes(df: pd.DataFrame, min_minutes: int = 500,
                           minutes_col: str = "MIN", games_col: str = "GP") -> pd.DataFrame:
    """Filter to players meeting minimum minutes threshold."""
    if minutes_col in df.columns and games_col in df.columns:
        total_minutes = df[minutes_col] * df[games_col]
        mask = total_minutes >= min_minutes
        filtered = df[mask].copy()
        logger.info(f"Filtered from {len(df)} to {len(filtered)} rows (≥{min_minutes} min)")
        return filtered
    return df


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Handle missing values in numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if strategy == "median":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    elif strategy == "mean":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    elif strategy == "zero":
        df[numeric_cols] = df[numeric_cols].fillna(0)

    return df


def normalize_names(df: pd.DataFrame, name_col: str = "PLAYER_NAME") -> pd.DataFrame:
    """Standardize player name formatting."""
    if name_col in df.columns:
        df[name_col] = df[name_col].str.strip().str.title()
    return df


def add_per_minute_stats(df: pd.DataFrame, stat_cols: list[str],
                         minutes_col: str = "MIN", games_col: str = "GP",
                         per: int = 36) -> pd.DataFrame:
    """Add per-36-minute (or per-N) stats."""
    total_min = df[minutes_col] * df[games_col]
    for col in stat_cols:
        if col in df.columns:
            df[f"{col}_per{per}"] = (df[col] * df[games_col]) / total_min * per
    return df
