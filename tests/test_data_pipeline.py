"""Tests for data collection and preprocessing pipeline."""

import pandas as pd
import numpy as np
import pytest

from src.data.preprocessor import (
    clean_numeric_columns,
    filter_minimum_minutes,
    handle_missing_values,
    normalize_names,
    add_per_minute_stats,
)


class TestCleanNumericColumns:
    def test_converts_string_numbers(self):
        df = pd.DataFrame({"val": ["1.5", "2.0", "3.5"]})
        result = clean_numeric_columns(df, ["val"])
        assert result["val"].dtype == np.float64

    def test_coerces_non_numeric_to_nan(self):
        df = pd.DataFrame({"val": ["1.5", "bad", "3.5"]})
        result = clean_numeric_columns(df, ["val"])
        assert pd.isna(result["val"].iloc[1])


class TestFilterMinimumMinutes:
    def test_filters_below_threshold(self):
        df = pd.DataFrame({"MIN": [10, 30, 5], "GP": [50, 20, 80]})
        # Total: 500, 600, 400
        result = filter_minimum_minutes(df, min_minutes=500)
        assert len(result) == 2

    def test_keeps_all_above_threshold(self):
        df = pd.DataFrame({"MIN": [30, 30], "GP": [20, 20]})
        result = filter_minimum_minutes(df, min_minutes=500)
        assert len(result) == 2


class TestHandleMissingValues:
    def test_median_fill(self):
        df = pd.DataFrame({"val": [1.0, np.nan, 3.0]})
        result = handle_missing_values(df, strategy="median")
        assert result["val"].iloc[1] == 2.0

    def test_zero_fill(self):
        df = pd.DataFrame({"val": [1.0, np.nan, 3.0]})
        result = handle_missing_values(df, strategy="zero")
        assert result["val"].iloc[1] == 0.0


class TestNormalizeNames:
    def test_strips_whitespace(self):
        df = pd.DataFrame({"PLAYER_NAME": ["  lebron james  ", "kevin durant"]})
        result = normalize_names(df)
        assert result["PLAYER_NAME"].iloc[0] == "Lebron James"


class TestPerMinuteStats:
    def test_per36_calculation(self):
        df = pd.DataFrame({"PTS": [20.0], "MIN": [30.0], "GP": [10]})
        result = add_per_minute_stats(df, ["PTS"])
        expected = (20.0 * 10) / (30.0 * 10) * 36
        assert abs(result["PTS_per36"].iloc[0] - expected) < 0.01
