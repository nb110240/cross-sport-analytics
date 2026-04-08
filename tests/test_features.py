"""Tests for feature engineering modules."""

import numpy as np
import pandas as pd
import pytest

from src.features.nba_features import (
    compute_shooting_features,
    compute_per36_stats,
    compute_playmaking_features,
)
from src.features.soccer_features import (
    compute_per90_stats,
    compute_passing_features,
    compute_shooting_features as soccer_shooting,
    compute_defensive_features,
)


class TestNBAShootingFeatures:
    def test_true_shooting_pct(self):
        df = pd.DataFrame({"PTS": [25], "FGA": [20], "FTA": [5], "FGM": [10], "FG3M": [3]})
        result = compute_shooting_features(df)
        tsa = 2 * (20 + 0.44 * 5)
        expected_ts = 25 / tsa
        assert abs(result["TS_PCT"].iloc[0] - expected_ts) < 0.001

    def test_zero_fga_returns_zero(self):
        df = pd.DataFrame({"PTS": [0], "FGA": [0], "FTA": [0], "FGM": [0], "FG3M": [0]})
        result = compute_shooting_features(df)
        assert result["TS_PCT"].iloc[0] == 0


class TestNBAPer36:
    def test_per36_scaling(self):
        df = pd.DataFrame({"PTS": [20.0], "MIN": [30.0], "GP": [10]})
        result = compute_per36_stats(df)
        assert abs(result["PTS_PER36"].iloc[0] - 24.0) < 0.01


class TestPlaymaking:
    def test_ast_to_tov_ratio(self):
        df = pd.DataFrame({"AST": [8.0], "TOV": [2.0]})
        result = compute_playmaking_features(df)
        assert result["AST_TO_TOV"].iloc[0] == 4.0


class TestSoccerPer90:
    def test_per90_conversion(self):
        df = pd.DataFrame({"goals": [5], "minutes_played": [450]})
        result = compute_per90_stats(df)
        assert abs(result["goals_p90"].iloc[0] - 1.0) < 0.01


class TestSoccerPassing:
    def test_pass_completion_pct(self):
        df = pd.DataFrame({"passes": [100], "pass_completions": [85]})
        result = compute_passing_features(df)
        assert result["pass_completion_pct"].iloc[0] == 85.0


class TestSoccerShooting:
    def test_xg_per_shot(self):
        df = pd.DataFrame({"shots": [10], "goals": [3], "xg": [2.5]})
        result = soccer_shooting(df)
        assert result["xg_per_shot"].iloc[0] == 0.25
        assert result["goal_conversion_rate"].iloc[0] == 0.3


class TestSoccerDefense:
    def test_defensive_actions(self):
        df = pd.DataFrame({
            "pressure": [10], "tackle": [5], "interception": [3], "block": [2],
            "minutes_played": [90],
        })
        result = compute_defensive_features(df)
        assert result["defensive_actions"].iloc[0] == 20
        assert abs(result["defensive_actions_p90"].iloc[0] - 20.0) < 0.01
