"""Tests for ML model modules."""

import numpy as np
import pandas as pd
import pytest

from src.features.unified_features import UNIFIED_DIMENSIONS


class TestUnifiedFeatures:
    def test_zscore_normalization(self):
        """Verify z-scores have approximately mean=0, std=1."""
        from src.features.unified_features import _zscore_columns

        df = pd.DataFrame({
            "A": np.random.randn(100) * 5 + 10,
            "B": np.random.randn(100) * 2 + 3,
        })
        result = _zscore_columns(df, ["A", "B"])
        assert abs(result.mean()) < 0.5  # approximately 0
        assert abs(result.std() - 0.7) < 0.5  # avg of two z-scores

    def test_unified_dimensions_count(self):
        assert len(UNIFIED_DIMENSIONS) == 6


class TestBreakoutLabels:
    def test_breakout_threshold(self):
        from src.models.breakout_predictor import create_breakout_labels

        df = pd.DataFrame({
            "player_name": ["A", "A", "A", "B", "B", "B"],
            "season": ["2020", "2021", "2022", "2020", "2021", "2022"],
            "OVERALL_IMPACT": [0.0, 1.5, 1.5, 0.0, 0.3, 0.5],
        })
        result = create_breakout_labels(df)
        # Player A: 0->1.5 = breakout, 1.5->1.5 = not
        # Player B: 0->0.3 = not, 0.3->0.5 = not
        assert result["is_breakout"].sum() == 1


class TestModelCandidates:
    def test_impact_model_candidates(self):
        from src.models.impact_model import get_model_candidates
        candidates = get_model_candidates()
        assert "Ridge" in candidates
        assert "RandomForest" in candidates

    def test_classifier_candidates(self):
        from src.models.breakout_predictor import get_classifier_candidates
        candidates = get_classifier_candidates()
        assert "LogisticRegression" in candidates
        assert "RandomForest" in candidates
