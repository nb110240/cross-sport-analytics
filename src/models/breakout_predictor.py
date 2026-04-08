"""Breakout season predictor (binary classification).

Predicts which players will have a breakout next season,
defined as impact z-score increase >= 1.0 std dev.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.evaluation import run_shap_analysis

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
BREAKOUT_THRESHOLD = 1.0  # z-score increase to qualify as "breakout"


def create_breakout_labels(features: pd.DataFrame,
                           impact_col: str = "OVERALL_IMPACT",
                           player_col: str = "player_name",
                           season_col: str = "season") -> pd.DataFrame:
    """Create breakout labels by comparing consecutive seasons.

    A breakout = impact z-score increase >= BREAKOUT_THRESHOLD from season N to N+1.
    """
    df = features.sort_values([player_col, season_col]).copy()

    # Compute year-over-year change in impact
    df["impact_prev"] = df.groupby(player_col)[impact_col].shift(1)
    df["impact_change"] = df[impact_col] - df["impact_prev"]

    # Label breakouts
    df["is_breakout"] = (df["impact_change"] >= BREAKOUT_THRESHOLD).astype(int)

    # Drop rows without a previous season
    df = df.dropna(subset=["impact_prev"])

    breakout_pct = df["is_breakout"].mean() * 100
    logger.info(f"Breakout rate: {breakout_pct:.1f}% ({df['is_breakout'].sum()}/{len(df)})")

    return df


def compute_trend_features(features: pd.DataFrame,
                           player_col: str = "player_name") -> pd.DataFrame:
    """Compute trend features for breakout prediction.

    Features from season N used to predict breakout in N+1:
    - Previous season stats
    - 2-season stat trends (slope)
    - Minutes trend
    """
    df = features.copy()

    # Previous season features (these become our predictors)
    trend_cols = ["SCORING_VOLUME", "SCORING_EFFICIENCY", "PLAYMAKING",
                  "DEFENSIVE_IMPACT", "PROGRESSION", "OVERALL_IMPACT"]

    for col in trend_cols:
        if col in df.columns:
            df[f"{col}_prev"] = df.groupby(player_col)[col].shift(1)
            # 2-season trend: current - 2 seasons ago
            df[f"{col}_trend"] = df[col] - df.groupby(player_col)[col].shift(2)

    return df


def get_classifier_candidates() -> dict:
    """Return dictionary of classifier candidates."""
    candidates = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42, class_weight="balanced",
        ),
    }

    try:
        from xgboost import XGBClassifier
        # Compute scale_pos_weight dynamically during training
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            random_state=42, verbosity=0, eval_metric="logloss",
        )
    except ImportError:
        logger.warning("XGBoost not installed, skipping")

    return candidates


def train_breakout_model(
    features: pd.DataFrame,
    target_col: str = "is_breakout",
    feature_cols: list[str] | None = None,
    cv_folds: int = 5,
) -> dict:
    """Train and compare classifiers for breakout prediction.

    Args:
        features: DataFrame with features and breakout labels.
        target_col: Binary target column name.
        feature_cols: Predictor columns.
        cv_folds: Number of stratified CV folds.

    Returns:
        Dict with best model, all results, SHAP values.
    """
    if feature_cols is None:
        # Use previous-season features + trends
        feature_cols = [c for c in features.columns
                        if c.endswith("_prev") or c.endswith("_trend")]

    available = [c for c in feature_cols if c in features.columns]
    df = features.dropna(subset=available + [target_col])

    X = df[available].values
    y = df[target_col].values

    mask = ~np.isnan(X).any(axis=1)
    X, y = X[mask], y[mask]

    candidates = get_classifier_candidates()
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}

    for name, model in candidates.items():
        logger.info(f"Training {name}...")

        y_pred_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        auc = roc_auc_score(y, y_pred_proba)
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)

        results[name] = {
            "roc_auc": auc,
            "precision": report.get("1", {}).get("precision", 0),
            "recall": report.get("1", {}).get("recall", 0),
            "f1": report.get("1", {}).get("f1-score", 0),
        }

        logger.info(f"  {name}: AUC={auc:.4f}, Precision={results[name]['precision']:.4f}, "
                     f"Recall={results[name]['recall']:.4f}")

    # Best by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = candidates[best_name]
    best_model.fit(X, y)

    logger.info(f"Best model: {best_name} (AUC={results[best_name]['roc_auc']:.4f})")

    # SHAP
    shap_values = run_shap_analysis(best_model, X, available)

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "breakout_model.joblib"
    joblib.dump({"model": best_model, "name": best_name, "features": available}, model_path)

    return {
        "best_model": best_model,
        "best_name": best_name,
        "results": results,
        "shap_values": shap_values,
        "feature_names": available,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Run via notebook or import train_breakout_model()")
