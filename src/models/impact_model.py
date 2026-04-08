"""Player Impact Score model (supervised regression).

Predicts player impact on team success from individual stats.
Target: on/off net rating (NBA) / team goal diff per 90 (soccer).
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.unified_features import UNIFIED_DIMENSIONS
from src.models.evaluation import run_shap_analysis

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")


def get_model_candidates() -> dict:
    """Return dictionary of model candidates to compare."""
    candidates = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
    }

    try:
        from xgboost import XGBRegressor
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, verbosity=0,
        )
    except ImportError:
        logger.warning("XGBoost not installed, skipping")

    try:
        from lightgbm import LGBMRegressor
        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, verbose=-1,
        )
    except ImportError:
        logger.warning("LightGBM not installed, skipping")

    return candidates


def train_impact_model(
    features: pd.DataFrame,
    target_col: str = "OVERALL_IMPACT",
    feature_cols: list[str] | None = None,
    cv_folds: int = 5,
) -> dict:
    """Train and compare multiple regression models for player impact.

    Args:
        features: DataFrame with features and target.
        target_col: Column name of the target variable.
        feature_cols: Feature columns to use. Defaults to unified dimensions.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dict with best model, all results, and SHAP values.
    """
    feature_cols = feature_cols or [d for d in UNIFIED_DIMENSIONS if d != target_col]

    X = features[feature_cols].values
    y = features[target_col].values

    # Remove NaN rows
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X, y = X[mask], y[mask]

    candidates = get_model_candidates()
    results = {}

    for name, model in candidates.items():
        logger.info(f"Training {name}...")

        rmse_scores = -cross_val_score(model, X, y, cv=cv_folds, scoring="neg_root_mean_squared_error")
        mae_scores = -cross_val_score(model, X, y, cv=cv_folds, scoring="neg_mean_absolute_error")
        r2_scores = cross_val_score(model, X, y, cv=cv_folds, scoring="r2")

        results[name] = {
            "rmse_mean": rmse_scores.mean(),
            "rmse_std": rmse_scores.std(),
            "mae_mean": mae_scores.mean(),
            "r2_mean": r2_scores.mean(),
            "r2_std": r2_scores.std(),
        }

        logger.info(f"  {name}: RMSE={rmse_scores.mean():.4f}±{rmse_scores.std():.4f}, "
                     f"R²={r2_scores.mean():.4f}±{r2_scores.std():.4f}")

    # Select best model by R²
    best_name = max(results, key=lambda k: results[k]["r2_mean"])
    best_model = candidates[best_name]
    best_model.fit(X, y)

    logger.info(f"Best model: {best_name} (R²={results[best_name]['r2_mean']:.4f})")

    # SHAP analysis
    shap_values = run_shap_analysis(best_model, X, feature_cols)

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "impact_model.joblib"
    joblib.dump({"model": best_model, "name": best_name, "features": feature_cols}, model_path)
    logger.info(f"Saved model to {model_path}")

    return {
        "best_model": best_model,
        "best_name": best_name,
        "results": results,
        "shap_values": shap_values,
        "feature_names": feature_cols,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Would load unified features and run training
    print("Run via notebook or import train_impact_model()")
