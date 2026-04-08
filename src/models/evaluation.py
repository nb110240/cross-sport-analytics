"""Shared model evaluation utilities.

Cross-validation, SHAP explainability, confusion matrices,
calibration curves, and residual analysis.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_shap_analysis(model, X: np.ndarray, feature_names: list[str]) -> dict | None:
    """Run SHAP analysis on a fitted model.

    Returns dict with shap_values and expected_value, or None if SHAP unavailable.
    """
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed, skipping explainability analysis")
        return None

    # Determine appropriate explainer
    model_obj = model
    if hasattr(model, "named_steps"):  # Pipeline
        model_obj = model.named_steps.get("model", model[-1])

    model_type = type(model_obj).__name__

    if model_type in ("XGBRegressor", "XGBClassifier", "LGBMRegressor", "LGBMClassifier"):
        explainer = shap.TreeExplainer(model_obj)
        # For pipelines, need to transform X first
        if hasattr(model, "named_steps") and "scaler" in model.named_steps:
            X_transformed = model.named_steps["scaler"].transform(X)
        else:
            X_transformed = X
        sv = explainer.shap_values(X_transformed)
    elif model_type in ("RandomForestRegressor", "RandomForestClassifier"):
        explainer = shap.TreeExplainer(model_obj)
        sv = explainer.shap_values(X)
    else:
        # Linear / generic models — use KernelExplainer on a sample
        sample_size = min(100, len(X))
        bg = X[np.random.choice(len(X), sample_size, replace=False)]
        if hasattr(model, "named_steps") and "scaler" in model.named_steps:
            bg = model.named_steps["scaler"].transform(bg)
            X_transformed = model.named_steps["scaler"].transform(X)
        else:
            X_transformed = X
        explainer = shap.KernelExplainer(model_obj.predict, bg)
        sv = explainer.shap_values(X_transformed[:sample_size])

    logger.info("SHAP analysis complete")
    return {
        "shap_values": sv,
        "expected_value": explainer.expected_value,
        "feature_names": feature_names,
    }


def plot_shap_summary(shap_result: dict, X: np.ndarray, save_path: str | None = None):
    """Plot SHAP summary (beeswarm) plot."""
    import shap

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_result["shap_values"], X,
        feature_names=shap_result["feature_names"],
        show=False,
    )
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved SHAP summary to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          labels: list[str] | None = None,
                          save_path: str | None = None):
    """Plot confusion matrix."""
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, save_path: str | None = None):
    """Plot residual analysis for regression models."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Predicted vs Actual
    axes[0].scatter(y_pred, y_true, alpha=0.5, s=10)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title("Predicted vs Actual")

    # Residual distribution
    axes[1].hist(residuals, bins=30, edgecolor="black", alpha=0.7)
    axes[1].axvline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def format_results_table(results: dict) -> pd.DataFrame:
    """Format model comparison results as a clean DataFrame."""
    return pd.DataFrame(results).T.round(4)
