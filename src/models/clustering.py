"""Player archetype discovery via clustering.

Uses K-Means, Gaussian Mixture Models, and DBSCAN on unified
cross-sport features to find natural player groupings.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.features.unified_features import UNIFIED_DIMENSIONS

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")

ARCHETYPE_NAMES = {
    0: "The Floor General",
    1: "The Anchor Defender",
    2: "The Volume Scorer",
    3: "The Two-Way Star",
    4: "The Efficient Role Player",
    5: "The Playmaking Creator",
    6: "The Athletic Disruptor",
    7: "The Stretch Shooter",
}


def find_optimal_k(X: np.ndarray, k_range: range = range(5, 13)) -> dict:
    """Evaluate K-Means for different k values using silhouette and inertia."""
    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        results[k] = {
            "silhouette": sil,
            "inertia": km.inertia_,
            "model": km,
            "labels": labels,
        }
        logger.info(f"  k={k}: silhouette={sil:.4f}, inertia={km.inertia_:.1f}")

    return results


def train_clustering(
    features: pd.DataFrame,
    feature_cols: list[str] | None = None,
    k_range: range = range(5, 13),
) -> dict:
    """Run clustering pipeline on unified features.

    Args:
        features: DataFrame with unified dimension scores.
        feature_cols: Columns to cluster on. Defaults to unified dimensions.
        k_range: Range of k values to try.

    Returns:
        Dict with best model, labels, GMM soft assignments, and DBSCAN outliers.
    """
    feature_cols = feature_cols or UNIFIED_DIMENSIONS

    X_raw = features[feature_cols].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    # Remove NaN rows
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    features_clean = features[mask].copy()

    # K-Means with multiple k
    logger.info("Running K-Means for multiple k values...")
    km_results = find_optimal_k(X, k_range)

    # Best k by silhouette
    best_k = max(km_results, key=lambda k: km_results[k]["silhouette"])
    best_km = km_results[best_k]["model"]
    best_labels = km_results[best_k]["labels"]

    logger.info(f"Best k={best_k} (silhouette={km_results[best_k]['silhouette']:.4f})")

    # Gaussian Mixture Model for soft assignments
    logger.info(f"Fitting GMM with k={best_k}...")
    gmm = GaussianMixture(n_components=best_k, random_state=42, covariance_type="full")
    gmm_labels = gmm.fit_predict(X)
    gmm_probs = gmm.predict_proba(X)

    # DBSCAN for outlier detection
    logger.info("Running DBSCAN for outlier detection...")
    dbscan = DBSCAN(eps=1.5, min_samples=5)
    dbscan_labels = dbscan.fit_predict(X)
    n_outliers = (dbscan_labels == -1).sum()
    logger.info(f"DBSCAN found {n_outliers} outliers")

    # UMAP embedding
    try:
        import umap
        logger.info("Computing UMAP embedding...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedding = reducer.fit_transform(X)
    except ImportError:
        logger.warning("umap-learn not installed, skipping embedding")
        embedding = None

    # Assign labels
    features_clean = features_clean.copy()
    features_clean["cluster"] = best_labels
    features_clean["cluster_name"] = features_clean["cluster"].map(
        lambda c: ARCHETYPE_NAMES.get(c, f"Cluster {c}")
    )
    features_clean["is_outlier"] = dbscan_labels == -1

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "clustering_model.joblib"
    joblib.dump({
        "kmeans": best_km, "gmm": gmm, "scaler": scaler,
        "best_k": best_k, "features": feature_cols,
    }, model_path)
    logger.info(f"Saved clustering model to {model_path}")

    return {
        "features": features_clean,
        "kmeans": best_km,
        "gmm": gmm,
        "gmm_probs": gmm_probs,
        "best_k": best_k,
        "km_results": {k: {"silhouette": v["silhouette"], "inertia": v["inertia"]}
                       for k, v in km_results.items()},
        "embedding": embedding,
        "n_outliers": n_outliers,
    }
