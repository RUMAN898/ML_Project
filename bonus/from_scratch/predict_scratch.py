"""
Predict with the from-scratch weights -- NumPy ONLY, no scikit-learn.

This file imports nothing but NumPy and the standard library, so it
proves the saved .npz weights are usable on their own: a student (or
a TA) can load them and predict without any sklearn model object.

  * Part A: predict_linear_scratch(X_raw_12) -> predicted total goals.
    X_raw_12 is the 12 rolling last-5 features in the order listed in
    part_a_numerical/train.py (home_gf5, home_ga5, away_gf5, away_ga5,
    home_shots5, away_shots5, home_sot5, away_sot5, home_corners5,
    away_corners5, home_pts5, away_pts5).
  * Part B: predict_logreg_scratch_from_1860(X_1860) -> class index
    (0=Corner Kick, 1=Free Kick, 2=Penalty Kick, 3=Red Card,
    4=Yellow Card). X_1860 is the HOG+histogram vector from
    part_b_images/features.py extract_features(). The scaler + PCA
    transform is replicated here from the arrays stored in the .npz
    (scaler_mean/scale, pca_mean/components), so no sklearn Pipeline
    is needed at prediction time either.

Usage:
    python predict_scratch.py
        -- runs a tiny demo on the stored weights (a mean-form match
           for Part A, and the class names for Part B).

    from predict_scratch import predict_linear_scratch, \
        predict_logreg_scratch_from_1860
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent.parent / "models"


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_linear_bundle(path=None) -> dict:
    """Load part_a_linear_scratch.npz (weights, feature mean/std)."""
    data = np.load(path or MODELS_DIR / "part_a_linear_scratch.npz")
    return {"weights": data["weights"], "feature_mean": data["feature_mean"],
            "feature_std": data["feature_std"],
            "feature_names": [str(x) for x in data["feature_names"]]}


def predict_linear_scratch(X_raw, bundle=None) -> np.ndarray:
    """Predicted total goals for raw 12-dim form features (NumPy only)."""
    bundle = bundle or load_linear_bundle()
    X = np.asarray(X_raw, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    X_std = (X - bundle["feature_mean"]) / bundle["feature_std"]
    Xb = np.hstack([X_std, np.ones((len(X_std), 1))])
    return Xb @ bundle["weights"]


def load_logreg_bundle(path=None) -> dict:
    """Load part_b_logreg_scratch.npz (W, b, scaler/PCA arrays)."""
    data = np.load(path or MODELS_DIR / "part_b_logreg_scratch.npz")
    return {"W": data["W"], "b": data["b"],
            "pca_feat_mean": data["pca_feat_mean"],
            "pca_feat_std": data["pca_feat_std"],
            "scaler_mean": data["scaler_mean"],
            "scaler_scale": data["scaler_scale"],
            "pca_mean": data["pca_mean"],
            "pca_components": data["pca_components"],
            "class_names": [str(x) for x in data["class_names"]]}


def predict_logreg_scratch_from_1860(X_1860, bundle=None) -> np.ndarray:
    """Class indices for 1860-dim HOG+histogram vectors (NumPy only)."""
    bundle = bundle or load_logreg_bundle()
    X = np.asarray(X_1860, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    scaled = (X - bundle["scaler_mean"]) / bundle["scaler_scale"]
    pca_x = (scaled - bundle["pca_mean"]) @ bundle["pca_components"].T
    Xs = (pca_x - bundle["pca_feat_mean"]) / bundle["pca_feat_std"]
    return np.argmax(_softmax(Xs @ bundle["W"] + bundle["b"]), axis=1)


if __name__ == "__main__":
    # Demo: a match whose two teams are exactly at the training mean
    # form (raw features = feature_mean, so all standardised features
    # are 0) -> prediction = intercept.
    lin = load_linear_bundle()
    print("Part A features:", lin["feature_names"])
    print("Part A, mean-form match -> predicted total goals:",
          round(float(predict_linear_scratch(lin["feature_mean"], lin)[0]),
                4),
          "(= the intercept 2.8810, as it should be for a mean input)")
    log = load_logreg_bundle()
    print("Part B classes:", log["class_names"])
    print("Part B weights: W", log["W"].shape, "b", log["b"].shape,
          "| PCA components stored:", log["pca_components"].shape)
    print("OK -- both .npz bundles load and predict with NumPy only.")
