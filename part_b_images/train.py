"""
Part B — Image Classification: football (soccer) event images.

What this script does (in order):
  1. Loads the raw images from data/<Class>/ (classes = folder names).
  2. Extracts HOG + colour-histogram features (see features.py):
     every image -> 1860 numbers. Results are cached in
     features_cache.npz so re-runs are fast.
  3. Splits 70% train / 15% validation / 15% test, STRATIFIED
     (each class keeps its share in every split), random_state=42.
  4. Fits StandardScaler + PCA (150 components) on the TRAIN set ONLY,
     then transforms validation / test with those fitted objects.
     (Fitting them on all the data would leak test information.)
  5. Tunes ONE hyperparameter per supervised model on VALIDATION only:
       - Logistic Regression: C in [0.01, 0.1, 1, 10]
       - KNN Classifier:      k in [1, 3, 5, 7, 11, 15, 21]
     The best value is then used to fit the final model on TRAIN only.
  6. K-Means (k=5, unsupervised): fitted on the TRAIN features WITHOUT
     labels. Each cluster is then mapped to the most frequent true label
     inside it (using TRAIN labels only), and test images are labelled
     by their cluster's label. Silhouette score is reported on TEST.
  7. Evaluates ONCE on the test set: accuracy, confusion matrix,
     precision / recall / F1 per class. Saves figures, models and
     results_b.json.

Run:
    python train.py            # from inside part_b_images/
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed; we save figures to files
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_DIM, extract_features

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_PATH = BASE_DIR / "features_cache.npz"
FIG_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR.parent / "models"
RESULTS_PATH = BASE_DIR / "results_b.json"

# Display names (folder name -> label shown in plots / reports)
DISPLAY = {
    "Corner_Kick": "Corner Kick",
    "Free_Kick": "Free Kick",
    "Penalty_kick": "Penalty Kick",
    "Red_Card": "Red Card",
    "Yellow_Card": "Yellow Card",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".jfif",
              ".tif", ".tiff"}
PCA_COMPONENTS = 150
LOGREG_C_VALUES = [0.01, 0.1, 1, 10]
KNN_K_VALUES = [1, 3, 5, 7, 11, 15, 21]


# --------------------------------------------------------------------------
# 1. Load the image list (+ original sizes, for the report)
# --------------------------------------------------------------------------
def load_file_list(data_dir: Path):
    """Return (paths, labels, class_names, original sizes).

    Classes are discovered from the folder names under data/, so adding
    a new folder (e.g. data/Foul/) adds a class with no code change.
    Corrupt / unreadable files are skipped and counted.
    """
    class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    paths, labels, sizes = [], [], []
    skipped = 0
    for ci, cls in enumerate(class_names):
        for p in sorted((data_dir / cls).iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                # Fully decode the image (not just verify the header):
                # a few files in this dataset are truncated and only fail
                # when the pixels are actually read, so verify() alone
                # would let them through and crash feature extraction.
                with Image.open(p) as img:
                    img.convert("RGB").load()
                    sizes.append(img.size)  # (width, height) BEFORE resizing
            except Exception:
                skipped += 1
                continue
            paths.append(str(p))
            labels.append(ci)
    print(f"Classes ({len(class_names)}): {class_names}")
    for ci, cls in enumerate(class_names):
        print(f"  {cls:<14} {labels.count(ci)} images")
    print(f"Total: {len(paths)} images, skipped {skipped} corrupt files")
    w = [s[0] for s in sizes]
    h = [s[1] for s in sizes]
    print(f"Original sizes: width {min(w)}-{max(w)} px (median {int(np.median(w))}), "
          f"height {min(h)}-{max(h)} px (median {int(np.median(h))})")
    return paths, np.array(labels), class_names, sizes


# --------------------------------------------------------------------------
# 2. Feature extraction (with a cache, so re-runs are fast)
# --------------------------------------------------------------------------
def extract_all(paths):
    """HOG + colour histogram for every image. Reuses features_cache.npz
    when the file list is unchanged, otherwise extracts and re-caches."""
    if CACHE_PATH.exists():
        try:
            cache = np.load(CACHE_PATH, allow_pickle=True)
            if list(cache["paths"]) == paths:
                print(f"Loaded cached features from {CACHE_PATH.name} "
                      f"({cache['X'].shape[0]} x {cache['X'].shape[1]})")
                return cache["X"]
        except Exception as e:
            print(f"Cache unreadable ({e}); re-extracting ...")
    print(f"Extracting HOG + colour features for {len(paths)} images ...")
    t0 = time.time()
    X = np.stack([extract_features(p) for p in paths]).astype(np.float32)
    print(f"  done in {time.time() - t0:.1f}s -> X shape {X.shape} "
          f"(feature dim = {FEATURE_DIM})")
    np.savez_compressed(CACHE_PATH, X=X, paths=np.array(paths))
    return X


# --------------------------------------------------------------------------
# 7. Figures / helpers
# --------------------------------------------------------------------------
def plot_confusion(cm, class_labels, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=30, ha="right")
    ax.set_yticklabels(class_labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


def per_class_metrics(y_true, y_pred, class_labels):
    """classification_report as a plain dict of per-class P / R / F1."""
    rep = classification_report(y_true, y_pred, target_names=class_labels,
                                output_dict=True, zero_division=0)
    return {c: {k: round(rep[c][k], 4)
                for k in ("precision", "recall", "f1-score", "support")}
            for c in class_labels}


def main():
    t_start = time.time()
    FIG_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1+2. Load + features -------------------------------------------
    paths, y, class_names, _sizes = load_file_list(DATA_DIR)
    labels = [DISPLAY.get(c, c) for c in class_names]
    X = extract_all(paths)
    assert X.shape[1] == FEATURE_DIM, (X.shape, FEATURE_DIM)

    # --- 3. Stratified 70 / 15 / 15 split -------------------------------
    # Step 1: hold out 15% as the TEST set (test_size=0.15 of the whole).
    # Step 2: split the remaining 85% into train (70% of whole) and
    # validation (15% of whole). 15% of the whole is 15/85 of the
    # remainder, hence test_size=0.15/0.85 in the second split — and the
    # SMALLER output of that split is the validation set.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15 / 0.85,
        random_state=RANDOM_STATE, stratify=y_trainval)
    n_tr, n_va, n_te = len(y_train), len(y_val), len(y_test)
    print(f"\nSplit (stratified, random_state={RANDOM_STATE}): "
          f"train {n_tr} / val {n_va} / test {n_te}")
    print("  train counts:", dict(Counter(y_train.tolist())))
    print("  val   counts:", dict(Counter(y_val.tolist())))
    print("  test  counts:", dict(Counter(y_test.tolist())))

    # --- 4. Scaler + PCA fitted on TRAIN only ---------------------------
    # A Pipeline does this correctly by construction: .fit() is called
    # on the training data only, and .predict() applies the SAME fitted
    # scaler/PCA to validation / test data.
    def make_pipeline(clf):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=PCA_COMPONENTS,
                        random_state=RANDOM_STATE)),
            ("clf", clf),
        ])

    # --- 5a. Logistic Regression: tune C on VALIDATION ------------------
    print("\n--- Logistic Regression: tuning C on validation ---")
    val_scores = {}
    for c in LOGREG_C_VALUES:
        pipe = make_pipeline(LogisticRegression(
            C=c, max_iter=1000, random_state=RANDOM_STATE))
        pipe.fit(X_train, y_train)
        acc = accuracy_score(y_val, pipe.predict(X_val))
        val_scores[c] = round(float(acc), 4)
        print(f"  C={c:<5}  val accuracy = {acc:.4f}")
    best_c = max(val_scores, key=val_scores.get)
    print(f"  -> best C = {best_c} (val accuracy {val_scores[best_c]:.4f})")
    logreg = make_pipeline(LogisticRegression(
        C=best_c, max_iter=1000, random_state=RANDOM_STATE))
    logreg.fit(X_train, y_train)

    # --- 5b. KNN Classifier: tune k on VALIDATION -----------------------
    print("\n--- KNN Classifier: tuning k on validation ---")
    val_scores_knn = {}
    for k in KNN_K_VALUES:
        pipe = make_pipeline(KNeighborsClassifier(n_neighbors=k))
        pipe.fit(X_train, y_train)
        acc = accuracy_score(y_val, pipe.predict(X_val))
        val_scores_knn[k] = round(float(acc), 4)
        print(f"  k={k:<3}  val accuracy = {acc:.4f}")
    best_k = max(val_scores_knn, key=val_scores_knn.get)
    print(f"  -> best k = {best_k} (val accuracy {val_scores_knn[best_k]:.4f})")
    knn = make_pipeline(KNeighborsClassifier(n_neighbors=best_k))
    knn.fit(X_train, y_train)

    # --- 6. K-Means (UNSUPERVISED): fit on TRAIN features, no labels ----
    print("\n--- K-Means (k=5, unsupervised): fit on train features ---")
    # Reuse the scaler+PCA already fitted inside the LogReg pipeline so
    # all three models see exactly the same 150-dim features.
    scaler = logreg.named_steps["scaler"]
    pca = logreg.named_steps["pca"]
    X_train_pca = pca.transform(scaler.transform(X_train))
    X_test_pca = pca.transform(scaler.transform(X_test))
    kmeans = KMeans(n_clusters=5, n_init=10, random_state=RANDOM_STATE)
    kmeans.fit(X_train_pca)
    # Map each cluster -> most frequent TRUE label inside it (TRAIN only).
    cluster_to_label = {}
    for cluster in range(5):
        members = y_train[kmeans.labels_ == cluster]
        most_common = Counter(members.tolist()).most_common(1)[0][0]
        cluster_to_label[cluster] = int(most_common)
    print("  cluster -> label mapping (from TRAIN labels only):")
    for cl, lab in sorted(cluster_to_label.items()):
        size = int((kmeans.labels_ == cl).sum())
        print(f"    cluster {cl}: {labels[lab]} ({size} train images)")
    y_pred_km = np.array([cluster_to_label[c]
                          for c in kmeans.predict(X_test_pca)])
    # Silhouette: how tight / separated the clusters are (-1 .. 1).
    # Computed on the TEST features, using the cluster assignment.
    sil = float(silhouette_score(X_test_pca, kmeans.predict(X_test_pca)))
    print(f"  Silhouette score (test): {sil:.4f}")

    # --- 7. Evaluate ONCE on the test set -------------------------------
    print("\n--- TEST SET (evaluated once, at the end) ---")
    results = {
        "classes": labels,
        "n_train": n_tr, "n_val": n_va, "n_test": n_te,
        "image_size": [64, 64],
        "feature": "HOG (1764) + RGB colour histogram (96) = 1860, "
                   "StandardScaler + PCA -> 150",
        "feature_dim_raw": FEATURE_DIM,
        "feature_dim_after_pca": PCA_COMPONENTS,
        "random_state": RANDOM_STATE,
    }
    for name, model, y_pred in [
        ("logistic_regression", logreg, logreg.predict(X_test)),
        ("knn", knn, knn.predict(X_test)),
        ("kmeans", kmeans, y_pred_km),
    ]:
        acc = float(accuracy_score(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n{name}: test accuracy = {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=labels,
                                    zero_division=0))
        plot_confusion(cm, labels, f"{name} — Confusion Matrix (test)",
                       FIG_DIR / f"confusion_{name}.png")
        results[name] = {
            "accuracy": round(acc, 4),
            "per_class": per_class_metrics(y_test, y_pred, labels),
            "confusion_matrix": cm.tolist(),
        }
        if name == "logistic_regression":
            results[name]["tuned"] = {"C_values": LOGREG_C_VALUES,
                                      "val_accuracy": val_scores,
                                      "best_C": best_c}
        if name == "knn":
            results[name]["tuned"] = {"k_values": KNN_K_VALUES,
                                      "val_accuracy": val_scores_knn,
                                      "best_k": best_k}
        if name == "kmeans":
            results[name]["silhouette_test"] = round(sil, 4)
            results[name]["cluster_to_label"] = {
                str(cl): labels[lab] for cl, lab in
                sorted(cluster_to_label.items())}

    # --- Save models (Pipelines incl. scaler + PCA) ---------------------
    # The GUI loads these files and calls .predict() on the 1860-dim
    # feature vector from features.extract_features() — no retraining.
    joblib.dump(logreg, MODELS_DIR / "part_b_logreg.pkl")
    joblib.dump(knn, MODELS_DIR / "part_b_knn.pkl")
    # K-Means needs its scaler+PCA too, so save it as a Pipeline as well.
    kmeans_pipe = Pipeline([
        ("scaler", scaler), ("pca", pca),
        ("clf", kmeans),
    ])
    joblib.dump(kmeans_pipe, MODELS_DIR / "part_b_kmeans.pkl")
    # Class order + cluster mapping, so the GUI can show label names.
    with open(MODELS_DIR / "part_b_config.json", "w") as f:
        json.dump({"classes": labels,
                   "folder_names": class_names,
                   "image_size": [64, 64],
                   "feature_dim": FEATURE_DIM,
                   "pca_components": PCA_COMPONENTS,
                   "kmeans_cluster_to_label": {
                       str(k): labels[v] for k, v in
                       sorted(cluster_to_label.items())}},
                  f, indent=2)
    print(f"\nSaved models to {MODELS_DIR}/part_b_{{logreg,knn,kmeans}}.pkl")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {RESULTS_PATH}")
    print(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
