import json
import time
from collections import Counter

import joblib
import numpy as np

from config import (DISPLAY, FIG_DIR, KMEANS_CLUSTERS, KNN_K_VALUES,
                    LOGREG_C_VALUES, MODELS_DIR, PCA_COMPONENTS,
                    RANDOM_STATE, RESULTS_PATH)
from data import load_dataset
from evaluate import (accuracy, confusion, per_class, print_report,
                      save_confusion_png)
from features import FEATURE_DIM
from models import build_kmeans, build_knn, build_logreg
from split import split_train_val_test


def main():
    started = time.time()
    FIG_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. images -> numbers ------------------------------------------
    X, y, folder_names = load_dataset()
    class_labels = [DISPLAY.get(name, name) for name in folder_names]
    print(f"Feature matrix: {X.shape} (expected {FEATURE_DIM} per image)")
    print(f"Images per class: {Counter(y.tolist())}")

    # --- 2. split -------------------------------------------------------
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)

    # --- 3a. Logistic Regression: which C? (validation only) ------------
    print("\nLogistic Regression -- tuning C on the validation set")
    logreg_val_scores = {}
    for C in LOGREG_C_VALUES:
        model = build_logreg(C)
        model.fit(X_train, y_train)
        score = accuracy(y_val, model.predict(X_val))
        logreg_val_scores[C] = score
        print(f"  C = {C:<6} validation accuracy = {score:.4f}")
    best_C = max(logreg_val_scores, key=logreg_val_scores.get)
    print(f"  -> best C = {best_C} "
          f"(validation accuracy {logreg_val_scores[best_C]:.4f})")

    # --- 3b. KNN: which k? (validation only) ---------------------------
    print("\nKNN -- tuning k on the validation set")
    knn_val_scores = {}
    for k in KNN_K_VALUES:
        model = build_knn(k)
        model.fit(X_train, y_train)
        score = accuracy(y_val, model.predict(X_val))
        knn_val_scores[k] = score
        print(f"  k = {k:<3} validation accuracy = {score:.4f}")
    best_k = max(knn_val_scores, key=knn_val_scores.get)
    print(f"  -> best k = {best_k} "
          f"(validation accuracy {knn_val_scores[best_k]:.4f})")

    # --- 4. fit the final models on TRAIN only -------------------------
    logreg = build_logreg(best_C)
    logreg.fit(X_train, y_train)

    knn = build_knn(best_k)
    knn.fit(X_train, y_train)

    # --- K-Means: unsupervised, so it only sees the training features ---
    print("\nK-Means -- fitted on the training features, without labels")
    kmeans = build_kmeans()
    kmeans.fit(X_train)
    train_clusters = kmeans.named_steps["clf"].labels_

    # Each cluster gets the label most of its TRAINING images have.
    cluster_to_label = {}
    for cluster in range(KMEANS_CLUSTERS):
        members = y_train[train_clusters == cluster]
        if len(members) == 0:
            cluster_to_label[cluster] = 0
            continue
        cluster_to_label[cluster] = int(Counter(members.tolist()).most_common(1)[0][0])
        print(f"  cluster {cluster}: {len(members)} training images, "
              f"named '{class_labels[cluster_to_label[cluster]]}'")

    test_clusters = kmeans.predict(X_test)
    kmeans_predictions = np.array(
        [cluster_to_label[c] for c in test_clusters])

    # --- 5. evaluate once on the test set ------------------------------
    print("\n================ TEST SET (evaluated once) ================")
    results = {
        "classes": class_labels,
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test": len(y_test),
        "image_size": [64, 64],
        "feature": "HOG (1764) + RGB colour histogram (96) = 1860",
        "feature_dim_raw": FEATURE_DIM,
        "feature_dim_after_pca": PCA_COMPONENTS,
        "random_state": RANDOM_STATE,
        "logistic_regression": {},
        "knn": {},
        "kmeans": {},
    }

    for name, predictions in (
            ("logistic_regression", logreg.predict(X_test)),
            ("knn", knn.predict(X_test)),
            ("kmeans", kmeans_predictions)):
        print_report(name, y_test, predictions, class_labels)
        save_confusion_png(confusion(y_test, predictions), class_labels,
                           f"{name} -- confusion matrix (test)",
                           FIG_DIR / f"confusion_{name}.png")
        results[name]["accuracy"] = accuracy(y_test, predictions)
        results[name]["per_class"] = per_class(y_test, predictions, class_labels)
        results[name]["confusion_matrix"] = confusion(y_test, predictions).tolist()

    results["logistic_regression"]["tuned"] = {
        "C_values": LOGREG_C_VALUES,
        "val_accuracy": {str(k): v for k, v in logreg_val_scores.items()},
        "best_C": best_C,
    }
    results["knn"]["tuned"] = {
        "k_values": KNN_K_VALUES,
        "val_accuracy": {str(k): v for k, v in knn_val_scores.items()},
        "best_k": best_k,
        "metric": "cosine",
        "weights": "distance",
    }
    results["kmeans"]["cluster_to_label"] = {
        str(cluster): class_labels[label]
        for cluster, label in sorted(cluster_to_label.items())
    }

    # --- 6. save everything the GUI needs ------------------------------
    joblib.dump(logreg, MODELS_DIR / "part_b_logreg.pkl")
    joblib.dump(knn, MODELS_DIR / "part_b_knn.pkl")
    joblib.dump(kmeans, MODELS_DIR / "part_b_kmeans.pkl")

    with open(MODELS_DIR / "part_b_config.json", "w") as file:
        json.dump({
            "classes": class_labels,
            "folder_names": folder_names,
            "image_size": [64, 64],
            "feature_dim": FEATURE_DIM,
            "pca_components": PCA_COMPONENTS,
            "kmeans_cluster_to_label": {
                str(cluster): class_labels[label]
                for cluster, label in sorted(cluster_to_label.items())
            },
        }, file, indent=2)

    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=2)

    print(f"\nModels saved to {MODELS_DIR}")
    print(f"Numbers saved to {RESULTS_PATH}")
    print(f"Total time: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
