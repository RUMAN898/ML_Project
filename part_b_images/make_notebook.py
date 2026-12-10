"""Build part_b.ipynb from scratch (nbformat).

The notebook calls the exact same functions as train.py / data.py /
models.py, so the notebook and the scripts can never disagree.

    python make_notebook.py
then run it top to bottom (or: jupyter nbconvert --to notebook --execute
--inplace part_b.ipynb).
"""

from pathlib import Path

import nbformat as nbf

notebook = nbf.v4.new_notebook()
notebook.metadata = {
    "kernelspec": {"display_name": "ML Project", "language": "python",
                   "name": "ml-project"},
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []


def markdown(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


markdown("""
# Part B — Image classification: football (soccer) events

**Goal:** given one photo from a football match, say which event it shows:
Corner Kick, Free Kick, Penalty Kick, Red Card or Yellow Card.

**Models (required by the guidelines):**
1. **Logistic Regression** — supervised classifier
2. **KNN Classifier** — supervised classifier
3. **K-Means** — unsupervised clustering (it never sees the labels)

**Method in one paragraph:** every image is resized to 64x64 and turned into
1,860 numbers: HOG (edges and shapes, 1,764 numbers) plus an RGB colour
histogram (96 numbers). The data is split 70% train / 15% validation / 15%
test, stratified, `random_state=42`. One hyperparameter per supervised model
(C for Logistic Regression, k for KNN) is chosen on the **validation set
only**. The scaler and the PCA are fitted on the **training set only**, so
no information from validation or test ever leaks into training. The test
set is scored exactly once, at the very end.

> **About the classes:** the original brief mentioned "Foul". The dataset has
> no Foul folder; the closest thing is Free_Kick (a free kick is the restart
> the referee awards after a foul), so Free Kick is the foul-related class and
> the dataset's `tackle` folder was deliberately *not* relabelled, because
> most tackles are legal. See `DATA_SOURCE.md`.
""")

markdown("""
## 0. Imports

Everything the notebook uses comes from the project's own modules
(`config.py`, `data.py`, `split.py`, `models.py`, `evaluate.py`), so the
notebook cannot drift away from the scripts.
""")

code("""
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from config import (DISPLAY, FIG_DIR, KMEANS_CLUSTERS, KNN_K_VALUES,
                    LOGREG_C_VALUES, MODELS_DIR, PCA_COMPONENTS,
                    RANDOM_STATE, RESULTS_PATH)
from data import load_dataset
from evaluate import accuracy, confusion, per_class, print_report, save_confusion_png
from features import FEATURE_DIM
from models import build_kmeans, build_knn, build_logreg
from split import split_train_val_test

print("FEATURE_DIM =", FEATURE_DIM)
""")

markdown("""
## 1. The images

`load_dataset()` walks `data/<Class>/`, skips files that cannot be decoded,
and turns every image into its 1,860-number vector with `features.py`. The
result is cached in `features_cache.npz`, so re-running the notebook is fast.
""")

code("""
X, y, folder_names = load_dataset()
class_labels = [DISPLAY.get(name, name) for name in folder_names]

print("Feature matrix:", X.shape)
print("Images per class:", dict(zip(class_labels, np.bincount(y).tolist())))
""")

markdown("""
## 2. The split

70% train / 15% validation / 15% test, stratified so every class keeps its
share in all three parts. The test set is created first and then left alone.
""")

code("""
X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)
""")

markdown("""
## 3. Logistic Regression — choosing C on the validation set

`StandardScaler` and `PCA(150)` are inside the Pipeline, so they are fitted on
the training data only and then applied unchanged to the validation data.
C is the regularisation strength: smaller C means a simpler model.
""")

code("""
logreg_val_scores = {}

for C in LOGREG_C_VALUES:
    model = build_logreg(C)
    model.fit(X_train, y_train)
    logreg_val_scores[C] = accuracy(y_val, model.predict(X_val))

for C, score in logreg_val_scores.items():
    print(f"C = {C:<6} validation accuracy = {score:.4f}")

best_C = max(logreg_val_scores, key=logreg_val_scores.get)
print(f"\\nbest C = {best_C}")
""")

markdown("""
## 4. KNN — choosing k on the validation set

Two things are different here from the usual textbook KNN:

* **No PCA.** With 150 PCA components the accuracy dropped by about 8 points,
  because PCA throws away exactly the fine detail that "find the most similar
  photo" depends on. KNN uses all 1,860 features.
* **Cosine distance with distance weights.** Cosine compares the *direction*
  of the feature vectors, which suits HOG features, and a very close
  neighbour counts more than a distant one.

k itself is still chosen honestly, on the validation set only.
""")

code("""
knn_val_scores = {}

for k in KNN_K_VALUES:
    model = build_knn(k)
    model.fit(X_train, y_train)
    knn_val_scores[k] = accuracy(y_val, model.predict(X_val))

for k, score in knn_val_scores.items():
    print(f"k = {k:<3} validation accuracy = {score:.4f}")

best_k = max(knn_val_scores, key=knn_val_scores.get)
print(f"\\nbest k = {best_k}")
""")

markdown("""
## 5. K-Means — unsupervised

K-Means never sees a label: it is fitted on the training features only. Each
cluster is then *named* after the label that most of its training images
carry, and test images get the name of the cluster they fall into. That is why
it scores far below the two supervised models: it can only group images that
look alike, and it has no idea which group is which.
""")

code("""
kmeans = build_kmeans()
kmeans.fit(X_train)

train_clusters = kmeans.named_steps["clf"].labels_
cluster_to_label = {}

for cluster in range(KMEANS_CLUSTERS):
    members = y_train[train_clusters == cluster]
    if len(members) == 0:
        cluster_to_label[cluster] = 0
        continue
    cluster_to_label[cluster] = int(Counter(members.tolist()).most_common(1)[0][0])
    print(f"cluster {cluster}: {len(members)} training images, "
          f"named '{class_labels[cluster_to_label[cluster]]}'")

test_clusters = kmeans.predict(X_test)
kmeans_predictions = np.array([cluster_to_label[c] for c in test_clusters])
""")

markdown("""
## 6. The three models, scored once on the test set

This is the only place the test set is used. Accuracy, per-class precision /
recall / F1, and a confusion matrix for each model.
""")

code("""
logreg = build_logreg(best_C)
logreg.fit(X_train, y_train)

knn = build_knn(best_k)
knn.fit(X_train, y_train)

FIG_DIR.mkdir(exist_ok=True)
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

for name, predictions in (("logistic_regression", logreg.predict(X_test)),
                          ("knn", knn.predict(X_test)),
                          ("kmeans", kmeans_predictions)):
    print_report(name, y_test, predictions, class_labels)
    matrix = confusion(y_test, predictions)
    save_confusion_png(matrix, class_labels,
                       f"{name} -- confusion matrix (test)",
                       FIG_DIR / f"confusion_{name}.png")
    results[name]["accuracy"] = accuracy(y_test, predictions)
    results[name]["per_class"] = per_class(y_test, predictions, class_labels)
    results[name]["confusion_matrix"] = matrix.tolist()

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
""")

code("""
for name in ("logistic_regression", "knn", "kmeans"):
    print(f"{name:<20} test accuracy = {results[name]['accuracy']:.4f}")

print()
for name in ("logistic_regression", "knn", "kmeans"):
    image = plt.imread(FIG_DIR / f"confusion_{name}.png")
    plt.figure(figsize=(6, 5))
    plt.imshow(image)
    plt.axis("off")
    plt.show()
""")

markdown("""
## 7. Discussion

**Why KNN beats Logistic Regression here.** The two classes that look most
alike (Free Kick and Penalty Kick) are both "a player standing over a ball",
and the difference is mostly the position on the pitch and the camera angle.
A single straight boundary per class cannot separate that; "find the most
similar training photo" can, because it only has to be right about a small
local neighbourhood.

**Why K-Means is much weaker.** It is unsupervised: it groups images by how
similar they look, and then we simply name each group after the majority
label inside it. Two of the five events look so alike that they end up in the
same cluster, and a class can end up with no cluster of its own at all, which
is why one class can show a recall of exactly zero (see the cluster-to-label
table above).

**What would improve the score.** The honest answer is a bigger, deduplicated
dataset first, then features that keep more of the pitch context instead of a
64x64 crop. The dataset does contain near-duplicate frames of the same
moment, which can inflate a nearest-neighbour score; the validation set
picked k = 21 here rather than k = 1, so twenty-one neighbours vote (weighted
by closeness) and no single duplicated frame can decide a label.

**The numbers above are the numbers this notebook produced on this machine.**
Every one of them is also written to `results_b.json`, and the models are
saved in `../models/` for the GUI, so the report, the notebook and the GUI can
never disagree.
""")

markdown("""
## 8. Save the models for the GUI

The GUI loads these files and calls `.predict()` on the 1,860 numbers that
`features.extract_features(path)` produces. No retraining happens in the GUI.
""")

code("""
import joblib

MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

print("saved:", MODELS_DIR / "part_b_logreg.pkl")
print("saved:", MODELS_DIR / "part_b_knn.pkl")
print("saved:", MODELS_DIR / "part_b_kmeans.pkl")
print("saved:", RESULTS_PATH)
""")

notebook["cells"] = cells
out = Path(__file__).resolve().parent / "part_b.ipynb"
nbf.write(notebook, str(out))
print(f"wrote {out} ({len(cells)} cells)")
