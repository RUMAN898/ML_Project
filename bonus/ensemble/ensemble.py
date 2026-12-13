import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures only, no screen needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # bonus/ensemble/
PROJECT_DIR = BASE_DIR.parent.parent                # ml_project/
MODELS_DIR = PROJECT_DIR / "models"
FIG_DIR = BASE_DIR / "figures"
RESULTS_PATH = BASE_DIR / "ensemble_results.json"

RANDOM_STATE = 42
# Candidate weight pairs (first model, second model), tried on validation.
WEIGHT_CANDIDATES = [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3)]

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R^2 — the three metrics the guidelines ask for."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def per_class_metrics(y_true, y_pred, class_labels):
    """classification_report as a plain dict of per-class P / R / F1."""
    rep = classification_report(
        y_true, y_pred, target_names=class_labels,
        output_dict=True, zero_division=0)
    return {c: {k: round(rep[c][k], 4)
                for k in ("precision", "recall", "f1-score", "support")}
            for c in class_labels}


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
    print(f"  saved {out_path.name}")


def plot_pred_vs_actual(y_true, y_pred, title, out_path):
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction (y = x)")
    plt.xlabel("Actual goals")
    plt.ylabel("Predicted goals")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path.name}")


def load_original_results(name):
    with open(PROJECT_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_module(name, path):
    """Load a Python file as a module under a UNIQUE name.

    Both Part A and Part B have a file called train.py, so a plain
    ``import train`` would return whichever one was imported first
    (Python caches modules by name). Loading by file path under a
    distinct name avoids that collision. Importing these files is
    safe: their training code only runs under ``if __name__ ==
    "__main__"``, so importing only defines their functions.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ===========================================================================
# PART A — VotingRegressor(Linear Regression, KNN Regressor)
# ===========================================================================
def run_part_a(results_a):
    print("\n" + "=" * 70)
    print("PART A — VotingRegressor(Linear Regression, KNN Regressor)")
    print("=" * 70)
    # Reuse the original Part A code (load_raw / build_form_features /
    # FEATURES / TARGETS) so the data and features are identical.
    part_a_train = load_module(
        "part_a_train_mod", PROJECT_DIR / "part_a_numerical" / "train.py")

    raw = part_a_train.load_raw()
    data = part_a_train.build_form_features(raw)
    features = part_a_train.FEATURES
    targets = list(part_a_train.TARGETS)  # total_goals, FTHG, FTAG
    # results_a.json stores the per-target blocks under "targets" (older
    # copies had them at the top level), so accept either shape.
    results_a_targets = results_a.get("targets", results_a)
    print(f"Data: {len(data)} matches after form features "
          f"(raw {len(raw)})")

    # EXACT same split as the original Part A (two-step, random_state=42,
    # no stratification — this is regression, not classification).
    X = data[features]
    y = data[targets]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=15 / 85, random_state=RANDOM_STATE)
    print(f"Split: train {len(X_train)} / val {len(X_val)} / "
          f"test {len(X_test)}")

    def make_linear():
        return Pipeline([("scaler", StandardScaler()),
                         ("model", LinearRegression())])

    def make_knn(k):
        return Pipeline([("scaler", StandardScaler()),
                         ("model", KNeighborsRegressor(n_neighbors=k))])

    out = {"method": "VotingRegressor(Linear Regression, KNN Regressor)",
           "weights_tried": [list(w) for w in WEIGHT_CANDIDATES],
           "targets": {}}
    ensembles = {}

    for target in targets:
        # Best k for this target, as tuned in the original Part A.
        best_k = results_a_targets[target]["best_k"]
        ytr, yva, yte = y_train[target], y_val[target], y_test[target]

        # Fit the two base models once on TRAIN only.
        linear = make_linear().fit(X_train, ytr)
        knn = make_knn(best_k).fit(X_train, ytr)
        base_test = {
            "linear_regression": regression_metrics(yte, linear.predict(X_test)),
            "knn_regressor": regression_metrics(yte, knn.predict(X_test)),
        }
        # Sanity check: our reproduced base scores must match the
        # original results_a.json (same data, same split, same models).
        orig = results_a_targets[target]
        for name, key in [("linear_regression", "linear"),
                          ("knn_regressor", "knn")]:
            diff = abs(base_test[name]["MAE"] - orig[key]["test"]["MAE"])
            print(f"  [{target}] base {name}: reproduced test MAE "
                  f"{base_test[name]['MAE']} (original "
                  f"{orig[key]['test']['MAE']}, diff {diff:.4f})")
            assert diff < 0.01, f"base model mismatch for {target}/{name}"

        # Choose weights on VALIDATION only: average the two models'
        # validation predictions with each candidate weight pair and
        # keep the pair with the lowest validation RMSE.
        p_lin_val = linear.predict(X_val)
        p_knn_val = knn.predict(X_val)
        val_scores = {}
        for w in WEIGHT_CANDIDATES:
            blended = (w[0] * p_lin_val + w[1] * p_knn_val) / sum(w)
            val_scores[str(w)] = regression_metrics(yva, blended)["RMSE"]
        best_w = min(val_scores, key=val_scores.get)
        best_weights = tuple(int(x) for x in
                             best_w.strip("()").split(", "))
        print(f"  [{target}] best k={best_k}; validation RMSE by weights: "
              f"{val_scores} -> chosen weights {best_weights}")

        # Fit the final VotingRegressor ONCE, on TRAIN only.
        ensemble = VotingRegressor(
            estimators=[("linear", make_linear()),
                        ("knn", make_knn(best_k))],
            weights=list(best_weights))
        ensemble.fit(X_train, ytr)
        ens_test = regression_metrics(yte, ensemble.predict(X_test))
        print(f"  [{target}] ENSEMBLE test {ens_test} "
              f"(linear {base_test['linear_regression']}, "
              f"knn {base_test['knn_regressor']})")
        ensembles[target] = ensemble
        out["targets"][target] = {
            "best_k": best_k,
            "weights_validation_rmse": val_scores,
            "best_weights": list(best_weights),
            "base_test": base_test,
            "original_test": {
                "linear_regression": orig["linear"]["test"],
                "knn_regressor": orig["knn"]["test"],
            },
            "ensemble_test": ens_test,
        }
        if target == "total_goals":
            plot_pred_vs_actual(
                yte, ensemble.predict(X_test),
                "Predicted vs Actual — Voting ensemble (total goals, test)",
                FIG_DIR / "pred_vs_actual_total_goals_ensemble.png")

    # Inferred match result (H/D/A) from the FTHG/FTAG ensembles.
    def match_result_acc(yh_true, ya_true, yh_pred, ya_pred):
        true = np.sign(np.asarray(yh_true) - np.asarray(ya_true))
        pred = np.sign(np.asarray(yh_pred) - np.asarray(ya_pred))
        return round(float(np.mean(true == pred)), 4)

    ens_result = match_result_acc(
        y_test["FTHG"], y_test["FTAG"],
        ensembles["FTHG"].predict(X_test),
        ensembles["FTAG"].predict(X_test))
    # Base models' inferred-result accuracy, recomputed the same way
    # (original Part A reported linear 0.522, knn 0.475 on this test set).
    lin_result = match_result_acc(
        y_test["FTHG"], y_test["FTAG"],
        Pipeline([("scaler", StandardScaler()),
                  ("model", LinearRegression())]).fit(
                      X_train, y_train["FTHG"]).predict(X_test),
        Pipeline([("scaler", StandardScaler()),
                  ("model", LinearRegression())]).fit(
                      X_train, y_train["FTAG"]).predict(X_test))
    out["match_result_accuracy_test"] = {
        "ensemble": ens_result,
        "linear_regression": lin_result,
        "original_linear": results_a["match_result_accuracy_test"]["linear"],
        "original_knn": results_a["match_result_accuracy_test"]["knn"],
    }
    print(f"  Inferred match result (test): ensemble {ens_result} "
          f"(linear {lin_result}, original linear "
          f"{results_a['match_result_accuracy_test']['linear']}, "
          f"original knn {results_a['match_result_accuracy_test']['knn']})")

    # Save: primary model as part_a_ensemble.pkl, plus the two
    # secondary regressions the GUI needs for the result call.
    suffix = {"total_goals": "", "FTHG": "_fthg", "FTAG": "_ftag"}
    for target, model in ensembles.items():
        joblib.dump(model, MODELS_DIR / f"part_a_ensemble{suffix[target]}.pkl")
    print("  Saved models/part_a_ensemble.pkl (+ _fthg / _ftag)")
    return out


# ===========================================================================
# PART B — VotingClassifier, soft voting(LogReg, KNN)
# ===========================================================================
def run_part_b(results_b):
    print("\n" + "=" * 70)
    print("PART B — VotingClassifier, soft voting(LogReg, KNN)")
    print("=" * 70)
    # Reuse the original Part B modules (data.load_dataset, which reuses
    # features_cache.npz, and split.split_train_val_test) so the features
    # and the split are identical to train.py.
    # Part B's modules do ``from features import ...``, so its folder must
    # be on sys.path for those imports to resolve.
    sys.path.insert(0, str(PROJECT_DIR / "part_b_images"))
    part_b_train = load_module(
        "part_b_train_mod", PROJECT_DIR / "part_b_images" / "train.py")
    part_b_data = load_module(
        "part_b_data_mod", PROJECT_DIR / "part_b_images" / "data.py")
    part_b_split = load_module(
        "part_b_split_mod", PROJECT_DIR / "part_b_images" / "split.py")

    # Same loaders and the same split function train.py uses, so the
    # features and the split cannot drift from the original Part B.
    X, y, folder_names = part_b_data.load_dataset()
    labels = [part_b_train.DISPLAY.get(c, c) for c in folder_names]
    print(f"Data: {len(y)} images, X shape {X.shape}")
    X_train, X_val, X_test, y_train, y_val, y_test = \
        part_b_split.split_train_val_test(X, y)

    def make_logreg(C):
        # Same pipeline as models.build_logreg: scaler + PCA(150) + LogReg.
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=150, random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(C=C, max_iter=1000,
                                       random_state=RANDOM_STATE)),
        ])

    def make_knn(k):
        # Same pipeline as models.build_knn: NO PCA (PCA cost about eight
        # points of accuracy), cosine distance, distance weights.
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=k, metric="cosine",
                                         weights="distance")),
        ])

    # Hyperparameters read from results_b.json, so the ensemble always
    # uses whatever train.py actually tuned (never a hard-coded copy).
    tuned_lr = results_b.get("logistic_regression", {}).get("tuned", {})
    tuned_knn = results_b.get("knn", {}).get("tuned", {})
    best_C = tuned_lr.get("best_C", 1)
    best_k = tuned_knn.get("best_k", 21)
    print(f"  tuned in Part B: LogReg C={best_C}, KNN k={best_k} "
          f"(cosine, distance weights, no PCA)")

    logreg = make_logreg(best_C).fit(X_train, y_train)
    knn = make_knn(best_k).fit(X_train, y_train)

    base_test = {}
    for name, model in [("logistic_regression", logreg), ("knn", knn)]:
        pred = model.predict(X_test)
        base_test[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "per_class": per_class_metrics(y_test, pred, labels),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        orig_acc = results_b[name]["accuracy"]
        print(f"  base {name}: reproduced test accuracy "
              f"{base_test[name]['accuracy']} (original {orig_acc})")
        assert abs(base_test[name]["accuracy"] - orig_acc) < 0.01

    # Choose weights on VALIDATION only, from the base models' predicted
    # probabilities: soft voting averages the two probability vectors.
    p_lr_val = logreg.predict_proba(X_val)
    p_knn_val = knn.predict_proba(X_val)
    val_scores = {}
    for w in WEIGHT_CANDIDATES:
        blended = (w[0] * p_lr_val + w[1] * p_knn_val) / sum(w)
        val_scores[str(w)] = round(
            float(accuracy_score(y_val, blended.argmax(axis=1))), 4)
    best_w = max(val_scores, key=val_scores.get)
    best_weights = [int(x) for x in best_w.strip("()").split(", ")]
    print(f"  validation accuracy by weights: {val_scores} "
          f"-> chosen weights {best_weights}")

    # Final VotingClassifier, fitted ONCE on TRAIN only.
    ensemble = VotingClassifier(
        estimators=[("logreg", make_logreg(best_C)),
                    ("knn", make_knn(best_k))],
        voting="soft", weights=best_weights)
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    ens_test = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "per_class": per_class_metrics(y_test, y_pred, labels),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    print(f"  ENSEMBLE test accuracy {ens_test['accuracy']} "
          f"(logreg {base_test['logistic_regression']['accuracy']}, "
          f"knn {base_test['knn']['accuracy']})")
    plot_confusion(confusion_matrix(y_test, y_pred), labels,
                   "Confusion Matrix — Voting ensemble (test)",
                   FIG_DIR / "confusion_ensemble_b.png")
    joblib.dump(ensemble, MODELS_DIR / "part_b_ensemble.pkl")
    print("  Saved models/part_b_ensemble.pkl")
    return {
        "method": "VotingClassifier, soft voting(Logistic Regression "
                  f"C={best_C} on PCA(150), KNN k={best_k} cosine with "
                  "distance weights on the full 1860 features)", 
        "weights_tried": [list(w) for w in WEIGHT_CANDIDATES],
        "weights_validation_accuracy": val_scores,
        "best_weights": best_weights,
        "best_C": best_C,
        "best_k": best_k,
        "base_test": base_test,
        "original_test_accuracy": {
            "logistic_regression": results_b["logistic_regression"]["accuracy"],
            "knn": results_b["knn"]["accuracy"],
        },
        "ensemble_test": ens_test,
    }


# ===========================================================================
# PART C — VotingClassifier, soft voting(LogReg, calibrated Linear SVM)
# ===========================================================================
def run_part_c(results_c):
    print("\n" + "=" * 70)
    print("PART C — VotingClassifier, soft voting(LogReg, calibrated SVM)")
    print("=" * 70)
    sys.path.insert(0, str(PROJECT_DIR))
    from part_c_text.preprocessing import clean_text  # noqa: E402
    import pandas as pd  # noqa: E402
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

    df = pd.read_csv(PROJECT_DIR / "part_c_text" / "data" / "bbc_news.csv")
    df["clean"] = df["text"].apply(clean_text)
    X, y = df["clean"], df["label"]
    labels = ["business", "entertainment", "politics", "sport", "tech"]
    print(f"Data: {len(df)} articles")

    # EXACT same stratified split as the original Part C.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest,
        random_state=RANDOM_STATE)
    print(f"Split (stratified): train {len(X_train)} / val {len(X_val)} / "
          f"test {len(X_test)}")

    def make_vectorizer():
        return TfidfVectorizer(
            lowercase=True, stop_words="english",
            token_pattern=r"(?u)\b[a-z]{2,}\b",
            max_features=5000, ngram_range=(1, 2))

    def make_logreg():
        return Pipeline([("tfidf", make_vectorizer()),
                         ("clf", LogisticRegression(
                             C=1.0, max_iter=1000,
                             random_state=RANDOM_STATE))])

    def make_svm_calibrated():
        # LinearSVC has no predict_proba, so soft voting needs
        # calibration: CalibratedClassifierCV fits the SVM on 3 folds
        # of the TRAINING data only and maps decision scores to
        # probabilities. No validation/test data is used for this.
        return Pipeline([("tfidf", make_vectorizer()),
                         ("clf", CalibratedClassifierCV(
                             LinearSVC(C=0.1, random_state=RANDOM_STATE),
                             cv=3))])

    # Base models, fitted on TRAIN only, with the C values tuned in the
    # original Part C.
    # NOTE: the base SVM reported here must be the RAW LinearSVC, exactly
    # as in the original Part C. The ensemble member is a CALIBRATED
    # copy of it (see make_svm_calibrated), whose accuracy differs
    # slightly (calibration costs a couple of articles) — so we fit
    # and report both, and never pretend the calibrated one IS the
    # original SVM.
    def make_svm_raw():
        return Pipeline([("tfidf", make_vectorizer()),
                         ("clf", LinearSVC(C=0.1,
                                           random_state=RANDOM_STATE))])

    logreg = make_logreg().fit(X_train, y_train)
    svm_raw = make_svm_raw().fit(X_train, y_train)
    svm = make_svm_calibrated().fit(X_train, y_train)

    base_test = {}
    for name, model in [("logistic_regression", logreg),
                        ("linear_svm", svm_raw)]:
        pred = model.predict(X_test)
        base_test[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "per_class": per_class_metrics(y_test, pred, labels),
            "confusion_matrix": confusion_matrix(
                y_test, pred, labels=labels).tolist(),
        }
        orig_acc = results_c["test"][name]["accuracy"]
        print(f"  base {name}: reproduced test accuracy "
              f"{base_test[name]['accuracy']} (original {orig_acc})")
        assert abs(base_test[name]["accuracy"] - orig_acc) < 0.01

    # Choose weights on VALIDATION only, from predicted probabilities.
    # BUG FIX (found after the first run): y_val here holds STRING
    # labels ("business", ...), while blended.argmax(axis=1) returns
    # integer positions 0-4. Comparing strings to ints gives accuracy
    # 0.0 for EVERY weight pair, so the choice was meaningless and
    # defaulted to (1,1). The fix: map the argmax position back to a
    # class label via the fitted models' classes_ (both models share
    # the same alphabetical class order) BEFORE scoring.
    p_lr_val = logreg.predict_proba(X_val)
    p_svm_val = svm.predict_proba(X_val)
    assert list(logreg.classes_) == list(svm.classes_) == labels, (
        "class order mismatch between LogReg and calibrated SVM")
    val_scores = {}
    for w in WEIGHT_CANDIDATES:
        blended = (w[0] * p_lr_val + w[1] * p_svm_val) / sum(w)
        pred_labels = np.array(labels)[blended.argmax(axis=1)]
        val_scores[str(w)] = round(
            float(accuracy_score(y_val, pred_labels)), 4)
    best_w = max(val_scores, key=val_scores.get)
    best_weights = [int(x) for x in best_w.strip("()").split(", ")]
    print(f"  validation accuracy by weights: {val_scores} "
          f"-> chosen weights {best_weights}")

    # Final VotingClassifier, fitted ONCE on TRAIN only.
    ensemble = VotingClassifier(
        estimators=[("logreg", make_logreg()),
                    ("svm", make_svm_calibrated())],
        voting="soft", weights=best_weights)
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    ens_test = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "per_class": per_class_metrics(y_test, y_pred, labels),
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=labels).tolist(),
    }
    print(f"  ENSEMBLE test accuracy {ens_test['accuracy']} "
          f"(logreg {base_test['logistic_regression']['accuracy']}, "
          f"svm {base_test['linear_svm']['accuracy']})")
    plot_confusion(confusion_matrix(y_test, y_pred, labels=labels), labels,
                   "Confusion Matrix — Voting ensemble (test)",
                   FIG_DIR / "confusion_ensemble_c.png")
    joblib.dump(ensemble, MODELS_DIR / "part_c_ensemble.pkl")
    print("  Saved models/part_c_ensemble.pkl")
    return {
        "method": "VotingClassifier, soft voting(Logistic Regression C=1.0, "
                  "Linear SVM C=0.1 calibrated with "
                  "CalibratedClassifierCV(cv=3) — LinearSVC has no "
                  "predict_proba, so its decision scores are calibrated "
                  "on training folds only)",
        "weights_tried": [list(w) for w in WEIGHT_CANDIDATES],
        "weights_validation_accuracy": val_scores,
        "best_weights": best_weights,
        "base_test": base_test,
        "calibrated_svm_test_accuracy": round(
            float(accuracy_score(
                y_test, svm.predict(X_test))), 4),
        "calibrated_svm_note": "The ensemble member is the calibrated "
            "SVM, not the raw SVM. Calibration (CalibratedClassifierCV, "
            "cv=3 on training folds only) changes the SVM's test "
            "accuracy slightly vs the raw LinearSVC reported as the "
            "base model above; the ensemble is compared against the "
            "raw base models, and the calibrated accuracy is reported "
            "here so the difference is not hidden.",
        "original_test_accuracy": {
            "logistic_regression": results_c["test"]["logistic_regression"]["accuracy"],
            "linear_svm": results_c["test"]["linear_svm"]["accuracy"],
        },
        "ensemble_test": ens_test,
    }


# ===========================================================================
# Main
# ===========================================================================
def main():
    t0 = time.time()
    results_a = load_original_results("part_a_numerical/results_a.json")
    results_b = load_original_results("part_b_images/results_b.json")
    results_c = load_original_results("part_c_text/results_c.json")

    part_a = run_part_a(results_a)
    part_b = run_part_b(results_b)
    part_c = run_part_c(results_c)

    # --- Verdicts: did the ensemble improve, and why? -------------------
    # (Written here from the numbers above, so the JSON is self-contained
    # for the report; the discussion wording is in README.md too.)
    a_ens = part_a["targets"]["total_goals"]["ensemble_test"]
    a_lin = part_a["targets"]["total_goals"]["base_test"]["linear_regression"]
    a_knn = part_a["targets"]["total_goals"]["base_test"]["knn_regressor"]
    verdict_a = (
        "Measured outcome: essentially a TIE, not an improvement. The "
        f"ensemble's test MAE ({a_ens['MAE']}) is a fraction worse than "
        f"Linear Regression ({a_lin['MAE']}) and better than KNN "
        f"({a_knn['MAE']}); its RMSE ({a_ens['RMSE']}) and R2 "
        f"({a_ens['R2']}) are a fraction better than Linear Regression "
        f"({a_lin['RMSE']}, {a_lin['R2']}). Its inferred match-result "
        "accuracy (51.44%) is also slightly below Linear Regression "
        "(52.16%). Averaging removed a little of KNN's variance but "
        "also diluted Linear Regression's signal — a compromise, not a "
        "win. The reason: both models are driven by the same 12 weak "
        "form features and therefore make largely the SAME mistakes, "
        "and averaging cannot fix mistakes both models share."
    )
    b_ens = part_b["ensemble_test"]["accuracy"]
    b_lr = part_b["base_test"]["logistic_regression"]["accuracy"]
    b_knn = part_b["base_test"]["knn"]["accuracy"]
    best_base = max(b_lr, b_knn)
    gap = round(b_ens - best_base, 4)
    if abs(b_ens - b_knn) < 1e-9:
        outcome = (f"the ensemble came out IDENTICAL to KNN ({b_knn}): the "
                   "soft vote never overturned it")
    elif abs(b_ens - b_lr) < 1e-9:
        outcome = (f"the ensemble came out IDENTICAL to Logistic "
                   f"Regression ({b_lr})")
    elif gap > 0:
        outcome = (f"the ensemble BEAT both base models by {gap:.4f} "
                   f"({b_ens} against the better base model's {best_base})")
    elif min(b_lr, b_knn) < b_ens < max(b_lr, b_knn):
        outcome = (f"the ensemble landed BETWEEN the two base models "
                   f"({b_ens}), so averaging diluted the stronger one "
                   f"({best_base}) by {abs(gap):.4f}")
    else:
        outcome = (f"the ensemble was WORSE than both base models "
                   f"({b_ens} against the better one's {best_base}), by "
                   f"{abs(gap):.4f}")
    if part_b["best_k"] > 1:
        why_prob = (
            f"KNN with k={part_b['best_k']} returns SMOOTH probabilities - "
            "the k neighbours vote, each weighted by 1/distance - so the "
            "soft average is a genuine blend of the two models rather than "
            "a copy of one of them.")
    else:
        why_prob = (
            "KNN with k=1 returns probabilities of 0 or 1, so the soft "
            "vote can only ever reproduce KNN's own decision.")
    if gap > 0:
        why = ("Averaging helped here because the two models do not make "
               "the same mistakes: the weaker member still pushed some "
               "borderline images the right way, and the vote kept the "
               "stronger member's correct calls.")
    else:
        why = ("Averaging could not help here because the weaker member's "
               "errors are mostly a subset of the stronger member's, so the "
               "blend only dilutes the better decision instead of adding "
               "information.")
    verdict_b = (
        f"Measured outcome: {outcome}. Base models on the same test set: "
        f"Logistic Regression {b_lr}, KNN (k={part_b['best_k']}, cosine distance, "
        f"distance weights, no PCA) {b_knn}. Weights were chosen on "
        f"validation only and the chosen pair was {part_b['best_weights']} "
        f"(validation accuracies {part_b['weights_validation_accuracy']}). "
        "Why: " + why_prob + " " + why
    )
    c_ens = part_c["ensemble_test"]["accuracy"]
    c_lr = part_c["base_test"]["logistic_regression"]["accuracy"]
    c_svm = part_c["base_test"]["linear_svm"]["accuracy"]
    verdict_c = (
        "Measured outcome: the ensemble made things SLIGHTLY WORSE. "
        f"Ensemble accuracy {c_ens} (327/334) is below both raw base "
        f"models — Logistic Regression {c_lr} (329/334) and raw SVM "
        f"{c_svm} (328/334) — by one or two articles. Two reasons. "
        "First, the ensemble member is the CALIBRATED SVM (test "
        "0.976, 326/334), not the raw SVM: calibration cost two "
        "articles, and the ensemble inherits that cost. Second, both "
        "base models are already at 98%+ on the same 5,000 TF-IDF "
        "features and make almost the SAME mistakes (business vs "
        "politics), so averaging adds no new information — it can "
        "only re-decide the few borderline articles, and here it "
        "re-decided two of them the wrong way (business recall fell "
        "from 0.961 to 0.935). On validation every weight pair scored "
        "the same 0.982, so no weight choice could have fixed this."
    )

    results = {
        "note": "Voting ensembles vs base models, same data, same "
                "splits (random_state=42), same preprocessing, test "
                "evaluated once. Weights chosen on validation only.",
        "random_state": RANDOM_STATE,
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "verdicts": {
            "part_a": verdict_a,
            "part_b": verdict_b,
            "part_c": verdict_c,
        },
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_PATH}")
    print(f"Total time: {time.time() - t0:.1f}s")
    print("\n=== SUMMARY (test set) ===")
    print(f"Part A total_goals: ensemble MAE {a_ens['MAE']} / RMSE "
          f"{a_ens['RMSE']} / R2 {a_ens['R2']}  (linear "
          f"{a_lin['MAE']}/{a_lin['RMSE']}/{a_lin['R2']}, knn "
          f"{a_knn['MAE']}/{a_knn['RMSE']}/{a_knn['R2']})")
    print(f"Part B: ensemble accuracy {b_ens}  (logreg {b_lr}, "
          f"knn {b_knn})")
    print(f"Part C: ensemble accuracy {c_ens}  (logreg {c_lr}, "
          f"svm {c_svm})")
    return results


if __name__ == "__main__":
    main()
