import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed; we only save PNG files
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocessing import clean_text

# --- paths (relative to this file) -----------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "bbc_news.csv"
MODELS_DIR = BASE_DIR.parent / "models"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_JSON = BASE_DIR / "results_c.json"

RANDOM_STATE = 42
# The classes, in a fixed order used for every report and plot.
LABELS = ["business", "entertainment", "politics", "sport", "tech"]
# The single hyperparameter tuned for both models, on validation only.
C_VALUES = [0.1, 1.0, 10.0]
# TF-IDF settings (vocabulary size is reported after fitting).
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)


def make_vectorizer() -> TfidfVectorizer:
    """TF-IDF: words + 2-word phrases, at most MAX_FEATURES features."""
    return TfidfVectorizer(
        lowercase=True,  # "Football" == "football"
        stop_words="english",  # drop "the", "and", ... (also done in clean_text)
        token_pattern=r"(?u)\b[a-z]{2,}\b",  # words of 2+ letters only:
        # this drops numbers ("2005") and punctuation left in raw text
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,  # unigrams + bigrams
    )


def make_logreg(c: float) -> LogisticRegression:
    # C = inverse of regularisation strength: small C = stronger
    # regularisation (simpler model), large C = fits training data more.
    # max_iter=1000: TF-IDF has 5,000 features, the default 100 may
    # stop before the solver converges (a warning would tell us).
    return LogisticRegression(C=c, max_iter=1000, random_state=RANDOM_STATE)


def make_svm(c: float) -> LinearSVC:
    # LinearSVC is the fast linear SVM for text; C plays the same role
    # as in Logistic Regression (small C = more regularisation).
    return LinearSVC(C=c, random_state=RANDOM_STATE)


def plot_confusion_matrix(cm, labels, title, path) -> None:
    """Save a labelled confusion-matrix heatmap (counts, not %)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax, label="Number of articles")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. Load raw data and clean it -------------------------------
    df = pd.read_csv(DATA_CSV)
    print(f"loaded {len(df)} articles")
    print(df["label"].value_counts().to_dict())
    # Cleaning is applied to a new column; the raw 'text' stays as-is.
    df["clean"] = df["text"].apply(clean_text)
    print("example cleaned text:")
    print(" ", df["clean"].iloc[0][:200])

    X = df["clean"]
    y = df["label"]

    # --- 2. Stratified 70 / 15 / 15 split ---------------------------
    # Step 1: 70% train, 30% "rest". Step 2: rest -> 50% val, 50% test,
    # which is 15% + 15% of the whole dataset. stratify=y keeps every
    # class proportion identical in each split.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE
    )
    split_sizes = {
        "train": len(X_train),
        "validation": len(X_val),
        "test": len(X_test),
    }
    print("split sizes:", split_sizes)
    for name, split in [("train", y_train), ("val", y_val), ("test", y_test)]:
        print(f"  {name}: {split.value_counts(normalize=True).round(3).to_dict()}")

    # --- 3. Tune C on the VALIDATION set only ------------------------
    # For each C we build a fresh Pipeline (vectorizer fitted on the train set only — the Pipeline guarantees this)
    # and score it on validation. The test set is not used anywhere in this section.
    results: dict = {
        "dataset": "BBC News (http://mlg.ucd.ie/datasets/bbc.html)",
        "n_total": len(df),
        "class_counts": df["label"].value_counts().to_dict(),
        "split_sizes": split_sizes,
        "random_state": RANDOM_STATE,
        "tfidf": {"max_features": MAX_FEATURES, "ngram_range": list(NGRAM_RANGE)},
        "validation_tuning": {},
        "test": {},
    }

    best = {}  # model name -> (best C, fitted pipeline, val accuracy)
    for name, make_model in [
        ("logistic_regression", make_logreg),
        ("linear_svm", make_svm),
    ]:
        print(f"\n--- tuning {name} (C in {C_VALUES}) ---")
        val_scores = {}
        for c in C_VALUES:
            pipe = Pipeline(
                [("tfidf", make_vectorizer()), ("clf", make_model(c))]
            )
            pipe.fit(X_train, y_train)  # vectorizer sees train only
            acc = accuracy_score(y_val, pipe.predict(X_val))
            val_scores[str(c)] = round(acc, 4)
            print(f"  C={c:<5} validation accuracy = {acc:.4f}")
        best_c = max(val_scores, key=val_scores.get)
        results["validation_tuning"][name] = val_scores
        # Refit with the best C on the train set (same data the tuning runs used, so the validation scores stay honest).
        pipe = Pipeline(
            [("tfidf", make_vectorizer()), ("clf", make_model(float(best_c)))]
        )
        pipe.fit(X_train, y_train)
        vocab_size = len(pipe.named_steps["tfidf"].vocabulary_)
        print(f"  best C = {best_c} (val acc {val_scores[best_c]:.4f})")
        print(f"  TF-IDF vocabulary size = {vocab_size}")
        results["tfidf"]["vocabulary_size"] = vocab_size
        best[name] = (float(best_c), pipe)

    # --- 4. Evaluate ONCE on the test set -----------------------------
    for name, (best_c, pipe) in best.items():
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        # classification_report gives precision / recall / F1 per class
        # (output_dict=True so we can save it as JSON).
        report = classification_report(
            y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=LABELS)
        print(f"\n=== {name} (C={best_c}) — TEST ===")
        print(f"accuracy = {acc:.4f}")
        print(classification_report(y_test, y_pred, labels=LABELS,
                                     zero_division=0))
        print("confusion matrix (rows=true, cols=predicted):")
        print(cm)
        results["test"][name] = {
            "best_C": best_c,
            "accuracy": round(acc, 4),
            "per_class": {
                label: {
                    "precision": round(report[label]["precision"], 4),
                    "recall": round(report[label]["recall"], 4),
                    "f1-score": round(report[label]["f1-score"], 4),
                    "support": int(report[label]["support"]),
                }
                for label in LABELS
            },
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_labels": LABELS,
        }
        plot_confusion_matrix(
            cm, LABELS,
            f"Confusion Matrix — {name.replace('_', ' ').title()} (test set)",
            FIGURES_DIR / f"confusion_matrix_{'logreg' if name == 'logistic_regression' else 'svm'}.png",
        )
        # Save the whole Pipeline so the GUI can load and use it as-is.
        model_path = MODELS_DIR / (
            "part_c_logreg.pkl" if name == "logistic_regression"
            else "part_c_svm.pkl"
        )
        joblib.dump(pipe, model_path)
        print(f"saved model {model_path}")

    with RESULTS_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {RESULTS_JSON}")
    return results


if __name__ == "__main__":
    main()
