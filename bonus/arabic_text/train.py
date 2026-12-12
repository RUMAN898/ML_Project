import json
import time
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

from preprocessing_ar import STOPWORD_SOURCE, clean_arabic_text

# --- paths (relative to this file) -----------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "kalimat.csv"
MODELS_DIR = BASE_DIR.parent.parent / "models"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_JSON = BASE_DIR / "results_arabic.json"
SAMPLE_CSV = BASE_DIR / "data" / "arabic_news_sample.csv"

RANDOM_STATE = 42
# Final classes, in a fixed order used for every report and plot.
LABELS = ["sports", "religion", "economy", "local", "culture", "international"]
# The "*co" folders are October articles of the same topic (see
# DATA_SOURCE.md) — merge them back into their base category.
CO_MERGE = {
    "sportsco": "sports",
    "religionco": "religion",
    "economyco": "economy",
    "localco": "local",
    "cultureco": "culture",
    "internationalco": "international",
}
C_VALUES = [0.1, 1.0, 10.0]
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)


def load_data():
    """Load KALIMAT, merge the '*co' labels, drop unusable rows."""
    df = pd.read_csv(DATA_CSV)
    raw_counts = df["category"].value_counts().to_dict()
    df["label"] = df["category"].replace(CO_MERGE)
    df = df[df["label"].isin(LABELS)].copy()
    df["text"] = df["text"].fillna("").astype(str)
    # Drop articles that are empty after Arabic cleaning (a handful
    # of rows are punctuation/digits only).
    df["cleaned"] = df["text"].map(clean_arabic_text)
    n_before = len(df)
    df = df[df["cleaned"].str.split().str.len() >= 3].copy()
    n_dropped_empty = n_before - len(df)
    print(f"Loaded {n_before:,} articles after label merge; "
          f"dropped {n_dropped_empty} with <3 words after cleaning.")
    print("Class counts (merged):")
    print(df["label"].value_counts().to_string())
    return df, raw_counts, n_dropped_empty


def make_vectorizer():
    """TF-IDF: words + 2-word phrases, at most MAX_FEATURES features.

    sklearn-only: NO custom preprocessor (see FIX_NOTE.md).
    The input text must ALREADY be cleaned with
    clean_arabic_text — the training code passes df["cleaned"],
    and predict_arabic.py cleans raw text before predicting.
    tokenizer=str.split: after cleaning, words are
    space-separated. lowercase=False: Arabic has no case.
    token_pattern=None is required when a custom tokenizer
    is given.
    """
    return TfidfVectorizer(
        tokenizer=str.split,
        lowercase=False,
        token_pattern=None,
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
    )


def make_logreg(c):
    # C = inverse regularisation strength. max_iter=1000: TF-IDF
    # has 5,000 features, the default 100 may stop before the
    # solver converges.
    return LogisticRegression(C=c, max_iter=1000, random_state=RANDOM_STATE)


def make_svm(c):
    # LinearSVC is the fast linear SVM for text; C plays the same
    # role as in Logistic Regression.
    return LinearSVC(C=c, random_state=RANDOM_STATE)


def plot_confusion(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, label="Number of articles")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    df, raw_counts, n_dropped = load_data()

    # Small readable sample (200/class) for the data/ folder.
    # Built with an explicit loop rather than groupby(...).apply(),
    # because from pandas 2.2 the grouping column is no longer passed
    # into the applied function (and pandas 3 drops it entirely), which
    # made the "label" column disappear and crashed the run.
    sample = pd.concat([
        g.sample(n=min(200, len(g)), random_state=RANDOM_STATE)
        for _label, g in df.groupby("label")
    ])[["text", "label"]]
    sample.to_csv(SAMPLE_CSV, index=False)
    print(f"Sample CSV saved: {SAMPLE_CSV} ({len(sample)} rows)")

    # X is the PRE-CLEANED text (df["cleaned"] was built in
    # load_data with clean_arabic_text). The vectorizer is
    # sklearn-only, so cleaning happens here, in Python code —
    # not inside the pickle (see FIX_NOTE.md).
    X = df["cleaned"]
    y = df["label"]

    # --- stratified 70 / 15 / 15 split -------------------------------
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=RANDOM_STATE,
        stratify=y_rest)
    print(f"\nSplit: train {len(X_train)} / val {len(X_val)} / "
          f"test {len(X_test)}")

    # --- figures: class counts ---------------------------------------
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    counts = df["label"].value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values)
    ax.set_ylabel("Articles")
    ax.set_title("KALIMAT (merged labels) — articles per class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_counts.png", dpi=150)
    plt.close(fig)

    # --- tuning on validation only -----------------------------------
    results = {
        "dataset": "KALIMAT (El-Haj & Koulali 2013), "
                   "https://github.com/ArabicNLP-UK/KALIMAT",
        "n_total_raw": 18256,
        "n_total_after_label_merge_and_cleaning": int(len(df)),
        "n_dropped_empty_after_cleaning": int(n_dropped),
        "raw_category_counts": {k: int(v) for k, v in raw_counts.items()},
        "class_counts_merged": {k: int(v) for k, v in counts.items()},
        "labels": LABELS,
        "split_sizes": {"train": int(len(X_train)),
                        "validation": int(len(X_val)),
                        "test": int(len(X_test))},
        "random_state": RANDOM_STATE,
        "preprocessing": {
            "normalisation": "alef variants -> ا, ya ى -> ي, "
                             "teh marbuta ة -> ه; diacritics and "
                             "tatweel removed; Arabic-Indic digits "
                             "removed with all numbers; punctuation "
                             "and non-Arabic characters removed",
            "lowercasing": "not applicable — Arabic has no case",
            "stopwords_source": STOPWORD_SOURCE,
            "tokenisation": "whitespace split after cleaning",
        },
        "tfidf": {"max_features": MAX_FEATURES,
                  "ngram_range": list(NGRAM_RANGE)},
        "validation_tuning": {},
        "test": {},
    }

    def tune_and_fit(make_model, name):
        """Try each C on validation, refit the best on train only."""
        val_scores = {}
        best_c, best_acc = None, -1.0
        for c in C_VALUES:
            pipe = Pipeline([("tfidf", make_vectorizer()),
                             ("clf", make_model(c))])
            pipe.fit(X_train, y_train)
            acc = accuracy_score(y_val, pipe.predict(X_val))
            val_scores[str(c)] = round(float(acc), 4)
            print(f"  {name} C={c}: validation accuracy {acc:.4f}")
            if acc > best_acc:
                best_c, best_acc = c, acc
        print(f"  -> {name} best C={best_c} "
              f"(validation accuracy {best_acc:.4f})")
        final = Pipeline([("tfidf", make_vectorizer()),
                          ("clf", make_model(best_c))])
        final.fit(X_train, y_train)
        return final, best_c, val_scores

    print("\nTuning Logistic Regression on validation:")
    logreg, best_c_lr, val_lr = tune_and_fit(make_logreg, "LogReg")
    print("Tuning Linear SVM on validation:")
    svm, best_c_svm, val_svm = tune_and_fit(make_svm, "Linear SVM")
    results["validation_tuning"] = {
        "logistic_regression": val_lr,
        "linear_svm": val_svm,
    }

    # --- evaluate on the test set ONCE --------------------------------
    vocab_size = len(logreg.named_steps["tfidf"].vocabulary_)
    results["tfidf"]["vocabulary_size"] = int(vocab_size)
    print(f"\nTF-IDF vocabulary size: {vocab_size}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model, best_c in [
            ("logistic_regression", logreg, best_c_lr),
            ("linear_svm", svm, best_c_svm)]:
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, labels=LABELS,
                                       output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=LABELS)
        per_class = {
            lab: {"precision": round(float(report[lab]["precision"]), 4),
                  "recall": round(float(report[lab]["recall"]), 4),
                  "f1-score": round(float(report[lab]["f1-score"]), 4),
                  "support": int(report[lab]["support"])}
            for lab in LABELS
        }
        results["test"][name] = {
            "best_C": best_c,
            "accuracy": round(float(acc), 4),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_labels": LABELS,
        }
        print(f"\n{name}: test accuracy {acc:.4f} (best C={best_c})")
        for lab in LABELS:
            p = per_class[lab]
            print(f"  {lab:14s} P={p['precision']:.3f} "
                  f"R={p['recall']:.3f} F1={p['f1-score']:.3f} "
                  f"(n={p['support']})")
        plot_confusion(cm, LABELS,
                       f"Confusion matrix — {name} (Arabic KALIMAT, test)",
                       FIGURES_DIR / f"confusion_matrix_{'logreg' if name == 'logistic_regression' else 'svm'}.png")
        out = MODELS_DIR / ("part_c_arabic_logreg.pkl"
                            if name == "logistic_regression"
                            else "part_c_arabic_svm.pkl")
        joblib.dump(model, out)
        print(f"  saved {out}")

    RESULTS_JSON.write_text(json.dumps(results, indent=2,
                                       ensure_ascii=False),
                            encoding="utf-8")
    print(f"\nResults saved to {RESULTS_JSON}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
