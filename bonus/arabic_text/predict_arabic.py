import json
import sys
from pathlib import Path

import joblib

# --- paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent.parent          # .../ml_project/
MODELS_DIR = ROOT / "models"
RESULTS_JSON = BASE_DIR / "results_arabic.json"

sys.path.insert(0, str(BASE_DIR))      # for preprocessing_ar
from preprocessing_ar import clean_arabic_text  # noqa: E402

LABELS = ["sports", "religion", "economy", "local", "culture",
          "international"]


def load_arabic_models():
    """Load both fixed models with a plain joblib.load().

    No preprocessing_ar import is needed for the load itself —
    that is the point of the fix. Returns
    {"logreg": Pipeline, "svm": Pipeline}.
    """
    return {
        "logreg": joblib.load(MODELS_DIR / "part_c_arabic_logreg.pkl"),
        "svm": joblib.load(MODELS_DIR / "part_c_arabic_svm.pkl"),
    }


def predict_arabic_text(text, model="logreg", models=None):
    """Predict the topic of one RAW Arabic text.

    model: "logreg" (winner, test 0.9299) or "svm" (0.9277).
    Returns {"label", "cleaned", "model", "test_accuracy",
    "proba_top3"} — proba_top3 is [] for the SVM, which has
    no probabilities (same as English Part C).
    """
    if models is None:
        models = load_arabic_models()
    if model not in models:
        raise ValueError("model must be 'logreg' or 'svm'")
    cleaned = clean_arabic_text(text or "")
    if not cleaned:
        raise ValueError("Text is empty after Arabic cleaning.")
    pipe = models[model]
    label = str(pipe.predict([cleaned])[0])
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    out = {
        "label": label,
        "cleaned": cleaned,
        "model": model,
        "test_accuracy": results["test"][
            "logistic_regression" if model == "logreg"
            else "linear_svm"]["accuracy"],
        "proba_top3": [],
    }
    if model == "logreg":
        import numpy as np
        proba = pipe.predict_proba([cleaned])[0]
        order = np.argsort(proba)[::-1][:3]
        out["proba_top3"] = [
            (str(pipe.classes_[i]), round(float(proba[i]), 3))
            for i in order]
    return out


if __name__ == "__main__":
    models = load_arabic_models()
    print("Both Arabic models loaded from the project root.")
    examples = [
        ("sports", "فاز فريق ليفربول على تشيلسي بهدفين مقابل لا شيء "
                   "في الدوري الإنجليزي الممتاز"),
        ("economy", "ارتفعت أسعار النفط في الأسواق العالمية بعد قرار "
                    "البنك المركزي خفض أسعار الفائدة"),
    ]
    for expected, text in examples:
        r = predict_arabic_text(text, model="logreg", models=models)
        print(f"\nText: {text}")
        print(f"  expected (by construction): {expected}")
        print(f"  predicted: {r['label']} "
              f"(test accuracy {r['test_accuracy']:.4f})")
        print(f"  top-3 probabilities: {r['proba_top3']}")
        print(f"  cleaned: {r['cleaned'][:120]}")
