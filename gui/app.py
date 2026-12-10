"""
ML Project GUI -- Tkinter (desktop, NOT Streamlit)
==================================================

Three tabs, one per part of the project. The GUI **loads the saved
models and uses them -- it never trains anything**:

  * Tab A -- Premier League: pick a home team and an away team.
    The GUI computes each team's last-5-match form from the EPL CSVs
    (exactly the same rolling-form logic as part_a_numerical/train.py)
    and feeds those 12 features to the saved Linear Regression / KNN
    models, or to the bonus Voting Ensemble (REPORT.md §7.3). It
    predicts home goals, away goals and total goals, and infers the
    match result from the two goal predictions.
  * Tab B -- Football image: pick an image file. The GUI extracts
    HOG + colour-histogram features (part_b_images/features.py) and
    predicts with the saved KNN Classifier and Logistic Regression,
    plus the K-Means cluster -> label mapping and the bonus Voting
    Ensemble prediction.
  * Tab C -- News text: type or paste a news article. The GUI
    predicts its topic with the saved Logistic Regression / Linear
    SVM (TF-IDF Pipelines, so raw text goes straight in), or with
    the bonus Voting Ensemble. A separate Arabic (bonus) section
    cleans pasted Arabic text first (bonus/arabic_text/
    preprocessing_ar.py) and predicts its topic with the saved
    Arabic Logistic Regression / Linear SVM (KALIMAT, REPORT.md §7.2).

Run from the project root (with the project venv):

    venv/bin/python gui/app.py
    venv/bin/python -m gui.app

The prediction logic lives in the `Predictor` class, separate from
the Tkinter widgets, so it can be tested without opening a window
(see gui/test_gui.py). The widgets only display what `Predictor`
returns.

Models are loaded ONCE at start-up, from the `models/` folder next
to this file's parent directory. The 11 core models are required:
if one is missing, the program stops with a clear error message
instead of guessing. The bonus models (ensembles + Arabic) are
optional: if one is missing, that bonus option is reported as
unavailable instead of crashing the GUI.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tkinter as tk
import warnings
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import pandas as pd

# Part A pickles were saved with scikit-learn 1.5.1 and are loaded
# here under 1.5.2. That is a *minor*-version difference: the models
# load and predict correctly (verified), but sklearn prints a warning
# for every pickle. Hide that one warning so the GUI stays readable.
warnings.filterwarnings(
    "ignore",
    message="Trying to unpickle estimator.*",
    category=UserWarning,
)

# ---------------------------------------------------------------------------
# Paths -- robust to being run from the project root or from gui/
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent   # .../ml_project/
MODELS_DIR = ROOT / "models"
PART_A_DATA = ROOT / "part_a_numerical" / "data"
PART_B_DIR = ROOT / "part_b_images"
ARABIC_DIR = ROOT / "bonus" / "arabic_text"

# The 12 Part A features, in the exact order the saved Pipelines expect.
# (Same list as part_a_numerical/train.py: FEATURES.)
FEATURES = [
    "home_gf5", "home_ga5", "away_gf5", "away_ga5",
    "home_shots5", "away_shots5", "home_sot5", "away_sot5",
    "home_corners5", "away_corners5", "home_pts5", "away_pts5",
]
# Columns we need from the raw EPL files (same as train.py: KEEP_COLS).
KEEP_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
             "HS", "AS", "HST", "AST", "HC", "AC"]
WINDOW = 5  # "last 5 matches" form window, same as train.py


# ---------------------------------------------------------------------------
# Part B feature extraction (imported from part_b_images/features.py by
# file path, so this file works wherever it is run from)
# ---------------------------------------------------------------------------
def _load_part_b_features():
    """Load part_b_images/features.py as a module (no package needed)."""
    spec = importlib.util.spec_from_file_location(
        "part_b_features", PART_B_DIR / "features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_arabic_cleaner():
    """Load bonus/arabic_text/preprocessing_ar.py as a module.

    The fixed Arabic Pipelines (REPORT.md §7.2) are sklearn-only
    TF-IDF + classifier, so they expect PRE-CLEANED Arabic text:
    raw text must go through clean_arabic_text first, or the
    predictions are wrong (the vocabulary contains cleaned words
    only). Loaded by file path, the same way Part B features are.
    """
    spec = importlib.util.spec_from_file_location(
        "preprocessing_ar", ARABIC_DIR / "preprocessing_ar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clean_arabic_text


# ---------------------------------------------------------------------------
# Predictor -- all the machine-learning work, no Tkinter in here
# ---------------------------------------------------------------------------
class Predictor:
    """Loads every saved model once and exposes three predict methods."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.models_dir = self.root / "models"

        # --- Load every model once (fail loudly if one is missing) ---
        needed = [
            "part_a_linear.pkl", "part_a_knn.pkl",
            "part_a_linear_fthg.pkl", "part_a_knn_fthg.pkl",
            "part_a_linear_ftag.pkl", "part_a_knn_ftag.pkl",
            "part_b_logreg.pkl", "part_b_knn.pkl", "part_b_kmeans.pkl",
            "part_c_logreg.pkl", "part_c_svm.pkl",
        ]
        missing = [n for n in needed if not (self.models_dir / n).exists()]
        if missing:
            raise FileNotFoundError(
                "Missing model file(s) in "
                f"{self.models_dir}: {', '.join(missing)}. "
                "Re-run the three train.py scripts, or re-extract the "
                "project zip, before launching the GUI.")
        self.a_models = {  # model name -> {target: Pipeline}
            "linear": {
                "total_goals": joblib.load(self.models_dir / "part_a_linear.pkl"),
                "FTHG": joblib.load(self.models_dir / "part_a_linear_fthg.pkl"),
                "FTAG": joblib.load(self.models_dir / "part_a_linear_ftag.pkl"),
            },
            "knn": {
                "total_goals": joblib.load(self.models_dir / "part_a_knn.pkl"),
                "FTHG": joblib.load(self.models_dir / "part_a_knn_fthg.pkl"),
                "FTAG": joblib.load(self.models_dir / "part_a_knn_ftag.pkl"),
            },
        }
        self.b_models = {
            "logreg": joblib.load(self.models_dir / "part_b_logreg.pkl"),
            "knn": joblib.load(self.models_dir / "part_b_knn.pkl"),
            "kmeans": joblib.load(self.models_dir / "part_b_kmeans.pkl"),
        }
        self.c_models = {
            "logreg": joblib.load(self.models_dir / "part_c_logreg.pkl"),
            "svm": joblib.load(self.models_dir / "part_c_svm.pkl"),
        }

        # --- Bonus models (optional: missing file -> option shown as
        # unavailable, never a crash). Ensemble: Voting, one per part
        # (REPORT.md §7.3). Arabic: KALIMAT news, fixed sklearn-only
        # TF-IDF Pipelines (REPORT.md §7.2) ---------------------------
        self.a_models["ensemble"] = None
        self.b_models["ensemble"] = None
        self.c_models["ensemble"] = None
        self.ar_models = {"logreg": None, "svm": None}
        self.bonus_available = {"a_ensemble": False, "b_ensemble": False,
                                "c_ensemble": False, "arabic": False}
        self.results_ensemble = None
        self.results_arabic = None
        try:
            self.a_models["ensemble"] = {
                "total_goals": joblib.load(
                    self.models_dir / "part_a_ensemble.pkl"),
                "FTHG": joblib.load(
                    self.models_dir / "part_a_ensemble_fthg.pkl"),
                "FTAG": joblib.load(
                    self.models_dir / "part_a_ensemble_ftag.pkl"),
            }
            self.bonus_available["a_ensemble"] = True
        except Exception:
            pass
        try:
            self.b_models["ensemble"] = joblib.load(
                self.models_dir / "part_b_ensemble.pkl")
            self.bonus_available["b_ensemble"] = True
        except Exception:
            pass
        try:
            self.c_models["ensemble"] = joblib.load(
                self.models_dir / "part_c_ensemble.pkl")
            self.bonus_available["c_ensemble"] = True
        except Exception:
            pass
        try:
            self.ar_models = {
                "logreg": joblib.load(
                    self.models_dir / "part_c_arabic_logreg.pkl"),
                "svm": joblib.load(
                    self.models_dir / "part_c_arabic_svm.pkl"),
            }
            self.bonus_available["arabic"] = True
        except Exception:
            self.ar_models = {"logreg": None, "svm": None}
        # Bonus test-set numbers (shown next to bonus predictions).
        try:
            self.results_ensemble = json.loads(
                (self.root / "bonus" / "ensemble"
                 / "ensemble_results.json").read_text())
        except Exception:
            self.results_ensemble = None
        try:
            self.results_arabic = json.loads(
                (self.root / "bonus" / "arabic_text"
                 / "results_arabic.json").read_text())
        except Exception:
            self.results_arabic = None
        self._clean_arabic = None  # loaded lazily, only if Arabic is used

        # --- Part B config: class names + K-Means cluster -> label ----
        with open(self.models_dir / "part_b_config.json",
                  encoding="utf-8") as f:
            self.b_config = json.load(f)
        self.b_classes = self.b_config["classes"]
        self.b_cluster_to_label = self.b_config["kmeans_cluster_to_label"]

        # --- Test-set numbers, shown next to each prediction -----------
        self.results_a = json.loads(
            (self.root / "part_a_numerical" / "results_a.json").read_text())
        self.results_b = json.loads(
            (self.root / "part_b_images" / "results_b.json").read_text())
        self.results_c = json.loads(
            (self.root / "part_c_text" / "results_c.json").read_text())

        # --- Part A: team form from the EPL CSVs -----------------------
        self.teams, self.team_form = self._load_team_form()
        self._b_features = None  # loaded lazily, only if Tab B is used

    # -- Part A helpers --------------------------------------------------
    def _load_team_form(self):
        """Compute each team's current form (last-5-match averages).

        This is the SAME logic as part_a_numerical/train.py, reused
        here for a *future* fixture instead of a past match:

        * Matches are read in chronological order, season by season.
        * For every match, each team's goals/shots/corners/points are
          recorded in that team's history -- so a match's stats can
          only ever count towards *later* matches (no leakage).
        * Form resets every season (train.py does the same).
        * "Current form" for a team = the average over its last 5
          matches in the most recent season in which it played. That
          last point matters for relegated teams (e.g. Norwich): they
          have no 2025/26 matches, so we use their last season in
          the league instead of pretending they have no form at all.

        Returns (sorted team list, {team: {feature: value}}).
        """
        frames = []
        for path in sorted(PART_A_DATA.glob("EPL_*.csv")):
            season = pd.read_csv(path, usecols=KEEP_COLS,
                                 encoding="utf-8-sig")
            season["season"] = path.stem
            frames.append(season)
        df = pd.concat(frames, ignore_index=True)
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
        df = df.sort_values(["season", "Date"]).reset_index(drop=True)

        teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        # Form per team = its last 5 matches in its latest season
        # (see _last5_for_team); the averages are taken over matches
        # that were all played BEFORE the fixture being predicted.
        form = {team: self._last5_for_team(df, team) for team in teams}
        return teams, form

    @staticmethod
    def _last5_for_team(df: pd.DataFrame, team: str) -> dict:
        """Average of a team's last 5 matches in its latest season."""
        played = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)]
        latest_season = played["season"].max()
        played = played[played["season"] == latest_season].tail(WINDOW)
        rows = []
        for _, m in played.iterrows():
            if m["HomeTeam"] == team:   # team played at home
                rows.append({"gf": m["FTHG"], "ga": m["FTAG"],
                             "shots": m["HS"], "sot": m["HST"],
                             "corners": m["HC"],
                             "pts": 3 if m["FTHG"] > m["FTAG"]
                             else (1 if m["FTHG"] == m["FTAG"] else 0)})
            else:                        # team played away
                rows.append({"gf": m["FTAG"], "ga": m["FTHG"],
                             "shots": m["AS"], "sot": m["AST"],
                             "corners": m["AC"],
                             "pts": 3 if m["FTAG"] > m["FTHG"]
                             else (1 if m["FTAG"] == m["FTHG"] else 0)})
        return {k: float(np.mean([r[k] for r in rows]))
                for k in ["gf", "ga", "shots", "sot", "corners", "pts"]}

    def build_match_features(self, home: str, away: str) -> pd.DataFrame:
        """The 12 form features for one fixture, as a 1-row DataFrame.

        A DataFrame (not a bare list) is passed to the Pipelines so
        the feature names match the training data -- otherwise
        sklearn warns that the model was fitted with feature names.
        """
        if home == away:
            raise ValueError("Home team and away team must be different.")
        hf, af = self.team_form[home], self.team_form[away]
        values = {
            "home_gf5": hf["gf"], "home_ga5": hf["ga"],
            "away_gf5": af["gf"], "away_ga5": af["ga"],
            "home_shots5": hf["shots"], "away_shots5": af["shots"],
            "home_sot5": hf["sot"], "away_sot5": af["sot"],
            "home_corners5": hf["corners"], "away_corners5": af["corners"],
            "home_pts5": hf["pts"], "away_pts5": af["pts"],
        }
        return pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)

    def predict_match(self, home: str, away: str,
                      model: str = "linear") -> dict:
        """Predict a fixture.

        model = 'linear' (winner), 'knn', or 'ensemble' (bonus Voting
        ensemble, REPORT.md §7.3 — essentially tied with Linear on
        the test set, MAE 1.4501 vs 1.4487).
        """
        if model not in self.a_models:
            raise ValueError(
                "model must be 'linear', 'knn' or 'ensemble'")
        if self.a_models[model] is None:
            raise ValueError(
                "The Ensemble model is not available "
                "(models/part_a_ensemble*.pkl missing).")
        X = self.build_match_features(home, away)
        m = self.a_models[model]
        home_goals = float(m["FTHG"].predict(X)[0])
        away_goals = float(m["FTAG"].predict(X)[0])
        total_model = float(m["total_goals"].predict(X)[0])
        # Result from the two goal predictions (same rule as
        # train.py: whichever predicted count is higher wins).
        if home_goals > away_goals:
            result = f"Home win ({home})"
        elif home_goals < away_goals:
            result = f"Away win ({away})"
        else:
            result = "Draw"
        if model == "ensemble" and self.results_ensemble is not None:
            test = self.results_ensemble["part_a"]["targets"][
                "total_goals"]["ensemble_test"]
        else:
            # results_a.json nests each target under "targets"
            test = self.results_a["targets"]["total_goals"][model]["test"]
        return {
            "home": home, "away": away, "model": model,
            "home_goals": home_goals, "away_goals": away_goals,
            "total_goals_sum": home_goals + away_goals,
            "total_goals_model": total_model,
            "result": result,
            "test_mae": test["MAE"], "test_rmse": test["RMSE"],
            "test_r2": test["R2"],
            "features": {f: float(X.iloc[0][f]) for f in FEATURES},
        }

    # -- Part B ----------------------------------------------------------
    def predict_image(self, path) -> dict:
        """Classify one image file. Returns predictions + probabilities."""
        if self._b_features is None:
            self._b_features = _load_part_b_features()
        try:
            vec = self._b_features.extract_features(path)
        except Exception as exc:  # unreadable / corrupt file
            raise ValueError(
                f"Could not read image '{Path(path).name}': {exc}") from exc
        X = vec.reshape(1, -1)  # extract_features returns a 1-D vector
        knn_idx = int(self.b_models["knn"].predict(X)[0])
        logreg_idx = int(self.b_models["logreg"].predict(X)[0])
        cluster = int(self.b_models["kmeans"].predict(X)[0])
        out = {
            "path": str(path),
            "knn": self.b_classes[knn_idx],
            "logreg": self.b_classes[logreg_idx],
            "kmeans_cluster": cluster,
            "kmeans": self.b_cluster_to_label[str(cluster)],
            "knn_test_accuracy": self.results_b["knn"]["accuracy"],
            "logreg_test_accuracy":
                self.results_b["logistic_regression"]["accuracy"],
            # Bonus Voting Ensemble (§7.3): identical to KNN on the
            # test set, because KNN k=1 returns 0/1 probabilities and
            # its vote can never be overturned. None if unavailable.
            "ensemble": None,
            "ensemble_test_accuracy": None,
        }
        if self.b_models.get("ensemble") is not None:
            ens_idx = int(self.b_models["ensemble"].predict(X)[0])
            out["ensemble"] = self.b_classes[ens_idx]
            if self.results_ensemble is not None:
                out["ensemble_test_accuracy"] = self.results_ensemble[
                    "part_b"]["ensemble_test"]["accuracy"]
        # Logistic Regression can give a probability per class.
        try:
            proba = self.b_models["logreg"].predict_proba(X)[0]
            out["logreg_proba"] = {
                self.b_classes[i]: round(float(proba[i]), 3)
                for i in range(len(self.b_classes))}
        except Exception:
            out["logreg_proba"] = {}
        return out

    # -- Part C ----------------------------------------------------------
    def predict_news(self, text: str, model: str = "logreg") -> dict:
        """Classify a news text.

        model = 'logreg' (winner), 'svm', or 'ensemble' (bonus Voting
        ensemble, REPORT.md §7.3 — slightly worse than both base
        models on the test set, 0.979 vs 0.985 / 0.982).
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Please type or paste a news article first.")
        if model not in self.c_models:
            raise ValueError("model must be 'logreg', 'svm' or 'ensemble'")
        if self.c_models[model] is None:
            raise ValueError(
                "The Ensemble model is not available "
                "(models/part_c_ensemble.pkl missing).")
        pipe = self.c_models[model]
        label = str(pipe.predict([text])[0])
        if model == "ensemble" and self.results_ensemble is not None:
            test_accuracy = self.results_ensemble["part_c"][
                "ensemble_test"]["accuracy"]
        else:
            test_accuracy = self.results_c["test"][
                "logistic_regression" if model == "logreg"
                else "linear_svm"]["accuracy"]
        out = {
            "text": text, "model": model, "label": label,
            "test_accuracy": test_accuracy,
            "proba_top3": [],
        }
        # Logistic Regression returns probabilities; LinearSVC does
        # not (it gives a decision score, not a probability). The
        # Ensemble DOES return probabilities, because its SVM member
        # is a calibrated classifier (CalibratedClassifierCV, §7.3).
        if model in ("logreg", "ensemble"):
            proba = pipe.predict_proba([text])[0]
            order = np.argsort(proba)[::-1][:3]
            out["proba_top3"] = [
                (str(pipe.classes_[i]), round(float(proba[i]), 3))
                for i in order]
        return out

    # -- Part C, Arabic (bonus) -----------------------------------------
    def predict_arabic(self, text: str, model: str = "logreg") -> dict:
        """Classify an Arabic news text (bonus, REPORT.md §7.2).

        model = 'logreg' (winner, test 0.9299) or 'svm' (0.9277).
        The saved Arabic Pipelines expect PRE-CLEANED text, so the
        raw text is cleaned with clean_arabic_text first — passing
        raw Arabic straight to the Pipeline would give wrong
        predictions. 6 classes: sports, religion, economy, local,
        culture, international.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Please type or paste an Arabic article first.")
        if model not in self.ar_models:
            raise ValueError("model must be 'logreg' or 'svm'")
        if self.ar_models[model] is None:
            raise ValueError(
                "The Arabic models are not available "
                "(models/part_c_arabic_*.pkl missing).")
        if self._clean_arabic is None:
            self._clean_arabic = _load_arabic_cleaner()
        cleaned = self._clean_arabic(text)
        if not cleaned:
            raise ValueError("Text is empty after Arabic cleaning.")
        pipe = self.ar_models[model]
        label = str(pipe.predict([cleaned])[0])
        if self.results_arabic is not None:
            test_accuracy = self.results_arabic["test"][
                "logistic_regression" if model == "logreg"
                else "linear_svm"]["accuracy"]
        else:
            test_accuracy = 0.9299 if model == "logreg" else 0.9277
        out = {
            "text": text, "model": model, "label": label,
            "test_accuracy": test_accuracy,
            "proba_top3": [],
        }
        if model == "logreg":
            proba = pipe.predict_proba([cleaned])[0]
            order = np.argsort(proba)[::-1][:3]
            out["proba_top3"] = [
                (str(pipe.classes_[i]), round(float(proba[i]), 3))
                for i in order]
        return out


# ---------------------------------------------------------------------------
# GUI -- Tkinter widgets only; all answers come from Predictor
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self, predictor: Predictor):
        super().__init__()
        self.predictor = predictor
        self.title("ML Project -- Premier League, Football Images & News")
        self.geometry("760x700")
        self._image_path: str | None = None
        self._thumb = None  # keep a reference or Tkinter drops the image

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_tab_a(notebook)
        self._build_tab_b(notebook)
        self._build_tab_c(notebook)

        status = ttk.Label(
            self,
            text="Models loaded from models/ -- no retraining in this GUI. "
                 "Part A: Linear Regression wins (test MAE 1.45 goals). "
                 "Part B: KNN wins (test accuracy 72.4%). "
                 "Part C: Logistic Regression wins (test accuracy 98.5%). "
                 "Bonus: Voting Ensembles on every tab, and Arabic news "
                 "classification on the News tab (REPORT.md §7).",
            wraplength=740, justify="left")
        status.pack(fill="x", padx=8, pady=(0, 8))

    # -- Tab A ------------------------------------------------------------
    def _build_tab_a(self, notebook):
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Premier League")
        ttk.Label(tab, text="Predict a Premier League match",
                  font=("", 12, "bold")).pack(pady=(10, 4))
        ttk.Label(
            tab,
            text="Pick the two teams. The GUI works out each team's form "
                 "(average of its last 5 matches) by itself -- you do not "
                 "type any numbers. The model then predicts the goals.",
            wraplength=700, justify="left").pack(pady=4)

        form = ttk.Frame(tab)
        form.pack(pady=8)
        ttk.Label(form, text="Home team:").grid(row=0, column=0, sticky="e",
                                                padx=4, pady=4)
        self.home_var = tk.StringVar(value="Arsenal")
        ttk.Combobox(form, textvariable=self.home_var,
                     values=self.predictor.teams, state="readonly",
                     width=22).grid(row=0, column=1, padx=4, pady=4)
        ttk.Label(form, text="Away team:").grid(row=1, column=0, sticky="e",
                                                padx=4, pady=4)
        self.away_var = tk.StringVar(value="Chelsea")
        ttk.Combobox(form, textvariable=self.away_var,
                     values=self.predictor.teams, state="readonly",
                     width=22).grid(row=1, column=1, padx=4, pady=4)
        ttk.Label(form, text="Model:").grid(row=2, column=0, sticky="e",
                                            padx=4, pady=4)
        self.a_model_var = tk.StringVar(value="linear")
        ttk.Combobox(form, textvariable=self.a_model_var,
                     values=["linear", "knn", "ensemble"], state="readonly",
                     width=22).grid(row=2, column=1, padx=4, pady=4)
        ttk.Label(form, text="(linear = Linear Regression, winner; "
                             "knn = KNN Regressor, k=21; "
                             "ensemble = Voting, bonus §7.3)").grid(
            row=2, column=2, sticky="w", padx=4)

        ttk.Button(tab, text="Predict match",
                   command=self._on_predict_match).pack(pady=6)
        self.a_result = ttk.Label(tab, text="", wraplength=700,
                                  justify="left", font=("", 11))
        self.a_result.pack(pady=6, padx=10, anchor="w")
        self.a_features = ttk.Label(tab, text="", wraplength=700,
                                    justify="left", foreground="grey")
        self.a_features.pack(pady=4, padx=10, anchor="w")

    def _on_predict_match(self):
        try:
            r = self.predictor.predict_match(
                self.home_var.get(), self.away_var.get(),
                self.a_model_var.get())
        except ValueError as exc:
            messagebox.showerror("Cannot predict", str(exc))
            return
        self.a_result.config(
            text=f"{r['home']} vs {r['away']}  "
                 f"({r['model']})\n"
                 f"Predicted score: {r['home_goals']:.2f} - "
                 f"{r['away_goals']:.2f}\n"
                 f"Total goals: {r['total_goals_sum']:.2f} "
                 f"(total-goals model: {r['total_goals_model']:.2f})\n"
                 f"Predicted result: {r['result']}\n"
                 f"Test set (total goals): MAE {r['test_mae']:.2f}, "
                 f"RMSE {r['test_rmse']:.2f}, R2 {r['test_r2']:.2f} -- "
                 f"goals are hard to predict, so R2 is near 0; see the report.")
        feats = ", ".join(f"{k}={v:.2f}" for k, v in r["features"].items())
        self.a_features.config(
            text="Form features used (last-5 averages, computed from the "
                 f"EPL files):\n{feats}")

    # -- Tab B ------------------------------------------------------------
    def _build_tab_b(self, notebook):
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Football Image")
        ttk.Label(tab, text="Classify a football photo",
                  font=("", 12, "bold")).pack(pady=(10, 4))
        ttk.Label(
            tab,
            text="Classes: Corner Kick, Free Kick, Penalty Kick, Red Card, "
                 "Yellow Card. (Free Kick is the foul-related class: a free "
                 "kick is the restart awarded after a foul.)",
            wraplength=700, justify="left").pack(pady=4)
        ttk.Button(tab, text="Choose image...",
                   command=self._on_choose_image).pack(pady=6)
        self.b_thumb_label = ttk.Label(tab, text="No image chosen yet.")
        self.b_thumb_label.pack(pady=4)
        ttk.Button(tab, text="Predict image",
                   command=self._on_predict_image).pack(pady=6)
        self.b_result = ttk.Label(tab, text="", wraplength=700,
                                  justify="left", font=("", 11))
        self.b_result.pack(pady=6, padx=10, anchor="w")

    def _on_choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose a football photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.gif *.bmp"),
                       ("All files", "*.*")])
        if not path:
            return
        self._image_path = path
        try:
            from PIL import Image, ImageTk
            img = Image.open(path)
            img.thumbnail((280, 280))
            self._thumb = ImageTk.PhotoImage(img)
            self.b_thumb_label.config(image=self._thumb,
                                      text=Path(path).name, compound="top")
        except Exception as exc:
            messagebox.showerror("Cannot open image", str(exc))
            self._image_path = None

    def _on_predict_image(self):
        if not self._image_path:
            messagebox.showinfo("No image",
                                "Choose an image first, then press Predict.")
            return
        try:
            r = self.predictor.predict_image(self._image_path)
        except ValueError as exc:
            messagebox.showerror("Cannot predict", str(exc))
            return
        proba = ", ".join(f"{k}: {v:.2f}"
                          for k, v in r["logreg_proba"].items())
        ens_line = (f"Ensemble (Voting, bonus §7.3, test accuracy "
                    f"{r['ensemble_test_accuracy']:.1%}): {r['ensemble']}"
                    if r["ensemble"] is not None
                    else "Ensemble (Voting, bonus §7.3): not available "
                         "(models/part_b_ensemble.pkl missing)")
        self.b_result.config(
            text=f"File: {Path(r['path']).name}\n"
                 f"KNN Classifier (winner, test accuracy "
                 f"{r['knn_test_accuracy']:.1%}): {r['knn']}\n"
                 f"Logistic Regression (test accuracy "
                 f"{r['logreg_test_accuracy']:.1%}): {r['logreg']}\n"
                 f"Logistic Regression probabilities: {proba}\n"
                 f"K-Means (unsupervised, cluster {r['kmeans_cluster']} "
                 f"-> most frequent label): {r['kmeans']}\n"
                 f"{ens_line}")

    # -- Tab C ------------------------------------------------------------
    def _build_tab_c(self, notebook):
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="News")
        ttk.Label(tab, text="Classify a news article",
                  font=("", 12, "bold")).pack(pady=(10, 4))
        ttk.Label(
            tab,
            text="Paste a news article below. Classes: business, "
                 "entertainment, politics, sport, tech. Football news "
                 "belongs to 'sport'.",
            wraplength=700, justify="left").pack(pady=4)
        self.c_text = tk.Text(tab, height=10, width=80)
        self.c_text.pack(pady=6, padx=10, fill="both", expand=True)
        self.c_text.insert(
            "1.0",
            "Manchester United beat Chelsea 2-0 at Old Trafford in the "
            "Premier League on Saturday, with goals in each half.")
        row = ttk.Frame(tab)
        row.pack(pady=4)
        ttk.Label(row, text="Model:").pack(side="left", padx=4)
        self.c_model_var = tk.StringVar(value="logreg")
        ttk.Combobox(row, textvariable=self.c_model_var,
                     values=["logreg", "svm", "ensemble"], state="readonly",
                     width=12).pack(side="left", padx=4)
        ttk.Label(row, text="(logreg = Logistic Regression, winner; "
                            "svm = Linear SVM; "
                            "ensemble = Voting, bonus §7.3)").pack(
            side="left", padx=4)
        ttk.Button(tab, text="Predict topic",
                   command=self._on_predict_news).pack(pady=6)
        self.c_result = ttk.Label(tab, text="", wraplength=700,
                                  justify="left", font=("", 11))
        self.c_result.pack(pady=6, padx=10, anchor="w")

        # -- Arabic news (bonus, REPORT.md §7.2) -----------------------
        ar_frame = ttk.LabelFrame(tab, text="Arabic news (bonus)")
        ar_frame.pack(pady=6, padx=10, fill="x")
        ttk.Label(
            ar_frame,
            text="Paste Arabic text. Classes: sports, religion, economy, "
                 "local, culture, international. The GUI cleans the "
                 "Arabic text first (the Arabic models expect "
                 "pre-cleaned text).",
            wraplength=700, justify="left").pack(pady=4, padx=6, anchor="w")
        self.ar_text = tk.Text(ar_frame, height=4, width=80)
        self.ar_text.pack(pady=4, padx=6, fill="x")
        self.ar_text.insert(
            "1.0",
            "فاز فريق ليفربول على تشيلسي بهدفين مقابل لا شيء في "
            "الدوري الإنجليزي الممتاز")
        ar_row = ttk.Frame(ar_frame)
        ar_row.pack(pady=4)
        ttk.Label(ar_row, text="Model:").pack(side="left", padx=4)
        self.ar_model_var = tk.StringVar(value="logreg")
        ttk.Combobox(ar_row, textvariable=self.ar_model_var,
                     values=["logreg", "svm"], state="readonly",
                     width=12).pack(side="left", padx=4)
        ttk.Label(ar_row, text="(logreg = Logistic Regression, winner, "
                               "test 92.99%; svm = Linear SVM, 92.77%)").pack(
            side="left", padx=4)
        ttk.Button(ar_frame, text="Predict Arabic topic",
                   command=self._on_predict_arabic).pack(pady=4)
        self.ar_result = ttk.Label(ar_frame, text="", wraplength=700,
                                   justify="left", font=("", 11))
        self.ar_result.pack(pady=4, padx=6, anchor="w")

    def _on_predict_arabic(self):
        try:
            r = self.predictor.predict_arabic(
                self.ar_text.get("1.0", "end"), self.ar_model_var.get())
        except ValueError as exc:
            messagebox.showerror("Cannot predict", str(exc))
            return
        lines = [f"Predicted topic (Arabic): {r['label']}  ({r['model']})",
                 f"Test accuracy of this model: {r['test_accuracy']:.1%}"]
        if r["proba_top3"]:
            top = ", ".join(f"{label}: {p:.2f}"
                            for label, p in r["proba_top3"])
            lines.append(f"Top 3 probabilities: {top}")
        else:
            lines.append("Linear SVM does not return probabilities, "
                         "only the predicted class.")
        self.ar_result.config(text="\n".join(lines))

    def _on_predict_news(self):
        try:
            r = self.predictor.predict_news(
                self.c_text.get("1.0", "end"), self.c_model_var.get())
        except ValueError as exc:
            messagebox.showerror("Cannot predict", str(exc))
            return
        lines = [f"Predicted topic: {r['label']}  ({r['model']})",
                 f"Test accuracy of this model: {r['test_accuracy']:.1%}"]
        if r["proba_top3"]:
            top = ", ".join(f"{label}: {p:.2f}"
                            for label, p in r["proba_top3"])
            lines.append(f"Top 3 probabilities: {top}")
        else:
            lines.append("Linear SVM does not return probabilities, "
                         "only the predicted class.")
        self.c_result.config(text="\n".join(lines))


def main() -> None:
    """Load the models once, then open the Tkinter window."""
    try:
        predictor = Predictor(ROOT)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Model files missing", str(exc))
            root.destroy()
        except tk.TclError:
            pass
        raise SystemExit(1)
    app = App(predictor)
    app.mainloop()


if __name__ == "__main__":
    main()
