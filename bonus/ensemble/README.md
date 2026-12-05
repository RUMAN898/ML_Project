# Bonus — Ensemble (Voting)

Guidelines bonus: combine models with Voting, and compare the ensemble
with the base models on the **same test set**, explaining how it works
and why it did (or did not) improve.

## What voting is

One model makes one kind of mistake. A Voting ensemble asks several
different models the same question and averages their answers:

- **Regression (Part A):** the ensemble prediction is the (weighted)
  average of the base models' predicted numbers.
- **Classification (Parts B and C):** the ensemble averages the base
  models' predicted probabilities for each class (soft voting) and
  picks the class with the highest average probability.

Averaging helps when the base models make *different* mistakes, so
their errors partly cancel. It does **not** help when both models are
wrong in the same way — then the average is wrong too. An ensemble is
never guaranteed to beat its best base model. That is the whole point
of this bonus: measure it, don't assume it.

## Ensembles built

| Part | Ensemble | Weights (validation) |
|---|---|---|
| A | VotingRegressor(Linear Regression, KNN Regressor) — one per target: total_goals, FTHG, FTAG | total_goals (2,1), FTHG (3,1), FTAG (3,1) |
| B | VotingClassifier, soft voting(Logistic Regression C=0.01, KNN k=1) | (1,1) |
| C | VotingClassifier, soft voting(Logistic Regression C=1.0, Linear SVM C=0.1) | (1,1) |

Weights were tried on the **validation set only** — (1,1), (2,1),
(1,2), (3,1), (1,3) — and the best pair was kept. The test set was
evaluated once, at the end. All base models, preprocessing and splits
are identical to Parts A/B/C (`random_state=42`); the base scores
reproduced here match `results_a.json` / `results_b.json` /
`results_c.json` exactly, which proves the comparison is on the same
test sets.

**Part C note — why the SVM is calibrated:** soft voting needs
probabilities, but `LinearSVC` has no `predict_proba` — it only
returns a class. The SVM inside the ensemble is therefore wrapped in
`CalibratedClassifierCV(cv=3)`: it fits the SVM on 3 folds of the
*training* data only and maps decision scores to probabilities. The
probabilities are calibrated scores, not native SVM probabilities.
Calibration costs a little: the calibrated SVM scores 0.976 on test
vs 0.982 for the raw SVM. Both numbers are reported in
`ensemble_results.json`; the ensemble is compared against the raw
base models.

## Results (test set, evaluated once)

### Part A — total goals (n = 278)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.4487 | 1.8025 | −0.0234 |
| KNN Regressor (k=21) | 1.4723 | 1.8176 | −0.0406 |
| **Voting ensemble (weights 2,1)** | **1.4501** | **1.7999** | **−0.0204** |

Also: FTHG ensemble MAE 1.0174 / RMSE 1.2986 / R² 0.0374 (linear
1.0174 / 1.2958 / 0.0416); FTAG ensemble MAE 0.9693 / RMSE 1.2459 /
R² 0.0711 (linear 0.9685 / 1.2458 / 0.0713). Inferred match result:
ensemble 51.44% vs Linear Regression 52.16%.

**Verdict — essentially a tie, not an improvement.** The ensemble's
MAE is a fraction worse than Linear Regression, its RMSE/R² a
fraction better, and its inferred match result slightly worse.
Averaging removed a little of KNN's variance but diluted Linear
Regression's signal. Both models run on the same 12 weak form
features and make largely the *same* mistakes, and averaging cannot
fix mistakes both models share.

### Part B — images (n = 627)

| Model | Accuracy |
|---|---|
| Logistic Regression (C=0.01) | 0.5821 |
| KNN Classifier (k=1) | 0.7241 |
| **Voting ensemble (weights 1,1)** | **0.7241** |

**Verdict — no improvement: the ensemble is exactly KNN**, with
identical per-class metrics and an identical confusion matrix. The
reason is in the probabilities: KNN with k=1 returns probabilities
of 0 or 1, so in the soft-vote average its chosen class always gets
+0.5 while Logistic Regression can add at most ~0.35 to any other
class — KNN's vote can never be overturned, whatever weights were
tried (on validation, all weight pairs gave 0.7161 except those
favouring LogReg). The ensemble is a KNN clone, not a combination.
A real gain would need a KNN with k>1 (so its probabilities are not
0/1) or a much smaller KNN weight — a lesson for the discussion, not
a flaw in the voting idea itself.

### Part C — news (n = 334)

| Model | Accuracy |
|---|---|
| Logistic Regression (C=1.0) | 0.985 (329/334) |
| Linear SVM, raw (C=0.1) | 0.982 (328/334) |
| Linear SVM, calibrated (ensemble member) | 0.976 (326/334) |
| **Voting ensemble (weights 1,1)** | **0.979 (327/334)** |

**Verdict — the ensemble made things slightly worse**, by one or two
articles. Two reasons: (1) the ensemble member is the *calibrated*
SVM (0.976), not the raw SVM (0.982) — calibration cost two
articles, and the ensemble inherits that cost; (2) both base models
are already at 98%+ on the same 5,000 TF-IDF features and make
almost the same mistakes (business vs politics), so averaging adds
no new information — it can only re-decide the few borderline
articles, and here it re-decided two of them the wrong way
(business recall fell from 0.961 to 0.935). On validation every
weight pair scored the same 0.982, so no weight choice could have
fixed this.

## Overall lesson (for the discussion)

The ensemble bonus did **not** produce a better model in any part —
and that is a valid, gradable result. The guidelines ask for a
comparison and an explanation of *why it did or did not improve*,
not for an improvement. In all three parts the base models share the
same features and the same blind spots, so voting mostly re-weights
existing errors instead of cancelling them. Ensembles help most when
the members are *diverse* (different features, different model
families, different data) — here they are not diverse enough.

## Files

| File | What it is |
|---|---|
| `ensemble.py` | The whole bonus: data loading (reusing the original Part A/B/C code so splits and features are identical), base-model refits, weight tuning on validation, Voting ensembles, test evaluation, figures, saved models. Run: `venv/bin/python bonus/ensemble/ensemble.py` (~5 min) |
| `ensemble.ipynb` | Notebook, **executed with outputs saved, 10 cells, 0 errors**. Cell 1 runs `ensemble.py` end to end; later cells load the saved results/models and display the summary, demo predictions and figures. |
| `make_notebook.py` | Builds `ensemble.ipynb` from the cell definitions. |
| `ensemble_results.json` | All numbers: base test metrics (reproduced) + original test metrics, validation scores for every weight pair, chosen weights, ensemble test metrics (per-class P/R/F1 + confusion matrices for B/C), calibrated-SVM accuracy, and the written verdicts. |
| `figures/` | `pred_vs_actual_total_goals_ensemble.png`, `confusion_ensemble_b.png`, `confusion_ensemble_c.png` |
| `../../models/part_a_ensemble.pkl` (+ `_fthg`, `_ftag`) | VotingRegressor Pipelines (scaler + VotingRegressor), loadable by the GUI exactly like the base models. |
| `../../models/part_b_ensemble.pkl` | VotingClassifier Pipeline (scaler + PCA + VotingClassifier). Takes the same 1860-dim HOG+histogram vector as the base Part B models. |
| `../../models/part_c_ensemble.pkl` | VotingClassifier Pipeline (TF-IDF + VotingClassifier). Takes raw text, like the base Part C models. |

## How to use the ensembles in the GUI

Load them with `joblib.load()` exactly like the base models — they
are sklearn Pipelines / Voting objects with `.predict()` (and
`.predict_proba()` for Parts B and C). Part A takes a DataFrame with
the 12 form-feature columns; Part B takes a 1860-dim feature vector
from `part_b_images/features.py::extract_features` reshaped to
`(1, -1)`; Part C takes raw text strings.

## What was NOT changed

No original Part A/B/C model, result, notebook, report, README, GUI
file or zip was retrained or changed. This bonus only *reads* the
original data and code and *writes* new files under `bonus/ensemble/`
and the three new `part_*_ensemble.pkl` model files.
