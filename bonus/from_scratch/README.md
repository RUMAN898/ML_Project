# Bonus 2 — Implementation from scratch (NumPy only)

Two models re-implemented with **pure NumPy gradient descent** and
compared with the scikit-learn versions, on **identical splits,
features and test sets** — so the comparison is fair.

| Model | Scratch (NumPy GD) | scikit-learn | Verdict |
|---|---|---|---|
| **Linear Regression — Part A** (total goals) | test MAE **1.4487**, RMSE **1.8025**, R² **−0.0234** | test MAE **1.4487**, RMSE **1.8025**, R² **−0.0234** | **Identical.** Max coefficient difference **5.3e-16** (machine precision); intercept 2.8810 both. |
| **Softmax Logistic Regression — Part B** (5 image classes) | test accuracy **0.5869** (368/627) | test accuracy **0.5821** (365/627) | **Effectively identical** — scratch +3 images. Optimiser/regularisation noise, not a better model. |

Per-class F1 (scratch vs sklearn): Corner Kick 0.615 vs 0.608,
Free Kick 0.551 vs 0.535, Penalty Kick 0.629 vs 0.637,
Red Card 0.559 vs 0.558, Yellow Card 0.569 vs 0.560.
Free Kick stays the weakest class for both.

## How it works (one paragraph each, for the discussion)

**Linear Regression.** Loss = Mean Squared Error.
Gradient: `grad = (2/n) * X^T (y_pred - y_true)`, update
`w <- w - lr * grad`, with `lr=0.1`, 5,000 full-batch steps, starting
from zero weights. Features standardised with the **train** mean/std
only. The MSE loss has a single global minimum, so any optimiser
that converges finds the same weights as sklearn's closed-form
solver — that is why the coefficients match to 1e-15.

**Softmax Logistic Regression.** Loss = cross-entropy + L2
(`lambda=0.01` on W only). Gradient:
`dW = X^T (P - Y) / n + 2*lambda*W`, `db = sum(P - Y)/n`, where
`P = softmax(X @ W + b)` and `Y` is the one-hot true label.
`lr=0.5`, 800 full-batch steps, weights initialised `N(0, 0.01)`
(seed 42). Inputs are the same 150 PCA features as the sklearn
model (scaler+PCA taken from the saved Pipeline, fitted on train
only), standardised again with the train mean/std for stable steps.
sklearn uses L-BFGS with `C=0.01` (very strong regularisation);
the scratch model uses plain gradient descent — both land on the
same ~58–59% plateau, because the HOG features are not linearly
separable. No linear classifier, however optimised, can do much
better on this data.

## Files

| File | What it is |
|---|---|
| `from_scratch.py` | The whole implementation, heavily commented. Run it: `venv/bin/python bonus/from_scratch/from_scratch.py` (from the project root, ~10 s). Regenerates the results JSON, figures and the `.npz` weights. |
| `from_scratch.ipynb` | Same work as a notebook, **executed with outputs saved** (11 cells, 4 plots, 0 errors). Open it in Jupyter/VS Code. |
| `make_notebook.py` | Builds the notebook above. |
| `predict_scratch.py` | Predict with the saved `.npz` weights using **NumPy only — no scikit-learn import at all**. `predict_linear_scratch(X_raw_12)` and `predict_logreg_scratch_from_1860(X_1860)`. Run it for a demo. |
| `from_scratch_results.json` | Hyperparameters, loss history (every 100 epochs), coefficient table (sklearn vs scratch, side by side), test metrics scratch vs sklearn, and the written verdict. |
| `figures/` | `loss_linear_scratch.png`, `pred_vs_actual_linear_scratch.png`, `loss_logreg_scratch.png`, `confusion_logreg_scratch.png` (plus `nb_*` copies embedded in the notebook). |

## Saved weights

- `models/part_a_linear_scratch.npz` — weights (13: 12 coefficients + intercept), feature mean/std, feature names.
- `models/part_b_logreg_scratch.npz` — W (150×5), b (5), PCA-feature mean/std, plus the scaler mean/scale and PCA mean/components, so `predict_scratch.py` can go from a raw 1860-dim HOG+histogram vector to a class with NumPy only.

## What was NOT touched

No original Part A/B/C model, result, notebook, report, README, GUI
file or zip was retrained or changed. The scratch code only *reads*
`part_a_numerical/train.py` and `part_b_images/train.py` (for the
identical feature building / splits) and *loads* the saved sklearn
models as the reference to compare against.
