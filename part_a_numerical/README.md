# Part A — Numerical data (Regression): Premier League total goals

## What this part does

Predict **total goals in a Premier League match** (`total_goals = FTHG + FTAG`,
continuous, mean 2.93, range 0–9) from the two teams' recent form.
The same 12 features are also trained to predict **FTHG** (home goals) and
**FTAG** (away goals) separately, so the GUI can infer the match result:
predicted FTHG > FTAG → home win, equal → draw, lower → away win.

## Data

- **Source:** 5 season files provided by the student, in
  `data/` — see [`data/DATA_SOURCE.md`](data/DATA_SOURCE.md).
  1,900 matches (2021/22–2025/26), **1,850 after feature building**
  (50 first-match-of-season rows dropped: no prior form to average).
- **Target (primary):** `total_goals`. Secondary: `FTHG`, `FTAG`.

## Features (12 — all pre-match, no leakage)

For each team, the average over its **last 5 matches played BEFORE this
match** (chronological order, form resets every season, expanding mean
until 5 matches exist): goals scored, goals conceded, shots, shots on
target, corners, points — separately for the home team and the away team.

```
home_gf5, home_ga5, away_gf5, away_ga5,
home_shots5, away_shots5, home_sot5, away_sot5,
home_corners5, away_corners5, home_pts5, away_pts5
```

⚠️ **Leakage warning (read this before the discussion):** the raw files
contain each match's OWN shots/corners/cards (`HS, AS, HST, AST, HF, AF,
HC, AC, HY, AY, HR, AR`) and its scores (`FTHG, FTAG, …`). Those only
exist during/after the match, so using them as features would be cheating
— the model could never predict a future match. They are used **only**
to build the history of past matches, never as inputs for the match
being predicted. Betting-odds columns, `Referee`, `Div` and `Time` were
dropped (reasons in `train.py`).

## Method (per the guidelines)

- Split **70% train / 15% validation / 15% test**, `random_state=42`
  (train 1,294 / val 278 / test 278), same rows for all three targets.
- `StandardScaler` inside an sklearn `Pipeline`, fitted on **train only**.
- **k tuned on the validation set only**, k ∈ {1, 3, 5, 7, 9, 11, 15, 21},
  best k = lowest validation RMSE, separately per target.
- Test set evaluated **once**, at the end.

## Results (test set, n = 278)

| Target | Model | MAE | RMSE | R² | Best k |
|---|---|---|---|---|---|
| **total_goals** (primary) | **Linear Regression** | **1.449** | **1.803** | **−0.023** | – |
| total_goals | KNN Regressor | 1.472 | 1.818 | −0.041 | 21 |
| FTHG | **Linear Regression** | **1.017** | **1.296** | **0.042** | – |
| FTHG | KNN Regressor | 1.038 | 1.332 | −0.012 | 21 |
| FTAG | **Linear Regression** | **0.969** | **1.246** | **0.071** | – |
| FTAG | KNN Regressor | 0.997 | 1.272 | 0.032 | 15 |

**Inferred match result on the test set** (from the FTHG/FTAG models):
Linear 52.2% correct, KNN 47.5%, vs 43.9% for an "always say home win"
baseline.

## Which model won, and why

**Linear Regression wins on all three targets** — but only by a little
(about 0.02–0.03 goals of MAE). The honest headline is that **both models
are weak**: R² ≈ 0 means they barely beat predicting the average
(2.93 goals) for every match. That is not a bug in the code; it is what
football goals look like — goals are rare, high-variance events, and a
team's last-5 form correlates only very weakly with how many goals the
next match produces (see `figures/eda_correlation.png`: the strongest
feature–target correlations are ≈ 0.1).

Why Linear still beats KNN here:

1. **KNN memorises noise.** With 12 noisy features, "similar past
   matches" are rarely truly similar, so averaging the neighbours'
   goal counts adds variance. The tuning curve proves it: validation
   RMSE improves steadily as k grows (k=1 is worst, k=21 best) — the
   model wants *more* averaging, i.e. less locality, which is exactly
   what a global linear model does.
2. **Linear Regression smooths.** It fits one slope per form feature
   over all 1,294 training matches, so a single freak 6-goal game
   cannot drag a prediction around the way it can drag KNN's
   neighbourhood.
3. The coefficients are small and sensible (e.g. for FTAG, away goals
   scored in the last 5 has the largest positive coefficient, +0.18),
   which is what you expect when the signal is weak but real.

Full numbers, including train/validation metrics and every k tried, are
in [`results_a.json`](results_a.json).

## How to run

```bash
# from the repository root (uses the project venv, Python 3.12):
venv/bin/python part_a_numerical/train.py
```

This regenerates the figures in `figures/`, `results_a.json`, and the
saved models in `../models/`. Requirements are in the repository-root
`requirements.txt`.

## Saved models (for the GUI — load, do not retrain)

All are sklearn `Pipeline(StandardScaler + model)`, so the GUI passes
the **12 raw form features in the order listed above** and gets a
prediction back — no manual scaling.

| File | Model |
|---|---|
| `../models/part_a_linear.pkl` | Linear Regression — **total_goals** (primary) |
| `../models/part_a_knn.pkl` | KNN Regressor (k=21) — **total_goals** |
| `../models/part_a_linear_fthg.pkl` | Linear Regression — FTHG |
| `../models/part_a_knn_fthg.pkl` | KNN Regressor (k=21) — FTHG |
| `../models/part_a_linear_ftag.pkl` | Linear Regression — FTAG |
| `../models/part_a_knn_ftag.pkl` | KNN Regressor (k=15) — FTAG |

GUI result call: `pred_FTHG > pred_FTAG` → Home win; `==` → Draw;
`<` → Away win. Predicted total goals = `pred_FTHG + pred_FTAG`
(≈ the direct total_goals model; the two agree within ~0.1 goals on
the test set on average).

## Figures

- `figures/eda_total_goals_hist.png` — distribution of total goals
- `figures/eda_correlation.png` — feature/target correlations
- `figures/k_tuning_<target>.png` — validation RMSE vs k (one per target)
- `figures/pred_vs_actual_<target>_<model>.png` — Predicted vs Actual,
  test set (6 plots: 3 targets × 2 models)
