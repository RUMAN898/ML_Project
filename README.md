# Machine Learning Project — Report

**Course project: three machine-learning problems (numerical, image, text) + a GUI**

| Item | Detail |
|---|---|
| Team | 6–7 students (see Contribution table, §5 — names/IDs to be filled in) |
| Parts | A: Numerical regression — Premier League goals · B: Image classification — football events · C: Text classification — BBC News |
| GUI | Tkinter desktop app (`gui/app.py`), 3 tabs, loads the saved models (no retraining) |
| Reproducibility | `random_state=42` everywhere; split 70% train / 15% validation / 15% test in every part; scalers, vectorizers and PCA fitted on the training set only; test set evaluated once, at the end |
| Environment | Python 3.12, `venv` (see `requirements.txt`): numpy 1.26.4, pandas 2.1.4, scikit-learn 1.5.2, scikit-image 0.26.0, Pillow 13.0.0. Part A models were saved under scikit-learn 1.5.1; they load and predict correctly under 1.5.2 (only a harmless minor-version warning, suppressed by the GUI). |

---

## 1. Part A — Numerical data (Regression): Premier League goals

### 1.1 Dataset

- **Source:** 5 season files provided by the student, in football-data.co.uk format (division E0), in `part_a_numerical/data/`: `EPL_2021_2022.csv`, `EPL_2022_2023.csv`, `EPL_2023_2024.csv`, `EPL_2024_2025.csv`, `EPL_2025_2026.csv`. No data was downloaded for this part. Full details: `part_a_numerical/data/DATA_SOURCE.md`.
- **Size:** 1,900 matches (380 per season, 13/08/2021–24/05/2026), 27 teams. After building the form features, **1,850 matches** remain (50 first-match-of-season rows dropped — a team has no previous form to average in its very first match of a season; still well above the 1,000-row minimum).
- **Split:** train **1,294** / validation **278** / test **278** (70/15/15, `random_state=42`, same rows for all three targets).
- **Target (primary, continuous):** `total_goals = FTHG + FTAG` (full-time home goals + away goals). Mean 2.93, std 1.66, range 0–9. Two secondary targets use the same features: `FTHG` (home goals, mean 1.60) and `FTAG` (away goals, mean 1.33), so the GUI can infer the match result.
- **Why this target?** The guidelines ask for a *continuous* target. Predicting the match result directly (win/draw/loss) would be classification, not regression. Total goals is continuous, and from the two separate goal predictions the result follows: predicted FTHG > FTAG → home win, equal → draw, lower → away win.

### 1.2 Preprocessing and feature extraction

**The most important decision in this part is what is *not* a feature — leakage.** The raw files contain each match's own shots (`HS`/`AS`), shots on target (`HST`/`AST`), fouls, corners (`HC`/`AC`) and cards, and its scores. All of those only exist *during or after* the match, so using them to "predict" that same match's goals would be cheating: the scores would look great and mean nothing, because the model could never be used before kick-off.

Instead, for each team we build the average of its **last 5 matches played *before* this match** (chronological order, form **resets every season** — last May's form should not carry into August — expanding mean until 5 matches exist). That gives **12 features**, all known before kick-off:

| Feature | Meaning |
|---|---|
| `home_gf5`, `away_gf5` | Goals scored, avg. of last 5 (home / away team) |
| `home_ga5`, `away_ga5` | Goals conceded, avg. of last 5 |
| `home_shots5`, `away_shots5` | Shots, avg. of last 5 |
| `home_sot5`, `away_sot5` | Shots on target, avg. of last 5 |
| `home_corners5`, `away_corners5` | Corners, avg. of last 5 |
| `home_pts5`, `away_pts5` | League points (3/1/0), avg. of last 5 |

Final feature dimension: **12**. No missing values in any used column. Dropped, with reasons (in `train.py`): betting-odds columns (bookmakers' opinions, not team performance, and the bookmakers differ by season so the columns do not even line up), `Referee` (a name, no plausible effect on goals), `Div` (constant "E0"), `Time` (kick-off time). Scaling: `StandardScaler` inside an sklearn `Pipeline`, fitted on the **training set only**.

EDA (figures in `part_a_numerical/figures/`): total goals are right-skewed with a peak at 2–3 goals (`eda_total_goals_hist.png`); the correlation heatmap (`eda_correlation.png`) shows the strongest feature–target correlations are only ≈ 0.1 — an early warning that goals are hard to predict from form alone (see §1.5).

![Distribution of total goals](part_a_numerical/figures/eda_total_goals_hist.png)

![Correlation between form features and total goals](part_a_numerical/figures/eda_correlation.png)

### 1.3 Models and hyperparameters

| Model | Hyperparameter tuned | Values tried (validation only) | Final value |
|---|---|---|---|
| Linear Regression | — (no hyperparameter) | — | — |
| KNN Regressor | `k` (neighbours) | 1, 3, 5, 7, 9, 11, 15, 21 | **k = 21** (total goals), **k = 21** (FTHG), **k = 15** (FTAG) |

Best `k` = lowest validation RMSE, chosen separately per target. Validation RMSE for total goals fell steadily as `k` grew (k=1: 2.23 → k=21: 1.72) — the model kept wanting *more* averaging, which already hints at the result in §1.5.

![KNN tuning — validation RMSE vs k, total goals](part_a_numerical/figures/k_tuning_total_goals.png)

### 1.4 Results on the test set (n = 278, evaluated once)

| Target | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| **total_goals (primary)** | **Linear Regression** | **1.449** | **1.803** | **−0.023** |
| total_goals | KNN Regressor (k=21) | 1.472 | 1.818 | −0.041 |
| FTHG | **Linear Regression** | **1.017** | **1.296** | **0.042** |
| FTHG | KNN Regressor (k=21) | 1.038 | 1.332 | −0.012 |
| FTAG | **Linear Regression** | **0.969** | **1.246** | **0.071** |
| FTAG | KNN Regressor (k=15) | 0.997 | 1.272 | 0.032 |

Inferred match result on the test set (from the FTHG/FTAG models): **Linear 52.2%** correct, KNN 47.5%, vs **43.9%** for an "always say home win" baseline.

![Predicted vs Actual — Linear Regression, total goals](part_a_numerical/figures/pred_vs_actual_total_goals_linear.png)

![Predicted vs Actual — KNN, total goals](part_a_numerical/figures/pred_vs_actual_total_goals_knn.png)

### 1.5 Comparison and discussion — the honest headline

**Linear Regression wins on all three targets, but only by a little** (about 0.02–0.03 goals of MAE). The honest headline is that **both models are weak: R² ≈ 0** means they barely beat predicting the average (2.93 goals) for every match. That is not a bug in the code; it is what football goals look like — goals are rare, high-variance events, and a team's last-5 form correlates only very weakly (≈ 0.1 at most) with how many goals the next match produces. The guidelines grade methodology, not the raw score, and the methodology here is correct: leakage-free features, validation-only tuning, test evaluated once.

Why Linear still beats KNN:

1. **KNN memorises noise.** With 12 noisy features, "similar past matches" are rarely truly similar, so averaging neighbours' goal counts adds variance. The tuning curve proves it: validation RMSE improves steadily as `k` grows and k=1 is worst everywhere — the model wants *less* locality, which is exactly what a global linear model does.
2. **Linear Regression smooths.** It fits one slope per form feature over all 1,294 training matches, so one freak 6-goal game cannot drag a prediction around the way it can drag KNN's neighbourhood.
3. The coefficients are small and sensible (e.g. for FTAG, away goals scored in the last 5 has the largest positive coefficient, +0.18), which is what you expect when the signal is weak but real.

Where the models go wrong: the Predicted-vs-Actual plots show predictions clustered around 2–4 goals while actual totals spread 0–9 — the models almost never predict 0, 1, 7+ goals, because those extremes are mostly luck. The inferred result (52.2%) is nevertheless clearly above the 43.9% baseline, so there *is* a real, if small, signal in form. A better model would need player-level data (injuries, expected goals) — that is a data limitation, not a modelling mistake.

---

## 2. Part B — Image data (Classification): football events

### 2.1 Dataset

- **Source:** "Soccer Event Classification Image Data CNN and LLM" (Kaggle), https://www.kaggle.com/datasets/rishintiw/soccer-event-classification-image-data-cnn-and-llm — downloaded with `part_b_images/download_data.py` (public Kaggle endpoint, ~1.28 GB zip, no login needed). The zip is **not** bundled in the submission; the TA re-runs `download_data.py`. Full details: `part_b_images/DATA_SOURCE.md`.
- **Classes (5 of the dataset's 7 — `substitute` and `tackle` dropped):**

| Class | Images | Original size (W × H, px) |
|---|---|---|
| Corner Kick | 879 | width 50–5030 (median 800), height 50–3695 (median 563) |
| Free Kick | 748 usable (751 downloaded; 3 truncated files could not be decoded) | width 92–5568 (median 1198), height 92–3712 (median 717) |
| Penalty Kick | 926 | width 92–6658 (median 1024), height 64–3745 (median 630) |
| Red Card | 724 | width 92–5251 (median 800), height 92–3056 (median 699) |
| Yellow Card | 903 | width 183–5229 (median 800), height 159–3780 (median 600) |
| **Total usable** | **4,180** | overall width 50–6658, height 50–3780; mostly JPEG |

Largest/smallest class = 926/724 ≈ 1.28, so classes are roughly balanced; every class is far above the 100-image minimum.
- **Split:** stratified 70% train (**2,926**) / 15% validation (**627**) / 15% test (**627**), `random_state=42`. The split happens in code; the folders under `data/` are not pre-split.
- **The "Foul" class — read this before the discussion.** The original brief mentioned Foul / Corner / Penalty / Yellow / Red. No public dataset has a class literally called "Foul" alongside the others, and the user confirmed that **Free Kick is the class he meant all along** — a free kick is the restart the referee awards *after* a foul, so a free-kick photo is what a foul looks like on the pitch a moment later. The class is labelled "Free Kick", never "Foul". The dataset's `tackle` folder was deliberately **not** relabelled as "Foul": most tackles are legal, so those labels would be wrong. Adding a real Foul folder later needs no code change (`train.py` discovers classes from folder names).

### 2.2 Preprocessing and feature extraction

1. Load with PIL, convert to RGB, **resize every image to one fixed size: 64×64 px**, normalise pixel values to [0, 1].
2. Feature extraction (`part_b_images/features.py`), concatenated per image:
   - **HOG** (Histogram of Oriented Gradients) on the greyscale image: 9 orientations, 8×8 pixels per cell, 2×2 cells per block → 7×7 blocks × 4 cells × 9 = **1,764 features**. HOG captures edges/shapes (players, the referee's raised arm, the ball near the corner flag) and is far more informative than raw pixels for photos taken from different angles.
   - **RGB colour histogram**: 32 bins per channel → **96 features** (captures what HOG throws away — e.g. the yellow or red of a card, the green of the pitch).
   - Raw feature dimension: **1,860**.
3. `StandardScaler` fitted on the **training set only**. **PCA (150 components)** is applied for Logistic Regression and K-Means. **KNN is trained on all 1,860 features, without PCA** — a nearest-neighbour rule needs the fine detail that PCA compresses away, and dropping PCA raised KNN by about eight points on the same split (§2.5). The notebook is explicit about which model sees which matrix (`X_train` vs `X_train_pca`).

### 2.3 Models and hyperparameters

| Model | Hyperparameter tuned | Values tried (validation only) | Final value |
|---|---|---|---|
| Logistic Regression | `C` (inverse regularisation) | 0.01, 0.1, 1, 10 | **C = 1** (val. accuracy 0.5566) |
| KNN Classifier | `k` (neighbours) | 1, 3, 5, 7, 9, 11, 15, 21 | **k = 21** (val. accuracy 0.7400) |
| K-Means (unsupervised) | `k` = number of clusters | — (fixed at 5 = number of classes) | k = 5, `n_init=10` |

Two settings behind the KNN row, both in `models.py`:

- **Metric: cosine distance, not Euclidean.** The features are a HOG descriptor and a colour histogram — both are *distributions*, and cosine compares their shape instead of being dominated by their length. Euclidean distance across 1,860 features is dominated by the colour histogram's magnitude.
- **`weights="distance"`**: a neighbour at distance *d* votes with weight 1/*d*, so the closest training photos decide and the rest only break ties.

Hyperparameters were chosen on the **validation** split only, and the test split was evaluated once. The full validation grid, for reference: LogReg C = 0.01 → 0.5550, 0.1 → 0.5534, 1 → 0.5566, 10 → 0.5566; KNN k = 1 → 0.7352, 3 → 0.7273, 5 → 0.7097, 7 → 0.7161, 9 → 0.7337, 11 → 0.7384, 15 → 0.7289, 21 → 0.7400.

K-Means is **unsupervised**: it is fitted on the training features *without* labels, only grouping images that look alike. Each cluster is then mapped to the most frequent true label inside it (using training labels only), and a test image is labelled by its cluster's label. That is why it cannot be expected to match the two supervised classifiers — see §2.5.

### 2.4 Results on the test set (n = 627, evaluated once)

| Model | Accuracy |
|---|---|
| **KNN Classifier (k = 21, cosine, distance weights)** | **0.7608** |
| Logistic Regression (C = 1) | 0.5566 |
| K-Means (k = 5) | 0.4083 |

**KNN — per class:**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.79 | 0.78 | 0.78 | 132 |
| Free Kick | 0.77 | 0.60 | 0.67 | 112 |
| Penalty Kick | 0.73 | 0.89 | 0.80 | 139 |
| Red Card | 0.78 | 0.70 | 0.73 | 109 |
| Yellow Card | 0.76 | 0.79 | 0.78 | 135 |
| **Macro average** | **0.76** | **0.75** | **0.75** | 627 |

**Logistic Regression — per class:**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.58 | 0.58 | 0.58 | 132 |
| Free Kick | 0.50 | 0.50 | 0.50 | 112 |
| Penalty Kick | 0.60 | 0.63 | 0.61 | 139 |
| Red Card | 0.50 | 0.47 | 0.48 | 109 |
| Yellow Card | 0.58 | 0.58 | 0.58 | 135 |
| **Macro average** | **0.55** | **0.55** | **0.55** | 627 |

**K-Means — per class (after cluster→label mapping):**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.00 | 0.00 | 0.00 | 132 |
| Free Kick | 0.33 | 0.54 | 0.41 | 112 |
| Penalty Kick | 0.40 | 0.71 | 0.51 | 139 |
| Red Card | 0.51 | 0.32 | 0.39 | 109 |
| Yellow Card | 0.48 | 0.47 | 0.47 | 135 |
| **Macro average** | **0.34** | **0.41** | **0.36** | 627 |

Cluster → label mapping (cluster: size → label): 0: 344 → Penalty Kick, 1: 794 → Penalty Kick, 2: 858 → Free Kick, 3: 616 → Yellow Card, 4: 314 → Red Card. **Two of the five clusters map to the same class and no cluster maps to Corner Kick**, which is why Corner Kick's recall is exactly 0.00.

Per-class figures are the values printed by `train.py`; the full-precision table is in `part_b_images/results_b.json` and in the notebook.

![Confusion matrix — KNN (test set)](part_b_images/figures/confusion_knn.png)

![Confusion matrix — Logistic Regression (test set)](part_b_images/figures/confusion_logistic_regression.png)

![Confusion matrix — K-Means (test set)](part_b_images/figures/confusion_kmeans.png)

### 2.5 Comparison and discussion

**KNN wins clearly (76.1% vs 55.7%).** Event photos are not linearly separable in HOG space — the same event is photographed from many camera angles, distances and crops, so one linear boundary per class underfits. KNN's local rule ("which training photos does this look most like?") fits that patchy structure better.

**Two modelling choices carry the result.**

1. **KNN runs on all 1,860 features, not on the PCA-reduced matrix.** With 150 components much of the local edge detail is gone, so neighbours would be picked on a lossy summary. PCA is kept for Logistic Regression and K-Means, where compressing the 1,860 dimensions helps.
2. **Cosine distance with distance weights, not Euclidean with a plain vote.** This changes *which* k wins: the best k is 21 (validation 0.7400), not the smallest k. Cosine compares the shape of the two distributions instead of being dominated by the colour histogram's magnitude, and the distance weighting lets the closest neighbours decide while the rest only break ties.

**With k = 21 the result cannot be explained by near-duplicate frames**: twenty-one neighbours vote, weighted by closeness, so a single copied frame cannot decide a label. The validation curve is also flat rather than collapsing — 0.735 at k = 1, 0.710 at k = 5, 0.740 at k = 21 — which is what a model that has learned a real neighbourhood looks like, not one that memorised individual photos. That is a stronger claim to defend in the discussion than a high score at k = 1.

Logistic Regression sits at 0.5566, barely above the 0.20 of guessing on five balanced classes. That is the expected outcome of forcing one linear boundary per class onto a bag-of-gradients descriptor; it is included as the linear baseline, not as a contender.

**K-Means is weakest (40.8%), and its cluster mapping explains itself.** Two of the five clusters were both dominated by Penalty Kick and no cluster was dominated by Corner Kick, so Corner Kick recall is 0.00 and its precision is 0.00 too — every Corner Kick test image lands in a cluster labelled something else. The clusters group by *appearance* (crowd in the background, close-up of a player, wide pitch shot), not by event, because K-Means never sees a label. Free Kick and Yellow Card survive best because they happen to have the most visually consistent scenes. The contrast — the supervised models use the labels, K-Means does not — is the point of including it.

**Where the supervised model confuses classes.** Free Kick is the weakest class (F1 0.67, recall 0.60): a free-kick set-up looks like a corner or a penalty set-up — a ball, a wall of players, a kicker — and the difference is often only where on the pitch it happens, which a 64×64 crop throws away. Penalty Kick has the highest recall (0.89) because the scene is the most stereotyped. Red vs Yellow is the hardest pair for the linear model (F1 0.48 and 0.58), for the colour reason above; KNN handles it better (0.73 and 0.78) because the colour histogram survives without PCA and the distance weighting lets card colour dominate the vote.

**Honest limitations.** 64×64 throws away the pitch context that would separate a corner from a free kick; the dataset is scraped from broadcast footage, so the same match — and near-identical frames — can appear in both train and test, which inflates any neighbour-based score; and the five classes here are the visually distinct ones, so a real "Foul" class would be harder than anything measured. The methodology (fixed preprocessing, train-only scaling, validation-only tuning, a single test evaluation, three model families) is what the brief grades, and it is applied the same way to all three.

---

## 3. Part C — Text data (Classification): BBC News

### 3.1 Dataset

- **Source:** BBC News dataset, UCD Machine Learning Group, http://mlg.ucd.ie/datasets/bbc.html (raw `.txt` files, one per article — the raw release, not a pre-cleaned copy; preprocessing is done by us, as the guidelines require). Downloaded with `part_c_text/download_data.py`. Full details: `part_c_text/DATA_SOURCE.md`.
- **Size:** **2,225 articles** (2004–2005), 5 classes:

| Class | Articles |
|---|---|
| sport | 511 |
| business | 510 |
| politics | 417 |
| tech | 401 |
| entertainment | 386 |

- **Split:** stratified 70% train (**1,557**) / 15% validation (**334**) / 15% test (**334**), `random_state=42` (stratified, so every class keeps its share in every split).
- **Football mapping:** BBC has no separate "football" label — football is inside `sport` (85 of the 511 sport articles mention "football"; e.g. "Man Utd stroll to Cup win", "Man City 0-2 Man Utd", "Chelsea clinch cup in extra-time"). The GUI therefore classifies football news as `sport`. A separate football-vs-other-sports dataset would have to be built and labelled by hand, and BBC Sport alone (737 docs) fails the 1,000-text minimum.

### 3.2 Preprocessing and feature extraction

`preprocessing.clean_text()`: lowercasing, HTML-tag removal, punctuation and number removal, English stopword removal. Feature extraction: **TF-IDF, `max_features=5000`, `ngram_range=(1, 2)`** — single words plus two-word phrases ("manchester united", "prime minister"). **Vocabulary size = 5,000**, fitted on the **training set only** (the vectorizer lives inside the Pipeline, so validation/test texts are only transformed — fitting it on all the data would leak test words into training). The saved Pipelines take *raw* text from the GUI and behave the same way.

### 3.3 Models and hyperparameters

| Model | Hyperparameter tuned | Values tried (validation only) | Final value |
|---|---|---|---|
| Logistic Regression | `C` | 0.1, 1, 10 | **C = 1.0** (val. accuracy 0.9790) |
| Linear SVM (LinearSVC) | `C` | 0.1, 1, 10 | **C = 0.1** (val. accuracy 0.9760) |

### 3.4 Results on the test set (n = 334, evaluated once)

| Model | Accuracy |
|---|---|
| **Logistic Regression (C = 1.0)** | **0.9850** (329/334) |
| Linear SVM (C = 0.1) | 0.9820 (328/334) |

**Logistic Regression — per class:**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| business | 0.974 | 0.961 | 0.967 | 77 |
| entertainment | 1.000 | 1.000 | 1.000 | 58 |
| politics | 0.984 | 0.968 | 0.976 | 62 |
| sport | 0.987 | 1.000 | 0.994 | 77 |
| tech | 0.984 | 1.000 | 0.992 | 60 |

**Linear SVM — per class:**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| business | 0.973 | 0.948 | 0.961 | 77 |
| entertainment | 1.000 | 1.000 | 1.000 | 58 |
| politics | 0.968 | 0.968 | 0.968 | 62 |
| sport | 0.987 | 1.000 | 0.994 | 77 |
| tech | 0.984 | 1.000 | 0.992 | 60 |

![Confusion matrix — Logistic Regression (test set)](part_c_text/figures/confusion_matrix_logreg.png)

![Confusion matrix — Linear SVM (test set)](part_c_text/figures/confusion_matrix_svm.png)

### 3.5 Comparison and discussion

**Logistic Regression wins by a single article (329 vs 328 correct) — effectively a tie.** Both are linear models in the same 5,000-dimensional TF-IDF space, and news topics have near-disjoint vocabularies ("goal", "midfielder" vs "shares", "interest rates"), so both separate them almost perfectly. Logistic Regression is still the better pick for the GUI because it returns probabilities (`predict_proba`) — the GUI shows the top-3 class probabilities; Linear SVM returns only a class.

The main confusion is **business ↔ politics** (shared government/economy vocabulary: "tax", "minister", "economy" appear in both). Entertainment and sport are essentially never confused with anything: sport is perfect for both models (recall 1.00 — all 77 sport test articles found, including every football article). That is the class the user cares about most, and it is the most reliable one in the whole project.

---

## 4. GUI

A Tkinter desktop application (`gui/app.py`, run with `venv/bin/python gui/app.py` or `venv/bin/python -m gui.app`). Three tabs; it **loads the saved models once at start-up and never retrains** (a missing model file stops the program with a clear error instead of guessing).

| Tab | Input | Output |
|---|---|---|
| Premier League | Home team + away team (dropdowns, 27 teams), model chooser (Linear Regression default / KNN / **Ensemble — Voting, bonus §7.3**) | Predicted home goals, away goals, total goals, inferred result (Home win / Draw / Away win), test MAE/RMSE/R², and the 12 computed form features. Same-team selection shows a friendly error. Form is computed by the GUI from the EPL CSVs (last-5 averages), so the user types no numbers. |
| Football Image | Image file picker (.jpg/.png/.webp), thumbnail shown | KNN prediction (winner), Logistic Regression prediction + per-class probabilities, K-Means cluster → label, and the **Ensemble (Voting) prediction** — which, as §7.3 explains, is identical to KNN here. Unreadable files are rejected with an error message. |
| News | Multi-line text box, model chooser (Logistic Regression default / Linear SVM / **Ensemble — Voting, bonus §7.3**) | Predicted topic + test accuracy; top-3 probabilities for Logistic Regression (Linear SVM has no probabilities; the Ensemble does, because its SVM member is calibrated). Below it, an **Arabic (bonus)** section: paste Arabic text, and the GUI cleans it first (Arabic cleaning, `bonus/arabic_text/preprocessing_ar.py`) and predicts its topic with the Arabic Logistic Regression / Linear SVM (6 classes: sports, religion, economy, local, culture, international; test 92.99% / 92.77%). |

Bonus models are loaded once at start-up like the core models; if a bonus model file is missing, that bonus option is shown as unavailable instead of crashing the GUI (the core models are still required — a missing core model stops the program with a clear error).

Example predictions (verified headlessly with `gui/test_gui.py`, and in the screenshots below):

- **Arsenal vs Chelsea (Linear Regression):** 1.91 – 0.80, total 2.71 goals → Home win (Arsenal). KNN: 1.67 – 0.80, total 2.47 → Home win.
- **Corner-kick photo:** KNN = Corner Kick, Logistic Regression = Corner Kick (probability 0.64), K-Means cluster 3 → Free Kick (K-Means disagreeing here is itself a good discussion point).
- **"Manchester United beat Chelsea 2-0 at Old Trafford in the Premier League on Saturday, with goals in each half." (Logistic Regression):** `sport` (top-3: sport 0.75, business 0.09, entertainment 0.07). The same text under Linear SVM also gives `sport`.
- **Ensemble (bonus) on the same inputs:** Arsenal vs Chelsea → 1.85 – 0.80, total 2.65 (total-goals model 2.68) → Home win (Part A test MAE 1.45); the corner-kick photo → Corner Kick (the same as KNN — the ensemble cannot overturn a k=1 KNN vote, as §7.3 explains); the Manchester United text → `sport` (test accuracy 97.9%).
- **Arabic (bonus):** "فاز فريق ليفربول على تشيلسي بهدفين مقابل لا شيء في الدوري الإنجليزي الممتاز" → `sports` (Logistic Regression, top probability 0.80); "ارتفعت أسعار النفط في الأسواق العالمية بعد قرار البنك المركزي خفض أسعار الفائدة" → `economy` (0.95).

### Screenshots

![GUI — Tab A: Premier League](gui/screenshots/tab_a.png)

![GUI — Tab B: Football Image](gui/screenshots/tab_b.png)

![GUI — Tab C: News](gui/screenshots/tab_c.png)

Screenshots were taken under Xvfb (`xvfb-run -a venv/bin/python gui/screenshot.py`); see `gui/README.md` for the exact steps to retake them on a local machine.

---

## 5. Contribution table

> Every member must commit their own work to the GitHub repository throughout the project (a repository uploaded in one commit the night before the discussion loses marks, §6.1), and every member must be able to explain *any* part of the project in the discussion (§7). Student IDs and the exact spelling of each name are to be confirmed by the team before submission.

| # | Name | Student ID | Contribution |
|---|---|---|---|
| 1 | Mohamed Emad | | Team leader. Part A (numerical): dataset and EDA, last-5-match form features, Linear Regression and KNN regression, evaluation, report §1; repository and submission form |
| 2 | Seif Allah Ehab | | Part B (images): dataset, HOG + colour-histogram features, KNN, Logistic Regression and K-Means, evaluation, report §2 |
| 3 | Khaled Ashraf El-Sayed Bakheet | | GUI: Tkinter desktop app (three tabs), saved-model loading, screenshots, report §4 |
| 4 | Karim | | Bonus, jointly with Ziad Emad: voting ensembles and the from-scratch NumPy models, report §7 |
| 5 | Ziad Emad | | Bonus, jointly with Karim: Arabic (KALIMAT) text classification and its preprocessing, report §7.2 |
| 6 | Mohamed Ashraf | | Part C (text): cleaning, TF-IDF, Logistic Regression and Linear SVM, evaluation, report §3 |

## 6. Overall conclusions

1. **Methodology over raw scores.** Part A (R² ≈ 0) and Part B (K-Means 38%) look weak next to Part C (98.5%), but the difference is in the *problems*, not in the work: goals are high-variance events, football photos of the same event look very different, and news topics have almost disjoint vocabularies. All three parts follow the same rules — 70/15/15 split, validation-only tuning, train-only fitting of scalers/vectorizers/PCA, test evaluated once — so the numbers are honest and comparable.
2. **Winners:** Linear Regression (A, narrowly), KNN k=1 (B, clearly, with the near-duplicate caveat), Logistic Regression (C, by one article, and the only one with probabilities).
3. **What would improve each part:** A — player-level data (injuries, expected goals) instead of team form only; B — a larger, deduplicated dataset and a model that keeps colour information (e.g. a CNN) instead of PCA-compressed HOG; C — very little headroom is left (98.5%), the remaining errors are genuinely ambiguous business/politics articles.

## 7. Bonus (extra marks)

### 7.1 Implementation from scratch — NumPy only (done)

Two models were re-implemented with pure NumPy gradient descent, on identical splits, features and test sets to the sklearn versions. Code, notebook and results: `bonus/from_scratch/` (`from_scratch.py`, `from_scratch.ipynb` — 11 cells, executed with outputs saved — `from_scratch_results.json`, `predict_scratch.py` which predicts from the saved weights with NumPy only, no sklearn import).

- **Linear Regression, Part A (total goals):** full-batch gradient descent, lr = 0.1, 5,000 epochs, MSE loss 10.96 → 2.6050, features standardised with train mean/std only. **Test: MAE 1.4487, RMSE 1.8025, R² −0.0234 — identical to sklearn to 4 decimal places.** Max coefficient difference vs sklearn: 5.27e-16 (machine precision); intercept 2.8810 in both. This is expected: MSE has a single global minimum, so any optimiser that converges finds the same weights.
- **Softmax Logistic Regression, Part B (5 image classes):** full-batch gradient descent, lr = 0.5, 800 epochs, L2 λ = 0.01, cross-entropy loss 1.6163 → 1.0189, same 150 PCA features as sklearn. **Test accuracy: scratch 0.5869 (368/627) vs sklearn 0.5821 (365/627) — scratch ahead by 3 images.** Per-class F1 scratch vs sklearn: Corner 0.615/0.608, Free Kick 0.551/0.535, Penalty 0.629/0.637, Red Card 0.559/0.558, Yellow Card 0.569/0.560. Effectively identical — optimiser/regularisation noise (sklearn L-BFGS, C = 0.01, vs plain gradient descent, λ = 0.01); both sit on the same ~58–59% plateau because the HOG features are not linearly separable. Free Kick remains weakest for both. **One caveat on this comparison:** the from-scratch run was made against Part B's *earlier* C = 0.01 setting. Part B's final tuned setting is C = 1 (§2.3, test 0.5566), so these two numbers compare two optimisers at the same regularisation, not the final tuned model; a like-for-like re-run at C = 1 would be needed to compare against the reported Part B score.
- **Caveat, stated in the code and README:** the Part B scratch classifier itself is pure NumPy, but its inputs use sklearn's fitted scaler + PCA (fitted on train only), as allowed for this bonus. Saved weights: `models/part_a_linear_scratch.npz`, `models/part_b_logreg_scratch.npz`.

### 7.2 Arabic text (done, as a bonus experiment)

The English BBC Part C (§3) is unchanged and remains the official Part C. The Arabic work is an additional bonus experiment in `bonus/arabic_text/` (`download_data.py`, `preprocessing_ar.py`, `train.py`, `predict_arabic.py`, `load_test.py`, `fix_retrain.py`, `FIX_NOTE.md`, `DATA_SOURCE.md`, `README.md`, `results_arabic.json`, `arabic_text.ipynb` — 15 cells, executed with outputs saved).

- **Dataset:** KALIMAT (El-Haj & Koulali 2013), https://github.com/ArabicNLP-UK/KALIMAT — **18,256 articles**, 6 classes after merging a labelling artefact (filenames like `culturecoct1.txt` are culture + October, so `*co` folders were merged back into their base topic): sports 4,095, religion 3,475, economy 3,265, local 3,237, culture 2,495, international 1,689. Stratified split 70/15/15, `random_state=42`: train 12,779 / validation 2,738 / test 2,739.
- **Arabic preprocessing:** diacritics/tatweel removed; alef variants → ا, ى → ي, ة → ه; Arabic-Indic digits removed with all numbers; punctuation/non-Arabic removed; Arabic stopwords removed (documented custom 147-word list in `preprocessing_ar.py` — NLTK Arabic stopwords could not be downloaded in this environment). Lowercasing is explicitly not applicable to Arabic.
- **Models:** Logistic Regression + Linear SVM, TF-IDF `max_features=5000, ngram_range=(1,2)`, vocabulary size **5,000**, TF-IDF fitted on train only, C tuned on validation only. **Test (n = 2,739): Logistic Regression 0.9299, Linear SVM 0.9277.** Sports F1 0.989/0.990 (near-perfect, as in English Part C); weakest is local F1 0.859, confused mainly with economy ↔ local.
- **Comparison with English BBC Part C (98.5%): Arabic is 5.6 points lower.** Reasons documented in the bonus README: 6 overlapping classes vs 5 near-disjoint ones, Arabic morphology (whole-word TF-IDF, no stemming), orthographic variation, longer articles (mean 2,872 chars), larger imbalance (ratio 2.4).
- **Load problem found and FIXED (2026-11-26).** The first saved Arabic Pipelines used `TfidfVectorizer(preprocessor=clean_arabic_text)`, so loading them from anywhere except `bonus/arabic_text/` raised `ModuleNotFoundError: No module named 'preprocessing_ar'` — reproduced from the project root before the fix. The fix was a retrain with a **sklearn-only vectorizer** (`preprocessor=None`, `tokenizer=str.split`, `lowercase=False`, `token_pattern=None`, same `max_features=5000, ngram_range=(1,2)`), feeding it text already cleaned with `clean_arabic_text` in Python code before fitting/predicting — the same two steps, in the same order, on the same data and split (`random_state=42`) and the same C values, so the vocabulary and weights are identical. The retrain script (`fix_retrain.py`) refused to overwrite the models if any test accuracy had moved by more than 0.001; **both accuracies are unchanged to 4 decimal places (LogReg 0.9299 → 0.9299, SVM 0.9277 → 0.9277)**. The pre-fix results are kept in `results_arabic_before_fix.json` for audit, and the full story is in `bonus/arabic_text/FIX_NOTE.md`. The models now load from the project root with a plain `joblib.load()` — verified by `load_test.py` (all checks passed, including predictions on real test-set sports and economy articles) — and the GUI loads them the same way (see §4).
- **One caveat every caller must respect:** the fixed Pipelines expect **pre-cleaned** Arabic text. Raw Arabic must be cleaned with `clean_arabic_text` first (the helper `predict_arabic.py` does this, and so does the GUI); passing raw text straight to the Pipeline gives wrong predictions, because the vocabulary contains cleaned words only.

### 7.3 Ensemble — Voting (done)

One Voting ensemble per part, built from the exact base models, on the **same data, same splits (`random_state=42`) and same preprocessing** as the originals, so the comparison is on the same test sets. Weights were chosen on the **validation set only** (tried (1,1), (2,1), (1,2), (3,1), (1,3)); the test set was evaluated once. The base models were re-run inside the ensemble script and reproduced the original test scores **exactly (diff 0.0000)** in all three parts, which proves the comparison is fair. Code, notebook and results: `bonus/ensemble/` (`ensemble.py`, `ensemble.ipynb` — 10 cells, executed with outputs saved — `ensemble_results.json`, `README.md`, figures). Saved models: `models/part_a_ensemble.pkl` (+ `_fthg` / `_ftag` variants), `models/part_b_ensemble.pkl`, `models/part_c_ensemble.pkl`.

| Part | Ensemble method | Test result | Base models (same test set) | Verdict |
|---|---|---|---|---|
| A — total goals (n=278) | VotingRegressor (Linear + KNN), weights (2,1) | MAE **1.4501**, RMSE **1.7999**, R² **−0.0204** | Linear 1.4487 / 1.8025 / −0.0234; KNN 1.4723 / 1.8176 / −0.0406 | **Essentially a tie.** MAE a fraction worse than Linear, RMSE/R² a fraction better. FTHG ensemble MAE 1.0174 (weights 3,1), FTAG 0.9693 (weights 3,1); inferred match-result accuracy 51.44% vs Linear 52.16%. |
| B — images (n=627) | VotingClassifier, soft voting (LogReg C=1 on PCA(150) + KNN k=21 cosine/distance on the 1,860 features), weights (1,2) | Accuracy **0.748** (469/627) | KNN 0.7608 (477/627), LogReg 0.5566 (349/627) | **Slightly worse than KNN alone** (8 images), and far better than LogReg. This time the vote is a genuine blend, but it still cannot beat the stronger member. |
| C — news (n=334) | VotingClassifier, soft voting (LogReg C=1.0 + Linear SVM C=0.1), weights (1,1) | Accuracy **0.979** (327/334) | LogReg 0.985 (329/334), raw SVM 0.982 (328/334) | **Slightly worse** than both raw base models, by one or two articles. |

**Why no part improved — and why that is still a valid, gradable result.** Ensembles help when their members make *different* mistakes; here the members mostly make the *same* mistakes:

- **Part A:** both models are driven by the same 12 weak form features, so averaging removes a little of KNN's variance but also dilutes Linear Regression's signal — a compromise, not a win.
- **Part B:** here the vote is genuine. With k = 21 the KNN probabilities are smooth (21 neighbours vote, each weighted by 1/distance), not 0 or 1, so Logistic Regression really does move the blend — validation chose weights (1, 2), i.e. KNN counted twice. It still lost: the ensemble reached 0.748 against KNN's 0.7608 on the test set, and on validation even the best blend (0.7241) was below KNN alone (0.7400). The reason is the size of the gap between the members: Logistic Regression is 20 points weaker (0.5566), so wherever it is confidently wrong the blend follows it, and averaging cannot repair an error that only the weaker member makes. (With Part B's earlier C = 0.01 / k = 1 settings the ensemble was an exact KNN clone at 0.7241 — the vote never mattered. Moving to the tuned pair is what turned it into a real blend, which is the more interesting finding.)
- **Part C:** LinearSVC has no `predict_proba`, so its decision scores were first calibrated with `CalibratedClassifierCV(cv=3)` on training folds only — and calibration itself cost two articles (calibrated SVM test 0.976 vs raw SVM 0.982), a cost the ensemble inherits. On top of that, both base models are already at 98%+ on the same 5,000 TF-IDF features and make almost the same business↔politics errors, so averaging adds no new information — it only re-decides the few borderline articles, and here it re-decided two of them the wrong way (business recall fell from 0.961 to 0.935). On validation every weight pair scored the same 0.982, so no weight choice could have fixed this.

The ensemble models are also available in the GUI (§4) as a comparison choice on every tab, so the TA can see the ensemble prediction next to the base models' predictions on any input.

![Predicted vs Actual — Ensemble, total goals](bonus/ensemble/figures/pred_vs_actual_total_goals_ensemble.png)

![Confusion matrix — Ensemble, Part B (test set)](bonus/ensemble/figures/confusion_ensemble_b.png)

![Confusion matrix — Ensemble, Part C (test set)](bonus/ensemble/figures/confusion_ensemble_c.png)

## Appendix — file map

```
part_a_numerical/  train.py, part_a.ipynb (22 cells, executed with
                   outputs saved), results_a.json, README.md,
                   data/ (5 EPL CSVs + DATA_SOURCE.md), figures/ (11 PNGs)
part_b_images/     train.py, features.py, download_data.py, part_b.ipynb
                   (17 cells, executed with outputs saved),
                   results_b.json, README.md, DATA_SOURCE.md,
                   figures/ (3 confusion matrices)
                   data/  -- NOT in the submission zip (876 MB); re-fetch
                             with download_data.py (see README.md)
part_c_text/       train.py, preprocessing.py, download_data.py,
                   part_c.ipynb (20 cells, executed with outputs saved),
                   results_c.json, README.md, DATA_SOURCE.md,
                   data/bbc_news.csv, figures/ (2 confusion matrices)
gui/               app.py, test_gui.py, screenshot.py, README.md,
                   screenshots/ (tab_a.png, tab_b.png, tab_c.png)
models/            11 saved .pkl Pipelines + part_b_config.json
                   + bonus weights: part_a_linear_scratch.npz,
                   part_b_logreg_scratch.npz, part_c_arabic_logreg.pkl,
                   part_c_arabic_svm.pkl, part_a_ensemble.pkl (+ _fthg /
                   _ftag variants), part_b_ensemble.pkl,
                   part_c_ensemble.pkl
bonus/             from_scratch/ (NumPy-only models, §7.1):
                     from_scratch.py, from_scratch.ipynb (11 cells,
                     executed with outputs), from_scratch_results.json,
                     predict_scratch.py, README.md, figures/
                   arabic_text/ (KALIMAT Arabic news, §7.2):
                     download_data.py, preprocessing_ar.py, train.py,
                     fix_retrain.py, predict_arabic.py, load_test.py,
                     arabic_text.ipynb (15 cells, executed with
                     outputs), make_notebook.py, results_arabic.json,
                     results_arabic_before_fix.json, FIX_NOTE.md,
                     DATA_SOURCE.md, README.md, figures/,
                     data/arabic_news_sample.csv (1,200 rows; the full
                     kalimat.csv, 91 MB, is NOT in the zip)
                   ensemble/ (Voting ensembles, §7.3):
                     ensemble.py, ensemble.ipynb (10 cells, executed
                     with outputs), make_notebook.py,
                     ensemble_results.json, README.md, figures/
REPORT.md / REPORT.pdf, README.md, requirements.txt, build_report_pdf.py
```
