# Part B — Image Classification: Football Event Images

Classify a football-match photo as **Corner Kick, Free Kick, Penalty
Kick, Red Card or Yellow Card**.

## Dataset

**Soccer Event Classification Image Data CNN and LLM** (Kaggle):
https://www.kaggle.com/datasets/rishintiw/soccer-event-classification-image-data-cnn-and-llm

5 classes, 4,180 usable images (4,183 downloaded; 3 truncated
`Free_Kick` files could not be decoded and were skipped):

| Class | Images |
|---|---|
| Corner Kick | 879 |
| Free Kick | 748 |
| Penalty Kick | 926 |
| Red Card | 724 |
| Yellow Card | 903 |

Original sizes vary (width 50–6658 px, height 50–3780 px); all images
are resized to **64×64**. Full details: [`DATA_SOURCE.md`](DATA_SOURCE.md).

## Files

| File | What it is |
|---|---|
| `download_data.py` | Downloads the Kaggle zip (no login needed) and extracts the 5 classes into `data/` |
| `features.py` | Shared preprocessing + features: resize 64×64, normalise to [0,1], HOG (1764) + RGB colour histogram (96) = **1860** features |
| `train.py` | Full pipeline: split → tune → train → evaluate → save models + `results_b.json` |
| `part_b.ipynb` | Same pipeline as an executed, commented notebook |
| `make_notebook.py` | Generates `part_b.ipynb` (so notebook and script can never disagree) |
| `DATA_SOURCE.md` | Dataset source, counts, sizes, and the Free Kick / Foul note |
| `results_b.json` | Test metrics for all three models |
| `figures/` | Confusion-matrix PNGs (one per model) |
| `data/` | Raw class folders (NOT pre-split — the split happens in code) |
| `features_cache.npz` | Cached 1860-dim features (rebuilt automatically if the file list changes) |

## Method

- **Split:** stratified 70% train (2,926) / 15% validation (627) / 15% test (627), `random_state=42`.
- **Features:** HOG + colour histogram = 1860 → `StandardScaler` + PCA (150 components), **fitted on the training set only**.
- **Tuning (validation set only):** Logistic Regression C ∈ {0.01, 0.1, 1, 10} → best **C = 0.01**; KNN k ∈ {1, 3, 5, 7, 11, 15, 21} → best **k = 1**.
- **K-Means:** k = 5, fitted on train features **without labels**; each cluster mapped to its most frequent train label; Silhouette reported on test.

## Results (test set, n = 627)

| Model | Accuracy | Notes |
|---|---|---|
| **KNN (k = 1)** | **0.7241** | Best per-class F1: Corner Kick 0.80; weakest: Free Kick 0.62 |
| Logistic Regression (C = 0.01) | 0.5821 | Per-class F1 0.53–0.64; weakest: Free Kick 0.53 |
| K-Means (k = 5) | 0.3796 | Silhouette (test) **0.0328** — clusters overlap almost completely |

**Why KNN won:** event photos are not linearly separable in HOG space
(same event, many camera angles), so one linear boundary per class
underfits; KNN's local "most similar training photo" rule fits the
patchy structure better. Best k = 1 also hints at near-duplicate frames
in the dataset — see the Discussion in the notebook. K-Means is weakest
as expected: it never sees labels while training (unsupervised) and
only groups images that *look* alike.

## Reproduce

```bash
# from inside part_b_images/ (use the project venv: ../venv/bin/python)
python download_data.py   # downloads ~1.3 GB, extracts 5 classes to data/
python train.py           # trains, evaluates, saves models + results_b.json
```

Models are saved as scikit-learn Pipelines (scaler + PCA + classifier)
to `../models/part_b_logreg.pkl`, `part_b_knn.pkl`, `part_b_kmeans.pkl`
(+ `part_b_config.json` with class names and the K-Means
cluster→label mapping). The GUI loads them with `joblib.load` and calls
`.predict()` on the 1860-dim vector from `features.extract_features(path)`
— no retraining inside the GUI. For K-Means, map the predicted cluster
index through `part_b_config.json`'s `kmeans_cluster_to_label`.

## Requirements

See `../requirements.txt`. Main packages: scikit-learn, scikit-image,
Pillow, numpy, matplotlib, joblib.
