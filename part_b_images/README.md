# Part B — Image classification (football events)

Five classes: **Corner Kick, Free Kick, Penalty Kick, Red Card, Yellow Card**.

## The files (one job each)

| File | What it does |
|---|---|
| `config.py` | Every setting in one place: paths, split sizes, image size, the C and k grids, cosine metric, seed |
| `features.py` | One image -> 1860 numbers: HOG (1764) + RGB colour histogram (96). Unchanged |
| `data.py` | Finds the images in `data/<Class>/`, skips corrupt files, builds/loads `features_cache.npz` |
| `split.py` | The stratified 70 / 15 / 15 split |
| `models.py` | Builds the three models as Pipelines (scaler/PCA fitted on train only) |
| `evaluate.py` | Accuracy, per-class precision/recall/F1, confusion-matrix PNG |
| `train.py` | Runs everything: load -> split -> tune on validation -> fit -> evaluate once on test -> save models + `results_b.json` |
| `predict.py` | Predict one new image with the saved models |

## Run it

```bash
python download_data.py     # once, puts the images in data/
python train.py             # trains, evaluates, saves models + results_b.json
python predict.py photo.jpg # optional: classify a single photo
```

## What is different from the old version

1. **KNN no longer uses PCA.** The 150 PCA components were throwing away the
   fine detail that nearest-neighbour matching needs. KNN now works on the
   full 1860 features.
2. **KNN uses cosine distance with distance weights** instead of euclidean
   distance with equal weights: a very close neighbour counts more than a
   distant one.
3. **The k grid was widened** to `[1, 3, 5, 7, 9, 11, 15, 21]`. On the full
   4,180-image dataset the validation set picks `k = 21` (validation 0.7400),
   and KNN scores **0.7608** on the test set.
4. Logistic Regression and K-Means keep `StandardScaler + PCA(150)`, which is
   what their validation scores preferred.

Nothing leaks: the scaler, the PCA and the vectoriser are always fitted on the
training set only, the hyperparameters are chosen on the validation set only,
and the test set is scored exactly once, at the end.
