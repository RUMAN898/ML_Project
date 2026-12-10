# Machine Learning Project: Part B

**Image classification: football events**

This experiment classifies still images into five football event categories. It compares two supervised classifiers (K-Nearest Neighbours and Logistic Regression) with an unsupervised K-Means baseline. The final evaluation uses 627 held-out images from a dataset of 4,180 usable images. KNN had the highest test accuracy at **0.7608**.

## 1. Dataset

- **Source:** [Soccer Event Classification Image Data CNN and LLM](https://www.kaggle.com/datasets/rishintiw/soccer-event-classification-image-data-cnn-and-llm) (Kaggle), downloaded with `download_data.py` (public Kaggle endpoint, about 1.28 GB). The submission does not bundle the ZIP archive. Run `download_data.py` to retrieve it. See `DATA_SOURCE.md` for details.
- **Classes (five of the dataset's seven; `substitute` and `tackle` were excluded):**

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
- **Free Kick and the project brief:** The brief referred to a "Foul" class. This project uses **Free Kick**, which shows the restart rather than the foul itself. The dataset's `tackle` class was not relabelled: not all tackles are fouls. `train.py` discovers the classes from the folders in `data/`.

## 2. Preprocessing and feature extraction

1. Load with PIL, convert to RGB, **resize every image to one fixed size: 64×64 px**, normalise pixel values to [0, 1].
2. Feature extraction (`features.py`), concatenated per image:
   - **HOG** (Histogram of Oriented Gradients) on the greyscale image: 9 orientations, 8×8 pixels per cell, 2×2 cells per block → 7×7 blocks × 4 cells × 9 = **1,764 features**. HOG describes edges and shapes, such as players, a raised arm or a corner flag, without comparing raw pixel values directly.
   - **RGB colour histogram**: 32 bins per channel → **96 features** (captures colour information HOG does not, such as the red or yellow of a card and the green of the pitch).
   - Raw feature dimension: **1,860**.
3. `StandardScaler` fitted on the **training set only**. **PCA (150 components)** is fitted on the training set and applied for Logistic Regression and K-Means. **KNN is trained on all 1,860 features, without PCA**, retaining details a 150-component projection may discard. The notebook is explicit about which model sees which matrix (`X_train` vs `X_train_pca`).

## 3. Models and hyperparameters

| Model | Hyperparameter tuned | Values tried (validation only) | Final value |
|---|---|---|---|
| Logistic Regression | `C` (inverse regularisation) | 0.01, 0.1, 1, 10 | **C = 1** (val. accuracy 0.5566) |
| KNN Classifier | `k` (neighbours) | 1, 3, 5, 7, 9, 11, 15, 21 | **k = 21** (val. accuracy 0.7400) |
| K-Means (unsupervised) | `k` = number of clusters | Not tuned (5 = number of classes) | k = 5, `n_init=10` |

Two settings behind the KNN row, both in `models.py`:

- **Metric: cosine distance, not Euclidean.** Cosine distance compares the angles between the scaled HOG and RGB feature vectors instead of the straight-line distances between them.
- **`weights="distance"`**: the vote is weighted by inverse distance for nonzero distances, so closer training images have more influence.

Hyperparameters were chosen on the **validation** split only, and the test split was evaluated once. The full validation grid, for reference: LogReg C = 0.01 → 0.5550, 0.1 → 0.5534, 1 → 0.5566, 10 → 0.5566; KNN k = 1 → 0.7352, 3 → 0.7273, 5 → 0.7097, 7 → 0.7161, 9 → 0.7337, 11 → 0.7384, 15 → 0.7289, 21 → 0.7400.

K-Means is **unsupervised**: it is fitted on the training features *without* labels, only grouping images that look alike. Each cluster is then mapped to the most frequent true label inside it (using training labels only), and a test image is labelled by its cluster's label.

## 4. Results on the test set (n = 627, evaluated once)

| Model | Accuracy |
|---|---|
| **KNN Classifier (k = 21, cosine, distance weights)** | **0.7608** |
| Logistic Regression (C = 1) | 0.5566 |
| K-Means (k = 5) | 0.4083 |

### KNN

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.79 | 0.78 | 0.78 | 132 |
| Free Kick | 0.77 | 0.60 | 0.67 | 112 |
| Penalty Kick | 0.73 | 0.89 | 0.80 | 139 |
| Red Card | 0.78 | 0.70 | 0.73 | 109 |
| Yellow Card | 0.76 | 0.79 | 0.78 | 135 |
| **Macro average** | **0.76** | **0.75** | **0.75** | 627 |

![Confusion matrix: KNN (test set, n = 627)](figures/confusion_knn.png)

### Logistic Regression

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.58 | 0.58 | 0.58 | 132 |
| Free Kick | 0.50 | 0.50 | 0.50 | 112 |
| Penalty Kick | 0.60 | 0.63 | 0.61 | 139 |
| Red Card | 0.50 | 0.47 | 0.48 | 109 |
| Yellow Card | 0.58 | 0.58 | 0.58 | 135 |
| **Macro average** | **0.55** | **0.55** | **0.55** | 627 |

![Confusion matrix: Logistic Regression (test set, n = 627)](figures/confusion_logistic_regression.png)

### K-Means (after cluster-to-label mapping)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Corner Kick | 0.00 | 0.00 | 0.00 | 132 |
| Free Kick | 0.33 | 0.54 | 0.41 | 112 |
| Penalty Kick | 0.40 | 0.71 | 0.51 | 139 |
| Red Card | 0.51 | 0.32 | 0.39 | 109 |
| Yellow Card | 0.48 | 0.47 | 0.47 | 135 |
| **Macro average** | **0.34** | **0.41** | **0.36** | 627 |

Cluster → label mapping (cluster: size → label): 0: 344 → Penalty Kick, 1: 794 → Penalty Kick, 2: 858 → Free Kick, 3: 616 → Yellow Card, 4: 314 → Red Card. **Two of the five clusters map to the same class and no cluster maps to Corner Kick**, which is why Corner Kick's recall is exactly 0.00.

The per-class metrics are the values printed by `train.py`. Full-precision results are saved in `results_b.json` and recorded in `part_b.ipynb`.

![Confusion matrix: K-Means (test set, n = 627)](figures/confusion_kmeans.png)

## 5. Comparison and discussion

**KNN performed best.** Camera angle, distance and framing can change how the same event looks. KNN classifies images from local groups of similar training examples rather than using a single linear decision function.

Two choices define the final KNN model:

1. **Keep all 1,860 features.** Nearest-neighbour classification depends on local similarities, and reducing the feature vector to 150 principal components can discard details useful for finding similar images. Logistic Regression and K-Means retain PCA.
2. **Use cosine distance and distance-weighted voting.** Instead of taking an unweighted vote among neighbours found by Euclidean distance, the model gives more influence to training images that are closer by cosine distance. With this setup, validation selected `k = 21` (0.7400), rather than the smallest tested `k`.

Validation accuracy stayed in a fairly narrow range: 0.7352 at `k = 1`, 0.7097 at `k = 5` and 0.7400 at `k = 21`. The model performs best when it can draw on more than one neighbour, so it does not depend on a single nearest image for every prediction. Distance weighting can still give very close examples considerable influence, so this does not rule out an effect from near-duplicate frames.

**Logistic Regression provided a linear baseline.** Its test accuracy was 0.5566, above a uniform five-way guessing baseline of 0.20 but below KNN. A linear decision rule on the PCA-reduced features may have difficulty separating events that look similar or vary widely across camera angles.

**K-Means had the lowest test accuracy (0.4083).** It groups images by feature similarity without access to event labels during fitting. Two clusters mapped to Penalty Kick and none mapped to Corner Kick, so the model made no Corner Kick predictions and its precision and recall for that class were both 0.00.

**Class-level errors.** Free Kick was the hardest class for KNN (F1-score 0.67, recall 0.60). Free kicks can look like corners or penalties when the ball, players and kicker are visible but their location on the pitch is not. Penalty Kick had the highest KNN recall (0.89). The two card classes were harder for Logistic Regression: Red Card and Yellow Card had F1-scores of 0.48 and 0.58, compared with 0.73 and 0.78 for KNN. Keeping the full colour histogram may help explain the difference, but the experiment did not isolate that effect.

**Limitations.** Resizing to 64×64 can remove details that distinguish events. The stratified image split does not keep all frames from the same match together, so similar broadcast frames may appear in both training and test data and inflate the score, especially for a neighbour-based model. A match-level split would test generalisation more directly. The results apply to the five selected classes and do not measure performance on fouls as a separate category.

## Bonus: voting ensemble on Part B

A soft-voting ensemble combined Logistic Regression and KNN with weights of (1, 2), selected on the validation set. It reached **0.748** test accuracy, compared with **0.7608** for KNN alone on the same test set. The ensemble did not improve on KNN, which remains the best-performing model for Part B.
