# Part B — Data Source

## Dataset

**Name:** Soccer Event Classification Image Data CNN and LLM

**Source (Kaggle):** https://www.kaggle.com/datasets/rishintiw/soccer-event-classification-image-data-cnn-and-llm

**Download:** `python download_data.py` — downloads the public Kaggle zip
(~1.28 GB) from the Kaggle API endpoint
`https://www.kaggle.com/api/v1/datasets/download/rishintiw/soccer-event-classification-image-data-cnn-and-llm`
(verified 2026-11-26: no Kaggle account / login needed for this public
dataset) and extracts only the 5 classes used below. The zip itself is
deleted after extraction; re-run the script to fetch it again.

**What the full dataset contains:** 7 folders, 6,193 images (plus 2 demo
`.png` files) — Corner_Kick (879), Free_Kick (751), Penalty_kick (926),
Red_Card (724), Yellow_Card (903), substitute (1004), tackle (1006).

## Classes used (5 of the 7)

The guidelines ask for 3–5 classes with ≥100 images each, roughly
balanced. We keep these 5 and drop `substitute` and `tackle`.

| Folder | Label used | Images | Original size (W × H, px) | Formats |
|---|---|---|---|---|
| `Corner_Kick` | Corner Kick | 879 | width 50–5030 (median 800), height 50–3695 (median 563) | mostly JPEG, 29 PNG, 21 WEBP, 2 GIF |
| `Free_Kick` | Free Kick | 751 | width 92–5568 (median 1198), height 92–3712 (median 717) | mostly JPEG, 13 PNG, 13 WEBP, 6 GIF |
| `Penalty_kick` | Penalty Kick | 926 | width 92–6658 (median 1024), height 64–3745 (median 630) | mostly JPEG, 57 PNG, 10 WEBP, 15 GIF |
| `Red_Card` | Red Card | 724 | width 92–5251 (median 800), height 92–3056 (median 699) | mostly JPEG, 23 PNG, 16 WEBP, 1 JPEG2000 |
| `Yellow_Card` | Yellow Card | 903 | width 183–5229 (median 800), height 159–3780 (median 600) | mostly JPEG, 37 PNG, 51 WEBP |
| **Total** | | **4,183** | **overall: width 50–6658, height 50–3780** | mostly JPEG |

Largest / smallest class = 926 / 724 ≈ 1.28, so the classes are roughly
balanced. **Usable total is 4,180, not 4,183:** 3 files in `Free_Kick`
(`Image_116.jpg`, `Image_66.jpg`, `sddefault (3).jpg`) are truncated
and cannot be decoded, so `train.py` skips them (and reports the skip).
Usable counts: Corner Kick 879, Free Kick 748, Penalty Kick 926,
Red Card 724, Yellow Card 903.

**Resized size (all images):** 64 × 64 px, RGB, pixel values normalised
to [0, 1] — see `features.py`.

## The "Foul" class — read this before the discussion

The original brief mentioned Foul / Corner / Penalty / Yellow Card /
Red Card. **There is no "Foul" folder in this dataset, and the user
confirmed that Free Kick is the class he meant all along** — so the
five classes used here (Corner Kick, Free Kick, Penalty Kick, Red Card,
Yellow Card) are the intended ones, and no Foul class is added.
A free kick is in any case the restart the referee awards *after* a
foul, so a free-kick photo is what a foul looks like on the pitch a
moment later.

We deliberately did **not** relabel the dataset's `tackle` folder as
"Foul": most tackles are legal, so those labels would be wrong.

**Adding a new class later:** put the photos in a new folder, e.g.
`data/Foul/`, as `.jpg` / `.png` files. The training code discovers
classes from the folder names, so no code change is needed — re-run
`train.py` and the new class is picked up automatically (update the
`DISPLAY` dict in `train.py` only if you want a prettier label than
the folder name).

## Split (stratified, random_state=42)

70% train / 15% validation / 15% test — exact counts from `results_b.json`:
train **2,926** / val **627** / test **627** (of the 4,180 usable images).
The split is done in code (stratified, `random_state=42`); the folders
under `data/` are NOT pre-split.

## Features

HOG (1,764) + RGB colour histogram, 32 bins/channel (96) = **1,860**
features per image → StandardScaler + PCA → **150** features for the
classifiers. Scaler and PCA are fitted on the training set only.
See `features.py` and `train.py` for the exact parameters.
