from pathlib import Path

# --- where things live -----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"                 # one folder per class
CACHE_PATH = BASE_DIR / "features_cache.npz" # cached 1860-dim features
FIG_DIR = BASE_DIR / "figures"               # confusion-matrix PNGs
MODELS_DIR = BASE_DIR.parent / "models"      # saved models for the GUI
RESULTS_PATH = BASE_DIR / "results_b.json"   # all numbers, one file

# --- reproducibility -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.15        # 15% of all images
VAL_SIZE = 0.15         # 15% of all images

# --- images ----------------------------------------------------------------
IMAGE_SIZE = (64, 64)   # every image is resized to this (width, height)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".jfif",
              ".tif", ".tiff"}

# Folder name on disk -> name shown in the report / plots / GUI.
DISPLAY = {
    "Corner_Kick": "Corner Kick",
    "Free_Kick": "Free Kick",
    "Penalty_kick": "Penalty Kick",
    "Red_Card": "Red Card",
    "Yellow_Card": "Yellow Card",
}

# --- models ----------------------------------------------------------------
PCA_COMPONENTS = 150
LOGREG_C_VALUES = [0.01, 0.1, 1, 10]
KNN_K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
KNN_METRIC = "cosine"       # cosine distance works much better than euclidean here
KNN_WEIGHTS = "distance"    # a very close neighbour counts more than a far one
KMEANS_CLUSTERS = 5
