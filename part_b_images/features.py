from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import hog

IMAGE_SIZE = (64, 64)          # (width, height) every image is resized to
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HIST_BINS_PER_CHANNEL = 32

# HOG dimension for a 64x64 image: blocks per side = 8 - 2 + 1 = 7
#   7 * 7 blocks * (2*2 cells) * 9 orientations = 1764
HOG_DIM = 7 * 7 * 2 * 2 * HOG_ORIENTATIONS          # 1764
HIST_DIM = 3 * HIST_BINS_PER_CHANNEL               # 96
FEATURE_DIM = HOG_DIM + HIST_DIM                   # 1860


def load_image(path) -> np.ndarray:
    """Load an image file, convert to RGB, resize to 64x64, return a
    float32 array of shape (64, 64, 3) with pixel values in [0, 1]."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def extract_features_from_array(img: np.ndarray) -> np.ndarray:
    """HOG + colour histogram for one already loaded (64, 64, 3) image
    in [0, 1]. Returns a float32 vector of length FEATURE_DIM (1860)."""
    # --- HOG on the greyscale version -----------------------------------
    grey = img.mean(axis=2)  # simple RGB -> grey (keeps code dependency-free)
    hog_vec = hog(
        grey,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    # --- Colour histogram (32 bins per channel, each normalised) --------
    hist_parts = []
    for ch in range(3):
        h, _ = np.histogram(img[:, :, ch], bins=HIST_BINS_PER_CHANNEL,
                            range=(0.0, 1.0))
        hist_parts.append(h.astype(np.float32) / h.sum())
    hist_vec = np.concatenate(hist_parts)
    return np.concatenate([hog_vec.astype(np.float32), hist_vec]).astype(np.float32)


def extract_features(path) -> np.ndarray:
    """Load one image file and return its 1860-dim feature vector."""
    return extract_features_from_array(load_image(path))
