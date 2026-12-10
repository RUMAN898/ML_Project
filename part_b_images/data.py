import time

import numpy as np
from PIL import Image

from config import CACHE_PATH, DATA_DIR, IMAGE_EXTS
from features import FEATURE_DIM, extract_features


def find_images():
    """Walk data/<Class>/ and return (paths, labels, class_names).

    A file is kept only if it fully decodes: a few files in this dataset
    are truncated and fail while the pixels are being read.
    """
    if not DATA_DIR.exists():
        return [], np.array([]), []

    class_names = sorted(d.name for d in DATA_DIR.iterdir() if d.is_dir())
    paths = []
    labels = []
    skipped = 0

    for class_index, class_name in enumerate(class_names):
        class_dir = DATA_DIR / class_name
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(path) as img:
                    img.convert("RGB").load()
            except Exception:
                skipped += 1
                continue
            paths.append(str(path))
            labels.append(class_index)

    print(f"Found {len(class_names)} classes in {DATA_DIR}")
    for class_index, class_name in enumerate(class_names):
        print(f"  {class_name:<14} {labels.count(class_index)} images")
    print(f"Total: {len(paths)} images ({skipped} corrupt files skipped)")
    return paths, np.array(labels), class_names


def extract_all(paths):
    """Return the feature matrix for every path.

    If features_cache.npz was built from exactly this file list we reuse it,
    otherwise we extract again and overwrite the cache.
    """
    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH, allow_pickle=True)
        cached_paths = [str(p) for p in cache["paths"]]
        if cached_paths == [str(p) for p in paths]:
            print(f"Using cached features {cache['X'].shape} from "
                  f"{CACHE_PATH.name}")
            return cache["X"].astype(np.float32)

    print(f"Extracting HOG + colour features for {len(paths)} images ...")
    started = time.time()
    rows = []
    for path in paths:
        rows.append(extract_features(path))
    X = np.stack(rows).astype(np.float32)
    print(f"  done in {time.time() - started:.1f}s, X shape = {X.shape}")
    np.savez_compressed(CACHE_PATH, X=X, paths=np.array([str(p) for p in paths]))
    return X


def load_from_cache():
    """Fallback when data/ is empty: use the features already in the cache.

    This is only for machines that do not have the images yet; the labels
    are read back from the paths stored in the cache.
    """
    cache = np.load(CACHE_PATH, allow_pickle=True)
    X = cache["X"].astype(np.float32)
    paths = [str(p).replace("\\", "/") for p in cache["paths"]]

    folder_names = []
    for path in paths:
        folder = path.split("/")[-2]
        if folder not in folder_names:
            folder_names.append(folder)
    folder_names.sort()

    labels = np.array([folder_names.index(p.split("/")[-2]) for p in paths])
    print(f"WARNING: no images in {DATA_DIR} -- using cached features "
          f"{X.shape} instead.")
    print(f"         Re-download the images before trusting these numbers.")
    return X, labels, folder_names


def load_dataset():
    """Return (X, y, class_names), from the images if they are there."""
    paths, y, class_names = find_images()
    if len(paths) == 0:
        return load_from_cache()
    X = extract_all(paths)
    assert X.shape[1] == FEATURE_DIM, (X.shape, FEATURE_DIM)
    return X, y, class_names
