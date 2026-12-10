import numpy as np
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TEST_SIZE, VAL_SIZE


def split_train_val_test(X, y):
    """Return X_train, X_val, X_test, y_train, y_val, y_test."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    # VAL_SIZE is a share of ALL images, so inside the remaining
    # (1 - TEST_SIZE) part it becomes VAL_SIZE / (1 - TEST_SIZE).
    val_share_of_rest = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_share_of_rest,
        random_state=RANDOM_STATE, stratify=y_train_val)

    print(f"Split: train {len(y_train)} / val {len(y_val)} / test {len(y_test)}")
    print(f"  train per class: {np.bincount(y_train).tolist()}")
    print(f"  val   per class: {np.bincount(y_val).tolist()}")
    print(f"  test  per class: {np.bincount(y_test).tolist()}")
    return X_train, X_val, X_test, y_train, y_val, y_test
