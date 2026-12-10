import json
import sys

import joblib
import numpy as np

from config import MODELS_DIR
from features import extract_features


def main():
    if len(sys.argv) < 2:
        print("usage: python predict.py <image path>")
        return

    image_path = sys.argv[1]
    features = extract_features(image_path).reshape(1, -1)

    with open(MODELS_DIR / "part_b_config.json") as file:
        config = json.load(file)
    class_labels = config["classes"]

    for model_name in ("logreg", "knn"):
        model = joblib.load(MODELS_DIR / f"part_b_{model_name}.pkl")
        predicted = int(model.predict(features)[0])
        print(f"{model_name:>6}: {class_labels[predicted]}")

    kmeans = joblib.load(MODELS_DIR / "part_b_kmeans.pkl")
    cluster = int(kmeans.predict(features)[0])
    label = config["kmeans_cluster_to_label"][str(cluster)]
    print(f"{'kmeans':>6}: {label} (cluster {cluster})")


if __name__ == "__main__":
    main()
