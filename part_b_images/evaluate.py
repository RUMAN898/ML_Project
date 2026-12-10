import matplotlib
matplotlib.use("Agg")          # save the figures, never open a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)


def accuracy(y_true, y_pred):
    return round(float(accuracy_score(y_true, y_pred)), 4)


def per_class(y_true, y_pred, class_labels):
    report = classification_report(y_true, y_pred, target_names=class_labels,
                                   output_dict=True, zero_division=0)
    result = {}
    for label in class_labels:
        result[label] = {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1-score": round(report[label]["f1-score"], 4),
            "support": report[label]["support"],
        }
    return result


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def save_confusion_png(matrix, class_labels, title, out_path):
    """Draw the confusion matrix and save it as a PNG."""
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    positions = range(len(class_labels))
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(class_labels, rotation=30, ha="right")
    ax.set_yticklabels(class_labels)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            colour = "white" if matrix[row, col] > matrix.max() / 2 else "black"
            ax.text(col, row, str(matrix[row, col]),
                    ha="center", va="center", color=colour)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


def print_report(name, y_true, y_pred, class_labels):
    print(f"\n{name}: test accuracy = {accuracy(y_true, y_pred):.4f}")
    print(classification_report(y_true, y_pred, target_names=class_labels,
                                zero_division=0))
