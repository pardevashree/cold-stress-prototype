import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# Calculate classification metrics and confusion matrix counts.
def calculate_metrics(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    # Calculate probability-based metrics when available.
    if y_prob is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["average_precision"] = float(average_precision_score(y_true, y_prob))

    return metrics


# Baseline 1: Always predict the majority class.
def majority_baseline(X, cfg):
    majority_class = cfg["baselines"]["majority_class"]
    return np.full(len(X), majority_class, dtype=int)


# Baseline 2: Predict cold using ankle skin temperature.
def temperature_baseline(X, cfg):
    column = cfg["baselines"]["ankle_column"]
    threshold = cfg["baselines"]["ankle_threshold"]

    return (X[column] < threshold).astype(int).to_numpy()
