"""Evaluation metrics and validation-only decision-threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_f1_threshold(y_true, probabilities) -> tuple[float, float]:
    """Select the F1-maximizing threshold using validation predictions only."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.size == 0 or p.size != y.size or set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires aligned validation labels for both classes.")
    precision, recall, thresholds = precision_recall_curve(y, p)
    if thresholds.size == 0:
        raise ValueError("Threshold selection found no validation score thresholds.")
    precision = precision[:-1]
    recall = recall[:-1]
    scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (scores[index], precision[index], thresholds[index]),
    )
    return float(thresholds[best_index]), float(scores[best_index])


def select_precision_threshold(
    y_true,
    probabilities,
    *,
    minimum_recall: float = 0.01,
) -> tuple[float, float, float]:
    """Choose the validation threshold with highest precision at a recall floor."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if not 0 <= minimum_recall <= 1:
        raise ValueError("minimum_recall must be between 0 and 1.")
    if y.size == 0 or p.size != y.size or set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires aligned validation labels for both classes.")
    precision, recall, thresholds = precision_recall_curve(y, p)
    if thresholds.size == 0:
        raise ValueError("Threshold selection found no validation score thresholds.")
    precision = precision[:-1]
    recall = recall[:-1]
    eligible = np.flatnonzero(recall >= minimum_recall)
    if eligible.size == 0:
        eligible = np.arange(len(thresholds))
    best_index = eligible[
        np.lexsort(
            (
                -thresholds[eligible],
                -recall[eligible],
                -precision[eligible],
            )
        )[0]
    ]
    return (
        float(thresholds[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
    )


def select_balanced_accuracy_threshold(y_true, probabilities) -> tuple[float, float]:
    """Select the threshold that maximizes balanced accuracy on validation data."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.size == 0 or p.size != y.size or set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Threshold selection requires aligned validation labels for both classes."
        )
    positive_count = int(y.sum())
    negative_count = int(y.size - positive_count)
    order = np.argsort(p, kind="stable")[::-1]
    sorted_probabilities = p[order]
    sorted_labels = y[order]
    true_positives = np.cumsum(sorted_labels)
    predicted_positive = np.arange(1, y.size + 1)
    false_positives = predicted_positive - true_positives
    true_negative = negative_count - false_positives
    sensitivity = true_positives / positive_count
    specificity = true_negative / negative_count
    balanced_scores = (sensitivity + specificity) / 2.0

    distinct = np.r_[0, np.flatnonzero(sorted_probabilities[:-1] != sorted_probabilities[1:]) + 1]
    candidates = sorted_probabilities[distinct]
    candidates_scores = balanced_scores[distinct]
    best_index = int(np.argmax(candidates_scores))
    return float(candidates[best_index]), float(candidates_scores[best_index])


def calculate_metrics(y_true, probabilities, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y, p))
    prevalence = float(y.mean())
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "matthews_correlation": float(matthews_corrcoef(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "pr_auc": pr_auc,
        "fraud_prevalence_baseline_pr_auc": prevalence,
        "pr_auc_lift_over_prevalence": float(pr_auc / prevalence) if prevalence else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
