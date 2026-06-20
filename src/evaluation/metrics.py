from __future__ import annotations

import numpy as np


def _as_numpy(values) -> np.ndarray:
    return np.asarray(values)


def confusion_counts(y_true, y_score, threshold: float) -> dict[str, int]:
    """Return TP, FP, TN, FN at a score threshold."""
    y_true_arr = _as_numpy(y_true).astype(int)
    y_pred = (_as_numpy(y_score) >= threshold).astype(int)

    tp = int(((y_true_arr == 1) & (y_pred == 1)).sum())
    fp = int(((y_true_arr == 0) & (y_pred == 1)).sum())
    tn = int(((y_true_arr == 0) & (y_pred == 0)).sum())
    fn = int(((y_true_arr == 1) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def binary_metrics_at_threshold(y_true, y_score, threshold: float) -> dict[str, float]:
    """Compute precision, recall and false-positive rate at a threshold."""
    counts = confusion_counts(y_true, y_score, threshold)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        **counts,
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "specificity": float(specificity),
    }


def average_precision(y_true, y_score) -> float:
    """Compute Average Precision without requiring scikit-learn at import time."""
    y_true_arr = _as_numpy(y_true).astype(int)
    y_score_arr = _as_numpy(y_score).astype(float)
    positives = int(y_true_arr.sum())
    if positives == 0:
        return 0.0

    order = np.argsort(-y_score_arr, kind="mergesort")
    y_sorted = y_true_arr[order]
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(len(y_sorted)) + 1)
    recall = tp / positives
    recall_delta = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_delta * precision))


def precision_recall_at_k(y_true, y_score, k: int) -> dict[str, float]:
    """Evaluate a manual-review queue with capacity k."""
    if k <= 0:
        raise ValueError("k must be positive.")

    y_true_arr = _as_numpy(y_true).astype(int)
    y_score_arr = _as_numpy(y_score).astype(float)
    k = min(k, len(y_true_arr))
    order = np.argsort(-y_score_arr, kind="mergesort")[:k]
    selected = y_true_arr[order]

    tp = int(selected.sum())
    precision = tp / k if k else 0.0
    recall = tp / y_true_arr.sum() if y_true_arr.sum() else 0.0
    return {
        "k": int(k),
        "tp_at_k": tp,
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
    }


def recall_at_max_fpr(y_true, y_score, max_fpr: float) -> dict[str, float]:
    """Find the highest recall achievable under a maximum FPR constraint."""
    from src.evaluation.threshold import select_threshold_by_max_fpr

    return select_threshold_by_max_fpr(y_true, y_score, max_fpr=max_fpr)


def summarize_scores(
    y_true,
    y_score,
    threshold: float,
    review_capacity: int,
    max_fpr: float,
) -> dict[str, float]:
    """Create the compact metric block used by training and reports."""
    base = binary_metrics_at_threshold(y_true, y_score, threshold)
    top_k = precision_recall_at_k(y_true, y_score, review_capacity)
    low_fpr = recall_at_max_fpr(y_true, y_score, max_fpr=max_fpr)
    return {
        "average_precision": average_precision(y_true, y_score),
        **base,
        **top_k,
        "low_fpr_threshold": low_fpr["threshold"],
        "recall_at_max_fpr": low_fpr["recall"],
        "fpr_at_max_fpr": low_fpr["fpr"],
    }
