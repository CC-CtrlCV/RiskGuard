import numpy as np

from src.evaluation.metrics import (
    average_precision,
    binary_metrics_at_threshold,
    precision_recall_at_k,
)


def test_binary_metrics_at_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.8, 0.7, 0.9])

    metrics = binary_metrics_at_threshold(y_true, y_score, threshold=0.75)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["fpr"] == 0.5


def test_precision_recall_at_k():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.8, 0.7, 0.9])

    metrics = precision_recall_at_k(y_true, y_score, k=2)

    assert metrics["tp_at_k"] == 1
    assert metrics["precision_at_k"] == 0.5
    assert metrics["recall_at_k"] == 0.5


def test_average_precision_perfect_ranking():
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.2, 0.1])

    assert average_precision(y_true, y_score) == 1.0
