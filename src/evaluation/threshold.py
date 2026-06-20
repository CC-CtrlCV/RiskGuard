from __future__ import annotations

import numpy as np

from src.evaluation.metrics import binary_metrics_at_threshold


def candidate_thresholds(y_score, max_candidates: int = 1000) -> np.ndarray:
    """Return descending candidate thresholds based on observed scores."""
    scores = np.asarray(y_score, dtype=float)
    scores = scores[~np.isnan(scores)]
    if scores.size == 0:
        raise ValueError("y_score is empty.")

    unique_scores = np.unique(scores)
    if unique_scores.size > max_candidates:
        quantiles = np.linspace(0, 1, max_candidates)
        unique_scores = np.quantile(unique_scores, quantiles)
    thresholds = np.r_[np.inf, np.sort(unique_scores)[::-1], -np.inf]
    return thresholds


def evaluate_thresholds(y_true, y_score, max_candidates: int = 1000) -> list[dict[str, float]]:
    """Evaluate candidate thresholds from strictest to loosest."""
    return [
        binary_metrics_at_threshold(y_true, y_score, float(threshold))
        for threshold in candidate_thresholds(y_score, max_candidates=max_candidates)
    ]


def select_threshold_by_max_fpr(
    y_true,
    y_score,
    max_fpr: float = 0.001,
    max_candidates: int = 1000,
) -> dict[str, float]:
    """Select the threshold with the best recall under an FPR constraint."""
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1.")

    rows = evaluate_thresholds(y_true, y_score, max_candidates=max_candidates)
    feasible = [row for row in rows if row["fpr"] <= max_fpr]
    if not feasible:
        return rows[0]
    return max(
        feasible,
        key=lambda row: (row["recall"], row["precision"], row["threshold"]),
    )


def select_threshold_by_review_capacity(y_score, capacity: int) -> float:
    """Choose a threshold that sends approximately capacity rows to review."""
    if capacity <= 0:
        raise ValueError("capacity must be positive.")

    scores = np.asarray(y_score, dtype=float)
    if scores.size == 0:
        raise ValueError("y_score is empty.")
    capacity = min(capacity, scores.size)
    ordered = np.sort(scores)[::-1]
    return float(ordered[capacity - 1])


def assign_risk_tier(
    y_score,
    medium_threshold: float,
    high_threshold: float,
) -> np.ndarray:
    """Map fraud scores to Low, Medium and High risk tiers."""
    if medium_threshold > high_threshold:
        raise ValueError("medium_threshold must be <= high_threshold.")

    scores = np.asarray(y_score, dtype=float)
    return np.where(
        scores >= high_threshold,
        "High",
        np.where(scores >= medium_threshold, "Medium", "Low"),
    )


def decision_from_tier(risk_tier: str) -> str:
    """Map a risk tier to a business action."""
    decisions = {
        "Low": "Pass",
        "Medium": "Manual Review",
        "High": "Block or Step-up Verification",
    }
    if risk_tier not in decisions:
        raise ValueError(f"Unknown risk tier: {risk_tier}")
    return decisions[risk_tier]
