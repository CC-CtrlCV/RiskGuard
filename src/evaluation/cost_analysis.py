from __future__ import annotations

from src.evaluation.metrics import binary_metrics_at_threshold
from src.evaluation.threshold import evaluate_thresholds


def cost_at_threshold(
    y_true,
    y_score,
    threshold: float,
    fraud_loss: float,
    review_cost: float,
    false_block_cost: float = 0.0,
) -> dict[str, float]:
    """Estimate business cost at a threshold."""
    metrics = binary_metrics_at_threshold(y_true, y_score, threshold)
    cost = (
        metrics["fn"] * fraud_loss
        + metrics["tp"] * review_cost
        + metrics["fp"] * (review_cost + false_block_cost)
    )
    return {**metrics, "cost": float(cost)}


def select_min_cost_threshold(
    y_true,
    y_score,
    fraud_loss: float,
    review_cost: float,
    false_block_cost: float = 0.0,
) -> dict[str, float]:
    """Select the threshold with minimum estimated business cost."""
    rows = evaluate_thresholds(y_true, y_score)
    cost_rows = [
        cost_at_threshold(
            y_true,
            y_score,
            row["threshold"],
            fraud_loss=fraud_loss,
            review_cost=review_cost,
            false_block_cost=false_block_cost,
        )
        for row in rows
    ]
    return min(cost_rows, key=lambda row: (row["cost"], -row["recall"], row["fpr"]))
