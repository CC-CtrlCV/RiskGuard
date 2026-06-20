import numpy as np

from src.evaluation.threshold import (
    assign_risk_tier,
    decision_from_tier,
    select_threshold_by_max_fpr,
    select_threshold_by_review_capacity,
)


def test_select_threshold_by_review_capacity():
    scores = np.array([0.1, 0.4, 0.9, 0.7])

    assert select_threshold_by_review_capacity(scores, capacity=2) == 0.7


def test_select_threshold_by_max_fpr_respects_constraint():
    y_true = np.array([0, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.8, 0.7])

    selected = select_threshold_by_max_fpr(y_true, y_score, max_fpr=0.0)

    assert selected["fpr"] == 0.0
    assert selected["recall"] == 1.0


def test_assign_risk_tier_and_decision():
    scores = np.array([0.2, 0.6, 0.95])

    tiers = assign_risk_tier(scores, medium_threshold=0.5, high_threshold=0.9)

    assert tiers.tolist() == ["Low", "Medium", "High"]
    assert decision_from_tier("Medium") == "Manual Review"
