import pandas as pd

from src.reports.build_model_report import best_experiment, fmt, pct, top_reasons


def test_best_experiment_uses_pr_auc_then_low_fpr_recall():
    summary = pd.DataFrame(
        [
            {"experiment": "a", "average_precision": 0.8, "recall_at_max_fpr": 0.9, "precision_at_k": 0.1},
            {"experiment": "b", "average_precision": 0.9, "recall_at_max_fpr": 0.1, "precision_at_k": 0.1},
        ]
    )

    assert best_experiment(summary)["experiment"] == "b"


def test_format_helpers():
    assert fmt(0.12345) == "0.1235"
    assert pct(0.01234) == "1.2340%"


def test_top_reasons_returns_first_transaction_reasons():
    reason_codes = pd.DataFrame(
        [
            {"transaction_rank": 2, "reason_rank": 1, "reason": "second"},
            {"transaction_rank": 1, "reason_rank": 2, "reason": "b"},
            {"transaction_rank": 1, "reason_rank": 1, "reason": "a"},
        ]
    )

    assert top_reasons(reason_codes) == ["a", "b"]
