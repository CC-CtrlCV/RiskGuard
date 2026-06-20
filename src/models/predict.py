from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.threshold import assign_risk_tier, decision_from_tier
from src.features.build_features import build_features


def score_transactions(
    model_artifact_path: str | Path,
    input_csv: str | Path,
    output_csv: str | Path,
    medium_threshold: float = 0.50,
    high_threshold: float = 0.90,
) -> pd.DataFrame:
    """Score transactions and attach risk tiers and business decisions."""
    artifact = joblib.load(model_artifact_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    config = artifact.get("config", {})
    data_config = config.get("data", {})

    raw = pd.read_csv(input_csv)
    features = build_features(
        raw,
        add_kaggle_time_amount=config.get("features", {}).get("add_time_amount_features", True),
        time_col=data_config.get("time_col", "Time"),
        amount_col=data_config.get("amount_col", "Amount"),
    )
    X = features.select_dtypes(include=["number", "bool"]).reindex(
        columns=feature_columns,
        fill_value=0,
    )
    scores = model.predict_proba(X)[:, 1]
    tiers = assign_risk_tier(scores, medium_threshold, high_threshold)

    scored = raw.copy()
    scored["fraud_score"] = scores
    scored["risk_level"] = tiers
    scored["decision"] = [decision_from_tier(tier) for tier in tiers]
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_csv, index=False)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with a trained model.")
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="reports/scored_transactions.csv")
    parser.add_argument("--medium-threshold", type=float, default=0.50)
    parser.add_argument("--high-threshold", type=float, default=0.90)
    args = parser.parse_args()

    score_transactions(
        args.model,
        args.input,
        args.output,
        medium_threshold=args.medium_threshold,
        high_threshold=args.high_threshold,
    )


if __name__ == "__main__":
    main()
