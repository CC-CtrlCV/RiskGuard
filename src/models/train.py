from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.load_data import load_transactions
from src.data.preprocess import align_feature_columns, stratified_random_split, time_order_split
from src.evaluation.cost_analysis import cost_at_threshold, select_min_cost_threshold
from src.evaluation.metrics import summarize_scores
from src.evaluation.threshold import select_threshold_by_max_fpr, select_threshold_by_review_capacity
from src.features.build_features import build_features
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


def build_estimator(config: dict, positive_rate: float):
    """Build the configured estimator with imbalance-aware defaults."""
    model_config = config["model"]
    model_name = model_config.get("name", "lightgbm").lower()
    random_state = config["project"].get("random_state", 42)
    scale_pos_weight = (1 - positive_rate) / positive_rate if positive_rate > 0 else 1.0

    if model_name in {"logistic", "logistic_regression"}:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        class_weight = model_config.get("class_weight", "balanced")
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight=class_weight,
                random_state=random_state,
                n_jobs=1,
            ),
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=model_config.get("n_estimators", 400),
            learning_rate=model_config.get("learning_rate", 0.05),
            max_depth=model_config.get("max_depth", 6),
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=model_config.get("n_estimators", 400),
            learning_rate=model_config.get("learning_rate", 0.05),
            max_depth=model_config.get("max_depth", -1),
            class_weight=model_config.get("class_weight", "balanced"),
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def apply_resampling(X_train: pd.DataFrame, y_train: pd.Series, method: str, random_state: int):
    """Apply training-only resampling."""
    method = (method or "none").lower()
    if method == "none":
        return X_train, y_train
    if method == "smote":
        from imblearn.over_sampling import SMOTE

        return SMOTE(random_state=random_state).fit_resample(X_train, y_train)
    if method in {"undersample", "random_undersample"}:
        from imblearn.under_sampling import RandomUnderSampler

        return RandomUnderSampler(random_state=random_state).fit_resample(X_train, y_train)
    raise ValueError(f"Unsupported resampling method: {method}")


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Return fraud probabilities or decision scores normalized to [0, 1]."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return (scores - scores.min()) / (scores.max() - scores.min())


def run_training(config: dict) -> dict[str, float]:
    """Run the full first-version training and validation workflow."""
    data_config = config["data"]
    split_config = config["split"]
    threshold_config = config["threshold"]
    cost_config = config.get("cost", {})
    artifacts_config = config["artifacts"]
    random_state = config["project"].get("random_state", 42)

    logger.info("Loading data from %s", data_config["raw_path"])
    df = load_transactions(data_config["raw_path"])
    df = build_features(
        df,
        add_kaggle_time_amount=config["features"].get("add_time_amount_features", True),
        time_col=data_config.get("time_col", "Time"),
        amount_col=data_config.get("amount_col", "Amount"),
    )

    drop_columns = config["features"].get("drop_columns", [])
    split_method = split_config.get("method", "time")
    if split_method == "time":
        split = time_order_split(
            df,
            target_col=data_config["target_col"],
            train_size=split_config.get("train_size", 0.60),
            valid_size=split_config.get("valid_size", 0.20),
            time_col=data_config.get("time_col"),
            drop_columns=drop_columns,
        )
    elif split_method == "stratified":
        split = stratified_random_split(
            df,
            target_col=data_config["target_col"],
            train_size=split_config.get("train_size", 0.60),
            valid_size=split_config.get("valid_size", 0.20),
            random_state=random_state,
            drop_columns=drop_columns,
        )
    else:
        raise ValueError(f"Unsupported split method: {split_method}")

    X_train, X_valid, X_test = align_feature_columns(
        split.X_train,
        split.X_valid,
        split.X_test,
    )
    y_train, y_valid, y_test = split.y_train, split.y_valid, split.y_test

    X_train_resampled, y_train_resampled = apply_resampling(
        X_train,
        y_train,
        method=config["model"].get("resampling", "none"),
        random_state=random_state,
    )

    positive_rate = float(y_train.mean())
    model = build_estimator(config, positive_rate=positive_rate)
    logger.info("Training model on %s rows and %s features", len(X_train_resampled), X_train.shape[1])
    model.fit(X_train_resampled, y_train_resampled)

    valid_scores = predict_scores(model, X_valid)
    selected = select_threshold_by_max_fpr(
        y_valid,
        valid_scores,
        max_fpr=threshold_config.get("max_fpr", 0.001),
    )
    threshold = selected["threshold"]
    review_threshold = select_threshold_by_review_capacity(
        valid_scores,
        threshold_config.get("review_capacity", 500),
    )
    min_cost_selected = select_min_cost_threshold(
        y_valid,
        valid_scores,
        fraud_loss=cost_config.get("fraud_loss", 500.0),
        review_cost=cost_config.get("review_cost", 5.0),
        false_block_cost=cost_config.get("false_block_cost", 50.0),
    )

    test_scores = predict_scores(model, X_test)
    metrics = summarize_scores(
        y_test,
        test_scores,
        threshold=threshold,
        review_capacity=threshold_config.get("review_capacity", 500),
        max_fpr=threshold_config.get("max_fpr", 0.001),
    )
    metrics["selected_validation_threshold"] = float(threshold)
    metrics["validation_recall_at_max_fpr"] = float(selected["recall"])
    metrics["train_positive_rate"] = positive_rate
    metrics.update(
        {
            "low_fpr_cost": cost_at_threshold(
                y_test,
                test_scores,
                threshold,
                fraud_loss=cost_config.get("fraud_loss", 500.0),
                review_cost=cost_config.get("review_cost", 5.0),
                false_block_cost=cost_config.get("false_block_cost", 50.0),
            )["cost"],
            "review_capacity_threshold": float(review_threshold),
            "validation_review_capacity_threshold": float(review_threshold),
            "validation_min_cost_threshold": float(min_cost_selected["threshold"]),
            "validation_min_cost": float(min_cost_selected["cost"]),
        }
    )
    for prefix, policy_threshold in {
        "review": review_threshold,
        "min_cost": min_cost_selected["threshold"],
    }.items():
        policy_metrics = cost_at_threshold(
            y_test,
            test_scores,
            policy_threshold,
            fraud_loss=cost_config.get("fraud_loss", 500.0),
            review_cost=cost_config.get("review_cost", 5.0),
            false_block_cost=cost_config.get("false_block_cost", 50.0),
        )
        metrics.update(
            {
                f"{prefix}_threshold": float(policy_metrics["threshold"]),
                f"{prefix}_precision": float(policy_metrics["precision"]),
                f"{prefix}_recall": float(policy_metrics["recall"]),
                f"{prefix}_fpr": float(policy_metrics["fpr"]),
                f"{prefix}_cost": float(policy_metrics["cost"]),
                f"{prefix}_tp": int(policy_metrics["tp"]),
                f"{prefix}_fp": int(policy_metrics["fp"]),
                f"{prefix}_fn": int(policy_metrics["fn"]),
            }
        )

    model_path = Path(artifacts_config["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": list(X_train.columns), "config": config}, model_path)

    predictions_path = Path(artifacts_config["predictions_path"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    context_columns = [
        data_config.get("id_col"),
        data_config.get("time_col"),
        data_config.get("amount_col"),
        "user_id",
        "merchant_id",
        "merchant_category",
        "device_id",
        "region",
    ]
    context_columns = [col for col in context_columns if col and col in df.columns]
    predictions = df.loc[X_test.index, context_columns].copy() if context_columns else pd.DataFrame(index=X_test.index)
    predictions.insert(0, "row_index", X_test.index)
    predictions["y_true"] = y_test.to_numpy()
    predictions["fraud_score"] = test_scores
    predictions.to_csv(predictions_path, index=False)

    metrics_path = Path(artifacts_config["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved model to %s", model_path)
    logger.info("Saved metrics to %s", metrics_path)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fraud detection model.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    metrics = run_training(config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
