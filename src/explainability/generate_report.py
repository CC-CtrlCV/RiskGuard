from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.load_data import load_transactions
from src.data.preprocess import align_feature_columns, stratified_random_split, time_order_split
from src.features.build_features import build_features
from src.models.run_experiments import build_experiment_config, experiment_artifact_prefix
from src.models.train import predict_scores
from src.utils.config import load_config


def reason_text(feature: str, contribution: float) -> str:
    """Create a short reviewer-facing reason code."""
    direction = "raises" if contribution > 0 else "lowers"
    if feature in {"Amount", "amount_log1p"}:
        return f"Transaction amount signal {direction} fraud risk"
    if feature in {"Time", "hour_of_day", "is_night"}:
        return f"Transaction timing signal {direction} fraud risk"
    if feature.startswith("V"):
        return f"Anonymous risk pattern {feature} {direction} fraud risk"
    if "device" in feature:
        return f"Device behavior signal {direction} fraud risk"
    if "region" in feature:
        return f"Region behavior signal {direction} fraud risk"
    if "merchant_category" in feature or "merchant" in feature:
        return f"Merchant behavior signal {direction} fraud risk"
    if "user" in feature or "txn_count" in feature or "time_since" in feature:
        return f"User behavior signal {direction} fraud risk"
    return f"{feature} {direction} fraud risk"


def load_test_matrix(config: dict):
    """Rebuild the configured test matrix in training-compatible column order."""
    data_config = config["data"]
    split_config = config["split"]
    df = load_transactions(data_config["raw_path"])
    df = build_features(
        df,
        add_kaggle_time_amount=config["features"].get("add_time_amount_features", True),
        time_col=data_config.get("time_col", "Time"),
        amount_col=data_config.get("amount_col", "Amount"),
    )
    if split_config.get("method", "time") == "time":
        split = time_order_split(
            df,
            target_col=data_config["target_col"],
            train_size=split_config.get("train_size", 0.60),
            valid_size=split_config.get("valid_size", 0.20),
            time_col=data_config.get("time_col"),
            drop_columns=config["features"].get("drop_columns", []),
        )
    else:
        split = stratified_random_split(
            df,
            target_col=data_config["target_col"],
            train_size=split_config.get("train_size", 0.60),
            valid_size=split_config.get("valid_size", 0.20),
            random_state=config["project"].get("random_state", 42),
            drop_columns=config["features"].get("drop_columns", []),
        )

    X_train, X_valid, X_test = align_feature_columns(split.X_train, split.X_valid, split.X_test)
    return X_train, X_test, split.y_test


def native_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Build a fallback feature importance table."""
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("logisticregression"), "coef_"):
        importance = np.abs(model.named_steps["logisticregression"].coef_[0])
    else:
        importance = np.zeros(len(feature_names))
    return (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def compute_shap_matrix(model, X: pd.DataFrame) -> np.ndarray:
    """Compute a 2D SHAP contribution matrix for binary classifiers."""
    if hasattr(model, "named_steps") and {
        "standardscaler",
        "logisticregression",
    }.issubset(model.named_steps):
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["logisticregression"]
        return scaler.transform(X) * classifier.coef_[0]

    import shap

    if hasattr(model, "booster_") or hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        values = explainer(X).values
    else:
        explainer = shap.Explainer(model, X)
        values = explainer(X).values

    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def generate_explainability_report(
    config: dict,
    output_dir: str | Path = "reports",
    top_n_transactions: int = 20,
    top_n_reasons: int = 5,
    output_prefix: str | None = None,
) -> tuple[Path, Path]:
    """Generate feature importance and high-risk transaction reason code CSVs."""
    artifact = joblib.load(config["artifacts"]["model_path"])
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    X_train, X_test, y_test = load_test_matrix(config)
    X_test = X_test.reindex(columns=feature_columns, fill_value=0)
    scores = predict_scores(model, X_test)
    top_indices = np.argsort(-scores)[:top_n_transactions]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        values = compute_shap_matrix(model, X_test.iloc[top_indices])
        importance = np.abs(values).mean(axis=0)
        importance_df = (
            pd.DataFrame({"feature": feature_columns, "importance": importance})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        reason_rows = []
        for local_pos, row_idx in enumerate(top_indices):
            row_values = values[local_pos]
            order = np.argsort(-row_values)[:top_n_reasons]
            for rank, feature_pos in enumerate(order, start=1):
                contribution = float(row_values[feature_pos])
                reason_rows.append(
                    {
                        "transaction_rank": local_pos + 1,
                        "row_index": int(X_test.index[row_idx]),
                        "fraud_score": float(scores[row_idx]),
                        "true_label": int(y_test.iloc[row_idx]),
                        "reason_rank": rank,
                        "feature": feature_columns[feature_pos],
                        "contribution": contribution,
                        "reason": reason_text(feature_columns[feature_pos], contribution),
                    }
                )
        reason_df = pd.DataFrame(reason_rows)
    except Exception as exc:
        importance_df = native_feature_importance(model, feature_columns)
        reason_rows = []
        for local_pos, row_idx in enumerate(top_indices):
            for rank, row in importance_df.head(top_n_reasons).iterrows():
                feature = row["feature"]
                contribution = float(row["importance"])
                reason_rows.append(
                    {
                        "transaction_rank": local_pos + 1,
                        "row_index": int(X_test.index[row_idx]),
                        "fraud_score": float(scores[row_idx]),
                        "true_label": int(y_test.iloc[row_idx]),
                        "reason_rank": int(rank) + 1,
                        "feature": feature,
                        "contribution": contribution,
                        "reason": reason_text(feature, contribution),
                    }
                )
        reason_df = pd.DataFrame(reason_rows)

    if output_prefix:
        importance_path = output_path / f"{output_prefix}_feature_importance.csv"
        reasons_path = output_path / f"{output_prefix}_reason_codes.csv"
    else:
        importance_path = output_path / "feature_importance.csv"
        reasons_path = output_path / "reason_codes.csv"
    importance_df.to_csv(importance_path, index=False)
    reason_df.to_csv(reasons_path, index=False)
    return importance_path, reasons_path


def resolve_config(
    config_path: str | Path | None,
    matrix_config_path: str | Path | None,
    experiment_name: str | None,
) -> tuple[dict, str | None]:
    """Load either a direct training config or one experiment from a matrix."""
    if matrix_config_path:
        if not experiment_name:
            raise ValueError("--experiment-name is required when --matrix-config is used.")
        matrix = load_config(matrix_config_path)
        base_config = load_config(matrix["base_config"])
        matches = [item for item in matrix["experiments"] if item["name"] == experiment_name]
        if not matches:
            raise ValueError(f"Experiment '{experiment_name}' not found in {matrix_config_path}.")
        return build_experiment_config(base_config, matches[0]), experiment_artifact_prefix(
            base_config,
            experiment_name,
        )

    if not config_path:
        raise ValueError("Either --config or --matrix-config must be provided.")
    return load_config(config_path), None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate explainability CSV reports.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--matrix-config")
    parser.add_argument("--experiment-name")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--top-n-transactions", type=int, default=20)
    parser.add_argument("--top-n-reasons", type=int, default=5)
    parser.add_argument("--output-prefix")
    args = parser.parse_args()

    config, inferred_prefix = resolve_config(args.config, args.matrix_config, args.experiment_name)
    importance_path, reasons_path = generate_explainability_report(
        config,
        output_dir=args.output_dir,
        top_n_transactions=args.top_n_transactions,
        top_n_reasons=args.top_n_reasons,
        output_prefix=args.output_prefix or inferred_prefix,
    )
    print(f"Saved feature importance to {importance_path}")
    print(f"Saved reason codes to {reasons_path}")


if __name__ == "__main__":
    main()
