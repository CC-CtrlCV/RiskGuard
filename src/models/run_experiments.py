from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.train import run_training
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)

SUMMARY_COLUMNS = [
    "experiment",
    "model",
    "resampling",
    "class_weight",
    "average_precision",
    "precision",
    "recall",
    "fpr",
    "recall_at_max_fpr",
    "fpr_at_max_fpr",
    "precision_at_k",
    "recall_at_k",
    "selected_validation_threshold",
    "validation_recall_at_max_fpr",
    "low_fpr_cost",
    "review_threshold",
    "review_precision",
    "review_recall",
    "review_fpr",
    "review_cost",
    "min_cost_threshold",
    "min_cost_precision",
    "min_cost_recall",
    "min_cost_fpr",
    "min_cost_cost",
]


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries."""
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def experiment_artifact_prefix(base_config: dict[str, Any], experiment_name: str) -> str:
    """Create a stable artifact prefix from dataset and experiment name."""
    raw_stem = Path(base_config["data"]["raw_path"]).stem
    return f"{raw_stem}_{experiment_name}"


def build_experiment_config(
    base_config: dict[str, Any],
    experiment: dict[str, Any],
) -> dict[str, Any]:
    """Apply one experiment override and route artifacts to unique paths."""
    name = experiment["name"]
    overrides = {key: value for key, value in experiment.items() if key != "name"}
    config = deep_update(base_config, overrides)
    prefix = experiment_artifact_prefix(base_config, name)
    config["artifacts"] = deep_update(
        config.get("artifacts", {}),
        {
            "model_path": f"artifacts/{prefix}_model.joblib",
            "predictions_path": f"reports/{prefix}_predictions.csv",
            "metrics_path": f"reports/{prefix}_metrics.json",
        },
    )
    return config


def summarize_experiment(
    experiment_name: str,
    config: dict[str, Any],
    metrics: dict[str, float],
) -> dict[str, Any]:
    """Flatten metrics into one row for comparison."""
    model_config = config["model"]
    row = {
        "experiment": experiment_name,
        "model": model_config.get("name"),
        "resampling": model_config.get("resampling", "none"),
        "class_weight": model_config.get("class_weight"),
    }
    row.update(metrics)
    return {column: row.get(column) for column in SUMMARY_COLUMNS}


def run_experiment_matrix(matrix_config_path: str | Path) -> pd.DataFrame:
    """Run all configured experiments and save a comparison table."""
    matrix = load_config(matrix_config_path)
    base_config = load_config(matrix["base_config"])
    output_path = Path(matrix.get("output_path", "reports/experiment_summary.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for experiment in matrix["experiments"]:
        name = experiment["name"]
        logger.info("Running experiment: %s", name)
        experiment_config = build_experiment_config(base_config, experiment)
        metrics = run_training(experiment_config)
        rows.append(summarize_experiment(name, experiment_config, metrics))

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    summary = summary.sort_values(
        ["average_precision", "recall_at_max_fpr", "precision_at_k"],
        ascending=False,
    )
    summary.to_csv(output_path, index=False)

    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    logger.info("Saved experiment summary to %s", output_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fraud model experiment matrix.")
    parser.add_argument("--config", default="config/experiments_demo.yaml")
    args = parser.parse_args()

    summary = run_experiment_matrix(args.config)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
