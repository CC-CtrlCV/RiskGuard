from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def fmt(value, digits: int = 4) -> str:
    """Format a numeric metric while preserving blanks."""
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def pct(value, digits: int = 4) -> str:
    """Format a ratio as a percentage."""
    if pd.isna(value):
        return ""
    return f"{float(value) * 100:.{digits}f}%"


def best_experiment(summary: pd.DataFrame) -> pd.Series:
    """Select the best experiment using PR-AUC, then low-FPR recall."""
    ordered = summary.sort_values(
        ["average_precision", "recall_at_max_fpr", "precision_at_k"],
        ascending=False,
    )
    return ordered.iloc[0]


def markdown_table(summary: pd.DataFrame) -> str:
    """Create a compact markdown comparison table."""
    columns = [
        "experiment",
        "model",
        "resampling",
        "average_precision",
        "recall_at_max_fpr",
        "fpr_at_max_fpr",
        "precision_at_k",
        "recall_at_k",
    ]
    rows = [
        "| Experiment | Model | Resampling | PR-AUC | Recall@Low-FPR | FPR | Precision@K | Recall@K |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary[columns].iterrows():
        rows.append(
            "| "
            + " | ".join(
                [
                    str(row["experiment"]),
                    str(row["model"]),
                    str(row["resampling"]),
                    fmt(row["average_precision"]),
                    fmt(row["recall_at_max_fpr"]),
                    pct(row["fpr_at_max_fpr"]),
                    fmt(row["precision_at_k"]),
                    fmt(row["recall_at_k"]),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def top_reasons(reason_codes: pd.DataFrame, n: int = 5) -> list[str]:
    """Return top reason labels from the highest-risk transaction."""
    if reason_codes.empty or "transaction_rank" not in reason_codes.columns:
        return []
    first_rank = reason_codes["transaction_rank"].min()
    reasons = reason_codes[reason_codes["transaction_rank"] == first_rank]
    if "reason_rank" in reasons.columns:
        reasons = reasons.sort_values("reason_rank")
    return reasons["reason"].head(n).tolist()


def build_report(
    summary_path: str | Path,
    output_path: str | Path,
    reason_codes_path: str | Path | None = None,
    dataset_name: str = "Demo Kaggle-schema-compatible synthetic data",
) -> Path:
    """Build a model report from experiment summary and reason codes."""
    summary = pd.read_csv(summary_path)
    best = best_experiment(summary)
    reasons = []
    if reason_codes_path and Path(reason_codes_path).exists():
        reasons = top_reasons(pd.read_csv(reason_codes_path))

    lines = [
        "# Model Report",
        "",
        "## Business Goal",
        "",
        "Detect fraudulent financial transactions while keeping false positives low enough for production review capacity.",
        "",
        "## Dataset",
        "",
        f"- Dataset: {dataset_name}",
        "- Split strategy: time-based split, 60% train / 20% validation / 20% test",
        "",
        "## Experiment Summary",
        "",
        markdown_table(summary),
        "",
        "## Selected Model",
        "",
        f"- Experiment: {best['experiment']}",
        f"- Model: {best['model']}",
        f"- Resampling: {best['resampling']}",
        f"- PR-AUC / Average Precision: {fmt(best['average_precision'])}",
        f"- Recall@Low-FPR: {fmt(best['recall_at_max_fpr'])}",
        f"- FPR@Low-FPR: {pct(best['fpr_at_max_fpr'])}",
        f"- Precision@K: {fmt(best['precision_at_k'])}",
        f"- Recall@K: {fmt(best['recall_at_k'])}",
        "",
        "## Threshold Strategy",
        "",
        "- Low-FPR policy: choose the validation threshold that maximizes recall under the configured false-positive-rate cap.",
        "- Top-K policy: use the model score to fill the manual review queue by capacity.",
        "- Min-cost policy: select the threshold that minimizes missed-fraud loss, review cost and false-block cost.",
        "",
        "## Explainability",
        "",
    ]
    if reasons:
        lines.extend(["Top reason codes for the highest-risk transaction:", ""])
        lines.extend([f"{idx}. {reason}" for idx, reason in enumerate(reasons, start=1)])
    else:
        lines.append("Reason code report has not been generated yet.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a markdown model report.")
    parser.add_argument("--summary", default="reports/demo_experiment_summary.csv")
    parser.add_argument("--reasons", default="reports/demo_creditcard_lightgbm_smote_reason_codes.csv")
    parser.add_argument("--output", default="reports/model_report.md")
    parser.add_argument("--dataset-name", default="Demo Kaggle-schema-compatible synthetic data")
    args = parser.parse_args()

    path = build_report(
        summary_path=args.summary,
        reason_codes_path=args.reasons,
        output_path=args.output,
        dataset_name=args.dataset_name,
    )
    print(f"Saved report to {path}")


if __name__ == "__main__":
    main()
