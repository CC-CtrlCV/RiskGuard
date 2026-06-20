from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation.cost_analysis import cost_at_threshold, select_min_cost_threshold
from src.evaluation.metrics import average_precision, binary_metrics_at_threshold, precision_recall_at_k
from src.evaluation.threshold import (
    assign_risk_tier,
    evaluate_thresholds,
    select_threshold_by_max_fpr,
    select_threshold_by_review_capacity,
)


PREDICTION_PATHS = [
    "reports/predictions.csv",
    "reports/creditcard_logistic_smote_predictions.csv",
    "reports/creditcard_lightgbm_balanced_predictions.csv",
    "reports/business_transactions_demo_logistic_balanced_predictions.csv",
    "reports/business_transactions_demo_lightgbm_smote_predictions.csv",
    "reports/business_demo_predictions.csv",
    "reports/creditcard_lightgbm_smote_predictions.csv",
    "reports/demo_creditcard_lightgbm_smote_predictions.csv",
    "reports/demo_lightgbm_predictions.csv",
    "reports/demo_predictions.csv",
]

SUMMARY_PATHS = [
    "reports/experiment_summary.csv",
    "reports/business_experiment_summary.csv",
    "reports/demo_experiment_summary.csv",
]

REASON_PATHS = [
    "reports/creditcard_logistic_smote_reason_codes.csv",
    "reports/creditcard_lightgbm_balanced_reason_codes.csv",
    "reports/business_transactions_demo_logistic_balanced_reason_codes.csv",
    "reports/business_transactions_demo_lightgbm_smote_reason_codes.csv",
    "reports/creditcard_lightgbm_smote_reason_codes.csv",
    "reports/demo_creditcard_lightgbm_smote_reason_codes.csv",
    "reports/reason_codes.csv",
]

TRANSLATIONS = {
    "zh": {
        "language": "语言 / Language",
        "predictions_csv": "预测结果 CSV",
        "uploaded_predictions": "上传的预测结果",
        "train_or_upload": "请先训练模型，或上传预测结果 CSV。",
        "loaded": "已加载 {source}",
        "missing_required": "缺少必要列：{columns}",
        "decision_threshold": "决策阈值",
        "max_fpr": "最大误报率",
        "review_capacity": "人工复核容量",
        "medium_risk": "中风险阈值",
        "high_risk": "高风险阈值",
        "fraud_loss": "欺诈损失",
        "review_cost": "复核成本",
        "false_block_cost": "误拦成本",
        "precision": "精确率",
        "recall": "召回率",
        "recall_at_k": "Recall@K",
        "strategy": "策略",
        "review_queue": "复核队列",
        "experiments": "实验对比",
        "reasons": "原因码",
        "manual_threshold": "手动阈值",
        "low_fpr": "低误报率",
        "top_k_review": "Top-K 复核",
        "min_cost": "最低成本",
        "fraud_score_distribution": "欺诈分数分布",
        "cost_by_threshold": "不同阈值下的成本",
        "threshold": "阈值",
        "cost": "成本",
        "experiment_comparison": "实验对比",
        "no_experiment_summary": "未找到实验汇总。",
        "no_reason_report": "未找到原因码报告。",
        "risk_level": "风险等级",
        "count": "数量",
    },
    "en": {
        "language": "Language / 语言",
        "predictions_csv": "Predictions CSV",
        "uploaded_predictions": "uploaded predictions",
        "train_or_upload": "Train a model first or upload a predictions CSV.",
        "loaded": "Loaded {source}",
        "missing_required": "Missing required columns: {columns}",
        "decision_threshold": "Decision threshold",
        "max_fpr": "Max FPR",
        "review_capacity": "Review capacity",
        "medium_risk": "Medium risk",
        "high_risk": "High risk",
        "fraud_loss": "Fraud loss",
        "review_cost": "Review cost",
        "false_block_cost": "False block cost",
        "precision": "Precision",
        "recall": "Recall",
        "recall_at_k": "Recall@K",
        "strategy": "Strategy",
        "review_queue": "Review Queue",
        "experiments": "Experiments",
        "reasons": "Reasons",
        "manual_threshold": "Manual threshold",
        "low_fpr": "Low-FPR",
        "top_k_review": "Top-K review",
        "min_cost": "Min cost",
        "fraud_score_distribution": "Fraud score distribution",
        "cost_by_threshold": "Cost by threshold",
        "threshold": "Threshold",
        "cost": "Cost",
        "experiment_comparison": "Experiment comparison",
        "no_experiment_summary": "No experiment summary found.",
        "no_reason_report": "No reason code report found.",
        "risk_level": "Risk level",
        "count": "Count",
    },
}

RISK_LEVEL_LABELS = {
    "zh": {"Low": "低风险", "Medium": "中风险", "High": "高风险"},
    "en": {"Low": "Low", "Medium": "Medium", "High": "High"},
}


def get_text(language: str):
    labels = TRANSLATIONS[language]
    return lambda key, **kwargs: labels[key].format(**kwargs)


def first_existing(paths: list[str]) -> str | None:
    return next((path for path in paths if Path(path).exists()), None)


def load_predictions(uploaded_file, t) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), t("uploaded_predictions")

    default_path = first_existing(PREDICTION_PATHS)
    if default_path is None:
        st.info(t("train_or_upload"))
        st.stop()
    return pd.read_csv(default_path), default_path


def policy_row(name: str, y_true, y_score, threshold: float, costs: dict[str, float]) -> dict:
    metrics = cost_at_threshold(y_true, y_score, threshold, **costs)
    return {
        "strategy": name,
        "threshold": metrics["threshold"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "fpr": metrics["fpr"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "cost": metrics["cost"],
    }


def build_cost_curve(y_true, y_score, costs: dict[str, float]) -> pd.DataFrame:
    rows = []
    for row in evaluate_thresholds(y_true, y_score, max_candidates=250):
        threshold = row["threshold"]
        if threshold in {float("inf"), float("-inf")}:
            continue
        cost_row = cost_at_threshold(y_true, y_score, threshold, **costs)
        rows.append(
            {
                "threshold": threshold,
                "cost": cost_row["cost"],
                "recall": cost_row["recall"],
                "fpr": cost_row["fpr"],
            }
        )
    return pd.DataFrame(rows)


st.set_page_config(page_title="RiskGuard", layout="wide")
language_label = TRANSLATIONS["zh"]["language"]
language_name = st.sidebar.selectbox(language_label, ["中文", "English"], index=0)
language = "zh" if language_name == "中文" else "en"
t = get_text(language)

st.title("RiskGuard")

uploaded = st.sidebar.file_uploader(t("predictions_csv"), type=["csv"])
data, source_name = load_predictions(uploaded, t)
st.caption(t("loaded", source=source_name))

required = {"y_true", "fraud_score"}
missing = required.difference(data.columns)
if missing:
    st.error(t("missing_required", columns=sorted(missing)))
    st.stop()

score_min = float(data["fraud_score"].min())
score_max = float(data["fraud_score"].max())
y_true = data["y_true"]
y_score = data["fraud_score"]

with st.sidebar:
    threshold = st.slider(t("decision_threshold"), score_min, score_max, min(0.5, score_max))
    max_fpr = st.slider(t("max_fpr"), 0.0, 0.05, 0.005, 0.001)
    review_capacity = st.number_input(t("review_capacity"), min_value=1, value=min(500, len(data)))
    medium_threshold = st.slider(t("medium_risk"), score_min, score_max, min(0.5, score_max))
    high_threshold = st.slider(t("high_risk"), score_min, score_max, min(0.9, score_max))
    fraud_loss = st.number_input(t("fraud_loss"), min_value=0.0, value=500.0, step=50.0)
    review_cost = st.number_input(t("review_cost"), min_value=0.0, value=5.0, step=1.0)
    false_block_cost = st.number_input(t("false_block_cost"), min_value=0.0, value=50.0, step=10.0)

costs = {
    "fraud_loss": float(fraud_loss),
    "review_cost": float(review_cost),
    "false_block_cost": float(false_block_cost),
}

metrics = binary_metrics_at_threshold(y_true, y_score, threshold)
top_k = precision_recall_at_k(y_true, y_score, int(review_capacity))
ap = average_precision(y_true, y_score)

cols = st.columns(5)
cols[0].metric("PR-AUC / AP", f"{ap:.4f}")
cols[1].metric(t("precision"), f"{metrics['precision']:.4f}")
cols[2].metric(t("recall"), f"{metrics['recall']:.4f}")
cols[3].metric("FPR", f"{metrics['fpr']:.4f}")
cols[4].metric(t("recall_at_k"), f"{top_k['recall_at_k']:.4f}")

low_fpr_policy = select_threshold_by_max_fpr(y_true, y_score, max_fpr=max_fpr)
review_threshold = select_threshold_by_review_capacity(y_score, int(review_capacity))
min_cost_policy = select_min_cost_threshold(y_true, y_score, **costs)
policy_table = pd.DataFrame(
    [
        policy_row(t("manual_threshold"), y_true, y_score, threshold, costs),
        policy_row(t("low_fpr"), y_true, y_score, low_fpr_policy["threshold"], costs),
        policy_row(t("top_k_review"), y_true, y_score, review_threshold, costs),
        policy_row(t("min_cost"), y_true, y_score, min_cost_policy["threshold"], costs),
    ]
)

scored = data.copy()
scored["risk_level"] = assign_risk_tier(
    scored["fraud_score"],
    medium_threshold=medium_threshold,
    high_threshold=high_threshold,
)
scored[t("risk_level")] = scored["risk_level"].map(RISK_LEVEL_LABELS[language])

tab_strategy, tab_queue, tab_experiments, tab_reasons = st.tabs(
    [t("strategy"), t("review_queue"), t("experiments"), t("reasons")]
)

with tab_strategy:
    st.dataframe(
        policy_table.style.format(
            {
                "threshold": "{:.6f}",
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "fpr": "{:.4f}",
                "cost": "{:,.2f}",
            }
        ),
        use_container_width=True,
    )

    left, right = st.columns([2, 1])
    with left:
        hist = px.histogram(
            scored,
            x="fraud_score",
            color="y_true",
            nbins=80,
            barmode="overlay",
            title=t("fraud_score_distribution"),
        )
        hist.add_vline(x=threshold, line_dash="dash", line_color="#d62728")
        st.plotly_chart(hist, use_container_width=True)

    with right:
        tier_counts = (
            scored[t("risk_level")]
            .value_counts()
            .rename_axis(t("risk_level"))
            .reset_index(name=t("count"))
        )
        st.dataframe(tier_counts, use_container_width=True, hide_index=True)

    cost_curve = build_cost_curve(y_true, y_score, costs)
    if not cost_curve.empty:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=cost_curve["threshold"],
                y=cost_curve["cost"],
                mode="lines",
                name=t("cost"),
            )
        )
        fig.update_layout(
            title=t("cost_by_threshold"),
            xaxis_title=t("threshold"),
            yaxis_title=t("cost"),
        )
        st.plotly_chart(fig, use_container_width=True)

with tab_queue:
    queue = scored.sort_values("fraud_score", ascending=False).head(int(review_capacity)).copy()
    queue["rank"] = range(1, len(queue) + 1)
    st.dataframe(queue, use_container_width=True, hide_index=True)

with tab_experiments:
    summary_path = first_existing(SUMMARY_PATHS)
    if summary_path:
        summary = pd.read_csv(summary_path)
        st.caption(t("loaded", source=summary_path))
        st.dataframe(summary, use_container_width=True, hide_index=True)
        if {"experiment", "average_precision", "recall_at_max_fpr"}.issubset(summary.columns):
            chart = px.bar(
                summary,
                x="experiment",
                y=["average_precision", "recall_at_max_fpr"],
                barmode="group",
                title=t("experiment_comparison"),
            )
            st.plotly_chart(chart, use_container_width=True)
    else:
        st.info(t("no_experiment_summary"))

with tab_reasons:
    reason_path = first_existing(REASON_PATHS)
    if reason_path:
        reasons = pd.read_csv(reason_path)
        st.caption(t("loaded", source=reason_path))
        st.dataframe(reasons, use_container_width=True, hide_index=True)
    else:
        st.info(t("no_reason_report"))
