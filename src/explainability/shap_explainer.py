from __future__ import annotations

import numpy as np
import pandas as pd


def compute_shap_values(model, X: pd.DataFrame):
    """Compute SHAP values for a fitted model."""
    import shap

    explainer = shap.Explainer(model, X)
    return explainer(X)


def top_shap_reasons(shap_values, row_index: int, feature_names: list[str], top_n: int = 5):
    """Return top positive SHAP contributors for one row."""
    values = shap_values.values[row_index]
    if values.ndim > 1:
        values = values[:, -1]
    order = np.argsort(-values)[:top_n]
    return [
        {"feature": feature_names[i], "contribution": float(values[i])}
        for i in order
        if values[i] > 0
    ]


def fallback_feature_importance(model, feature_names: list[str], top_n: int = 20) -> pd.DataFrame:
    """Use model-native feature importance when SHAP is not available."""
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    )
    return importance.sort_values("importance", ascending=False).head(top_n)
