import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier


def build_tree_explainer(model: XGBClassifier) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def explain_stage2_row(
    explainer: shap.TreeExplainer,
    x_row: pd.DataFrame,
    feature_cols: list[str],
    top_n: int = 5,
) -> list[dict[str, object]]:
    """Return top SHAP feature drivers for a single Stage-2 feature row."""
    if x_row.empty or not feature_cols:
        return []

    valid_cols = [c for c in feature_cols if c in x_row.columns]
    if not valid_cols:
        return []

    x_sub = x_row[valid_cols].iloc[[0]]
    raw_shap = explainer.shap_values(x_sub)

    if isinstance(raw_shap, list):
        # Binary/multiclass list of arrays -> take positive class (index 1) if available
        class_idx = 1 if len(raw_shap) > 1 else 0
        row_shap = np.asarray(raw_shap[class_idx], dtype=float)[0]
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            # Shape: (n_samples, n_features, n_classes)
            class_idx = 1 if arr.shape[2] > 1 else 0
            row_shap = arr[0, :, class_idx]
        elif arr.ndim == 2:
            row_shap = arr[0, :]
        else:
            row_shap = arr.reshape(-1)

    row_values = x_sub.iloc[0]

    summary = pd.DataFrame(
        {
            "feature": valid_cols,
            "value": [row_values[c] for c in valid_cols],
            "shap_value": row_shap,
            "abs_impact": np.abs(row_shap),
        }
    ).sort_values(by="abs_impact", ascending=False)

    drivers: list[dict[str, object]] = []
    for _, rec in summary.head(top_n).iterrows():
        shap_val = float(rec["shap_value"])
        direction = "Legitimate (1)" if shap_val > 0 else "Phishing (0)"
        drivers.append(
            {
                "feature": str(rec["feature"]),
                "value": rec["value"],
                "shap_value": round(shap_val, 6),
                "direction": direction,
            }
        )
    return drivers