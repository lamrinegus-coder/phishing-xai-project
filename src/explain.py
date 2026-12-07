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
    shap_values = explainer.shap_values(x_row[feature_cols])[0]
    row_values = x_row[feature_cols].iloc[0]

    summary = pd.DataFrame(
        {
            "feature": feature_cols,
            "value": row_values.values,
            "shap_value": shap_values,
            "abs_impact": [abs(float(v)) for v in shap_values],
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
                "shap_value": shap_val,
                "direction": direction,
            }
        )
    return drivers