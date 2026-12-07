from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pathlib import Path

import config
from config import URL_ONLY_COLS

OUTPUTS_DIR = getattr(
    config,
    "OUTPUTS_DIR",
    Path(__file__).resolve().parents[1] / "outputs",
)
from models import TrainedModels, _build_aligned_stage1_features


def evaluate_single_stage(
    y_true: pd.Series,
    y_prob_pos: pd.Series,
    threshold: float = 0.5,
    stage_name: str = "stage",
) -> dict:
    """Compute core classification & ranking metrics for positive class (1)."""
    y_pred = (y_prob_pos >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    has_two_classes = len(pd.Series(y_true).unique()) > 1

    return {
        "stage": stage_name,
        "threshold": threshold,
        "samples": int(len(y_true)),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_pos)), 4) if has_two_classes else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob_pos)), 4) if has_two_classes else None,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Class_0", "Class_1"],
            zero_division=0,
        ),
    }


def evaluate_trained_models(
    df: pd.DataFrame,
    trained: TrainedModels,
    threshold: float = 0.5,
    save_report: bool = True,
    report_path: Path | None = None,
) -> dict[str, dict]:
    """Evaluate Stage 1 and Stage 2 on held-out test split when indices exist."""
    if trained.idx_test is None or trained.y is None:
        raise ValueError(
            "TrainedModels does not contain idx_test/y. Run train_two_stage_models(df) first."
        )

    test_idx = trained.idx_test
    y_test = trained.y.loc[test_idx].astype(int)

    x_s1_test = _build_aligned_stage1_features(df).loc[test_idx, URL_ONLY_COLS]
    s1_probs = pd.Series(trained.stage1_model.predict_proba(x_s1_test)[:, 1], index=test_idx)

    s2_cols = [c for c in trained.stage2_cols if c in df.columns]
    x_s2_test = df.loc[test_idx, s2_cols].fillna(trained.train_medians[s2_cols])
    s2_probs = pd.Series(trained.stage2_model.predict_proba(x_s2_test)[:, 1], index=test_idx)

    results = {
        "stage1": evaluate_single_stage(y_test, s1_probs, threshold=threshold, stage_name="stage1_url"),
        "stage2": evaluate_single_stage(y_test, s2_probs, threshold=threshold, stage_name="stage2_aligned"),
    }

    if save_report:
        out_dir = Path(OUTPUTS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        target_file = report_path or (out_dir / "evaluation_report.json")
        serializable = {
            k: {sub_k: sub_v for sub_k, sub_v in v.items() if sub_k != "classification_report"}
            for k, v in results.items()
        }
        target_file.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    return results


def print_evaluation_summary(results: dict[str, dict]) -> None:
    """Print clean console summary for Stage 1 and Stage 2."""
    for stage_key, metrics in results.items():
        cm = metrics["confusion_matrix"]
        print(f"=== {stage_key.upper()} ({metrics['stage']}) ===")
        print(
            f"Precision: {metrics['precision']} | "
            f"Recall: {metrics['recall']} | "
            f"F1: {metrics['f1']} | "
            f"ROC-AUC: {metrics['roc_auc']} | "
            f"PR-AUC: {metrics['pr_auc']}"
        )
        print(f"Confusion Matrix -> TN: {cm['tn']}, FP: {cm['fp']}, FN: {cm['fn']}, TP: {cm['tp']}\n")