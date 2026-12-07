from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import (
    DROP_COLS,
    MODEL_META_PATH,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    URL_ONLY_COLS,
)
from features import STAGE2_LIVE_COLS, extract_url_features


@dataclass
class TrainedModels:
    stage1_model: XGBClassifier
    stage2_model: XGBClassifier
    stage2_cols: list[str]
    train_medians: pd.Series
    idx_train: pd.Index | None = None
    idx_test: pd.Index | None = None
    y: pd.Series | None = None


def get_single_row_probs(model: XGBClassifier, x_row: pd.DataFrame) -> tuple[float, float]:
    """Return (legitimate_prob [class 1], phishing_prob [class 0]) for a 1-row DataFrame."""
    probs = model.predict_proba(x_row)[0]
    legit_prob = float(probs[1])
    phishing_prob = float(probs[0])
    return legit_prob, phishing_prob


def get_batch_probs(model: XGBClassifier, x_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (legit_probs [class 1], phishing_probs [class 0]) for multiple rows."""
    probs = model.predict_proba(x_df)
    return pd.Series(probs[:, 1], index=x_df.index), pd.Series(probs[:, 0], index=x_df.index)


def _build_xgb() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )


def _find_url_column(df: pd.DataFrame) -> str | None:
    for candidate in ("URL", "url", "Url", "link", "website"):
        if candidate in df.columns:
            return candidate
    return None


def _build_aligned_stage1_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Stage-1 URL features via extract_url_features so training matches live inference."""
    url_col = _find_url_column(df)
    if url_col is None:
        return df[URL_ONLY_COLS].copy()

    extracted_rows = [
        extract_url_features("" if pd.isna(val) else str(val))
        for val in df[url_col]
    ]
    x_s1 = pd.DataFrame(extracted_rows, index=df.index)
    for col in URL_ONLY_COLS:
        if col not in x_s1.columns:
            x_s1[col] = 0.0
    return x_s1[URL_ONLY_COLS]


def _resolve_stage2_cols(df: pd.DataFrame) -> list[str]:
    """Use live-extractable Stage-2 features present in training data."""
    available = [col for col in STAGE2_LIVE_COLS if col in df.columns and col not in DROP_COLS]
    if available:
        return available
    return [col for col in df.columns if col not in DROP_COLS]


def train_two_stage_models(df: pd.DataFrame) -> TrainedModels:
    """Train Stage 1 (20 URL features) and Stage 2 (aligned live-available features)."""
    stage2_cols = _resolve_stage2_cols(df)
    y = df["label"].astype(int)

    idx_train, idx_test = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=y
    )

    x_s1_all = _build_aligned_stage1_features(df)
    x_s2_all = df[stage2_cols]

    stage1_model = _build_xgb()
    stage1_model.fit(x_s1_all.loc[idx_train, URL_ONLY_COLS], y.loc[idx_train])

    stage2_model = _build_xgb()
    stage2_model.fit(x_s2_all.loc[idx_train, stage2_cols], y.loc[idx_train])

    train_medians = x_s2_all.loc[idx_train, stage2_cols].median()

    return TrainedModels(
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        stage2_cols=stage2_cols,
        train_medians=train_medians,
        idx_train=idx_train,
        idx_test=idx_test,
        y=y,
    )


def save_two_stage_models(
    models: TrainedModels,
    stage1_path: Path = STAGE1_MODEL_PATH,
    stage2_path: Path = STAGE2_MODEL_PATH,
    meta_path: Path = MODEL_META_PATH,
) -> None:
    """Persist trained Stage 1/Stage 2 models and metadata under models/."""
    stage1_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models.stage1_model, stage1_path)
    joblib.dump(models.stage2_model, stage2_path)
    joblib.dump(
        {
            "stage2_cols": models.stage2_cols,
            "train_medians": models.train_medians,
        },
        meta_path,
    )


def load_two_stage_models(
    stage1_path: Path = STAGE1_MODEL_PATH,
    stage2_path: Path = STAGE2_MODEL_PATH,
    meta_path: Path = MODEL_META_PATH,
) -> TrainedModels | None:
    """Load saved models if all artifacts exist; otherwise return None."""
    if not (stage1_path.exists() and stage2_path.exists() and meta_path.exists()):
        return None
    stage1_model = joblib.load(stage1_path)
    stage2_model = joblib.load(stage2_path)
    meta = joblib.load(meta_path)
    resolved_cols = meta.get("stage2_cols") or meta.get("full_cols") or []
    return TrainedModels(
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        stage2_cols=resolved_cols,
        train_medians=meta["train_medians"],
    )