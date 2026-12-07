import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import DATASET_PATH, DROP_COLS, URL_ONLY_COLS
from features import build_stage2_row, url_only_dataframe
from feeds import load_threat_intel, lookup_feed_status
from models import (
    get_batch_probs,
    get_single_row_probs,
    load_two_stage_models,
    save_two_stage_models,
    train_two_stage_models,
)
from verdict import compute_two_stage_verdict


def main() -> None:
    df = pd.read_csv(DATASET_PATH)

    # 1. Duplicate & domain-overlap audit
    total_rows = len(df)
    unique_urls = df["URL"].nunique()
    unique_domains = df["Domain"].nunique()
    dup_url_labels = df.groupby("URL")["label"].nunique()
    conflicting_urls = int((dup_url_labels > 1).sum())

    y = df["label"].astype(int)
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=y
    )
    train_domains = set(df.loc[idx_train, "Domain"].dropna())
    test_domains = set(df.loc[idx_test, "Domain"].dropna())
    domain_overlap_pct = (
        100.0 * len(train_domains & test_domains) / max(1, len(test_domains))
    )

    print("=== 1. Dataset Duplicates & Split Overlap (PhiUSIIL) ===")
    print(f"Total rows: {total_rows} | Unique URLs: {unique_urls} ({total_rows - unique_urls} duplicate URL rows)")
    print(f"Unique Domains: {unique_domains} | Conflicting labels for identical URL: {conflicting_urls}")
    print(f"Test domains also seen in train split: {domain_overlap_pct:.1f}%")

    # 2. Load or train models and evaluate on held-out test split (0=Phishing, 1=Legitimate)
    models = load_two_stage_models()
    if models is None:
        models = train_two_stage_models(df)
        save_two_stage_models(models)

    full_cols = [c for c in df.columns if c not in DROP_COLS]
    s1_legit_test, s1_phish_test = get_batch_probs(
        models.stage1_model, df.loc[idx_test, URL_ONLY_COLS]
    )
    s2_legit_test, s2_phish_test = get_batch_probs(
        models.stage2_model, df.loc[idx_test, full_cols]
    )

    # Predicted label: >= 0.5 legitimate (1), < 0.5 phishing (0)
    s1_pred = (s1_legit_test >= 0.5).astype(int)
    s2_pred = (s2_legit_test >= 0.5).astype(int)

    print("\n=== 2. Stage 1 (20 URL cols) vs True Label on Test Split ===")
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
    print(confusion_matrix(y.loc[idx_test], s1_pred))
    print(classification_report(y.loc[idx_test], s1_pred, target_names=["Phishing (0)", "Legitimate (1)"], digits=4))

    print("=== 3. Stage 2 (50 Full cols) vs True Label on Test Split ===")
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
    print(confusion_matrix(y.loc[idx_test], s2_pred))
    print(classification_report(y.loc[idx_test], s2_pred, target_names=["Phishing (0)", "Legitimate (1)"], digits=4))

    # 4. Live-extractor test on a small stratified sample (without page fetch)
    sample_df = df.loc[idx_test].groupby("label", group_keys=False).head(5)
    phishing_urls, phishing_domains, top_ranks = load_threat_intel()

    print("=== 4. Live URL-Extractor Check on 10 Test Rows (No Page Fetch) ===")
    mismatches = 0
    for _, r in sample_df.iterrows():
        u = str(r["URL"])
        true_l = int(r["label"])
        feed_info = lookup_feed_status(u, phishing_urls, phishing_domains, top_ranks)
        _, s1_p_live = get_single_row_probs(models.stage1_model, url_only_dataframe(u))
        s2_row = build_stage2_row(u, "", False, full_cols, models.train_medians)
        _, s2_p_live = get_single_row_probs(models.stage2_model, pd.DataFrame([s2_row])[full_cols])
        verdict = compute_two_stage_verdict(feed_info, s1_p_live, s2_p_live, fetched_ok=False)

        pred_l = 1 if s2_p_live < 0.5 else 0
        if pred_l != true_l:
            mismatches += 1
        print(
            f"true={true_l} ({'Legit' if true_l==1 else 'Phish'}) | "
            f"s1_phish={s1_p_live:.3f} | s2_phish(no-html)={s2_p_live:.3f} | "
            f"verdict={verdict.risk_level} | {u[:60]}"
        )
    print(f"Non-HTML live-extractor mismatches on 10 sample rows: {mismatches}/10")


if __name__ == "__main__":
    main()