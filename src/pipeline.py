import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from config import DATASET_PATH, URL_ONLY_COLS
from explain import build_tree_explainer, explain_stage2_row
from features import build_stage2_row, fetch_page_html, url_only_dataframe
from feeds import load_threat_intel, lookup_feed_status
from models import get_batch_probs, get_single_row_probs, train_two_stage_models
from verdict import compute_two_stage_verdict


def run_evaluation(df: pd.DataFrame, models) -> None:
    """Print offline hold-out metrics for Stage 1 and Stage 2."""
    y_test = models.y.loc[models.idx_test]

    s1_legit, _ = get_batch_probs(
        models.stage1_model, df.loc[models.idx_test, URL_ONLY_COLS]
    )
    s2_legit, _ = get_batch_probs(
        models.stage2_model, df.loc[models.idx_test, models.full_cols]
    )

    s1_acc = accuracy_score(y_test, (s1_legit >= 0.5).astype(int))
    s1_auc = roc_auc_score(y_test, s1_legit)

    s2_acc = accuracy_score(y_test, (s2_legit >= 0.5).astype(int))
    s2_auc = roc_auc_score(y_test, s2_legit)

    print("=== Hold-Out Evaluation (0 = Phishing, 1 = Legitimate) ===")
    print(f"Stage 1 (20 URL cols)  -> Accuracy: {s1_acc:.5f} | ROC-AUC: {s1_auc:.6f}")
    print(f"Stage 2 (50 Full cols) -> Accuracy: {s2_acc:.5f} | ROC-AUC: {s2_auc:.6f}")


def inspect_url_two_stage(
    raw_url: str,
    models,
    explainer,
    phishing_urls: set[str],
    phishing_domains: set[str],
    top_ranks: dict[str, int],
    fetch_timeout: float = 5.0,
) -> None:
    """Run Stage 1 pre-check first, then Stage 2 full inspection + SHAP + verdict."""
    feed_info = lookup_feed_status(raw_url, phishing_urls, phishing_domains, top_ranks)

    # Stage 1: URL-only pre-check (no page fetch)
    x_s1 = url_only_dataframe(raw_url)
    s1_legit, s1_phish = get_single_row_probs(models.stage1_model, x_s1)

    print(f"\n=== Target URL: {raw_url} ===")
    print(
        f"[Stage 1 Pre-Check] domain={feed_info['domain'] or '(none)'} | "
        f"top1m_rank={feed_info['top_1m_rank']} | "
        f"url_match={feed_info['exact_url_match']} | "
        f"domain_match={feed_info['domain_match']}"
    )
    print(
        f"[Stage 1 Model] phishing_prob={s1_phish:.4f} (label=0) | "
        f"legit_prob={s1_legit:.4f} (label=1)"
    )

    # Stage 2: Fetch page + 50 features + SHAP
    fetched_ok, payload, final_url = fetch_page_html(raw_url, timeout=fetch_timeout)
    if fetched_ok:
        print(f"[Stage 2 Fetch] Loaded HTML from {final_url} ({len(payload)} chars).")
        row_dict = build_stage2_row(
            raw_url, payload, True, models.full_cols, models.train_medians
        )
    else:
        print(f"[Stage 2 Fetch] Skipped/failed ({payload}) — using safe fallback.")
        row_dict = build_stage2_row(
            raw_url, "", False, models.full_cols, models.train_medians
        )

    x_s2 = pd.DataFrame([row_dict])[models.full_cols]
    s2_legit, s2_phish = get_single_row_probs(models.stage2_model, x_s2)
    drivers = explain_stage2_row(explainer, x_s2, models.full_cols, top_n=5)

    print(
        f"[Stage 2 Model] phishing_prob={s2_phish:.4f} (label=0) | "
        f"legit_prob={s2_legit:.4f} (label=1)"
    )
    print("[Stage 2 SHAP Top 5 Drivers]")
    for d in drivers:
        print(
            f"  - {d['feature']}: shap={d['shap_value']:+.4f} -> {d['direction']} "
            f"(val={d['value']})"
        )

    verdict = compute_two_stage_verdict(
        feed_info=feed_info,
        s1_phish_prob=s1_phish,
        s2_phish_prob=s2_phish,
        fetched_ok=fetched_ok,
    )
    print(f"[Final Verdict] {verdict.risk_level} — {verdict.headline}")
    print(f"  Reason: {verdict.reason}")


def main() -> None:
    df = pd.read_csv(DATASET_PATH)
    models = train_two_stage_models(df)
    run_evaluation(df, models)

    explainer = build_tree_explainer(models.stage2_model)
    phishing_urls, phishing_domains, top_ranks = load_threat_intel()
    print(
        f"\nFeeds loaded -> URLs: {len(phishing_urls)} | "
        f"Domains: {len(phishing_domains)} | Top-1M: {len(top_ranks)}"
    )

    demo_urls = [
        "https://www.python.org",
        "http://192.168.1.50/login/verify?session=99812&redirect=1",
    ]
    for url in demo_urls:
        inspect_url_two_stage(
            url, models, explainer, phishing_urls, phishing_domains, top_ranks
        )

    while True:
        user_url = input("\nEnter a URL to inspect (or press Enter to exit): ").strip()
        if not user_url:
            break
        inspect_url_two_stage(
            user_url, models, explainer, phishing_urls, phishing_domains, top_ranks
        )


if __name__ == "__main__":
    main()