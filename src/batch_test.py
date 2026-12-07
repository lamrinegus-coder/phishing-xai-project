import argparse
from pathlib import Path
import pandas as pd

from config import DATASET_PATH, PROJECT_ROOT
from explain import build_tree_explainer, explain_stage2_row
from features import build_stage2_row, fetch_page_html, url_only_dataframe
from feeds import load_threat_intel, lookup_feed_status
from models import (
    get_single_row_probs,
    load_two_stage_models,
    save_two_stage_models,
    train_two_stage_models,
)
from verdict import compute_two_stage_verdict


def detect_url_column(df: pd.DataFrame) -> str:
    for candidate in ("url", "URL", "Url", "link", "website"):
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Could not find a URL column in columns: {list(df.columns)}")


def get_or_prepare_models(force_retrain: bool = False):
    if not force_retrain:
        loaded = load_two_stage_models()
        if loaded is not None:
            print("Loaded saved models from models/.")
            return loaded

    print("Training Stage 1 and Stage 2 models...")
    raw_df = pd.read_csv(DATASET_PATH)
    trained = train_two_stage_models(raw_df)
    save_two_stage_models(trained)
    print("Saved models to models/.")
    return trained


def run_batch(
    input_csv: Path,
    output_csv: Path,
    limit: int | None = None,
    fetch_html: bool = False,
    timeout: float = 4.0,
    include_shap_top1: bool = False,
    force_retrain: bool = False,
) -> pd.DataFrame:
    in_df = pd.read_csv(input_csv)
    url_col = detect_url_column(in_df)
    has_label = "label" in in_df.columns

    if limit is not None and limit > 0:
        in_df = in_df.head(limit).copy()

    models = get_or_prepare_models(force_retrain=force_retrain)
    explainer = build_tree_explainer(models.stage2_model) if (fetch_html or include_shap_top1) else None
    phishing_urls, phishing_domains, top_ranks = load_threat_intel()

    records: list[dict[str, object]] = []
    total = len(in_df)

    for idx, row in in_df.iterrows():
        raw_url = str(row[url_col]).strip()
        if not raw_url:
            continue

        feed_info = lookup_feed_status(raw_url, phishing_urls, phishing_domains, top_ranks)

        # Stage 1 (URL-only pre-check)
        x_s1 = url_only_dataframe(raw_url)
        s1_legit, s1_phish = get_single_row_probs(models.stage1_model, x_s1)

        # Stage 2 (optional live HTML fetch; otherwise safe non-fetched fallback)
        if fetch_html:
            fetched_ok, payload, _ = fetch_page_html(raw_url, timeout=timeout)
            html_str = payload if fetched_ok else ""
        else:
            fetched_ok = False
            html_str = ""

        s2_row_dict = build_stage2_row(
            raw_url, html_str, fetched_ok, models.full_cols, models.train_medians
        )
        x_s2 = pd.DataFrame([s2_row_dict])[models.full_cols]
        s2_legit, s2_phish = get_single_row_probs(models.stage2_model, x_s2)

        verdict = compute_two_stage_verdict(
            feed_info=feed_info,
            s1_phish_prob=s1_phish,
            s2_phish_prob=s2_phish,
            fetched_ok=fetched_ok,
        )

        rec: dict[str, object] = {
            "url": raw_url,
            "domain": feed_info["domain"],
            "top_1m_rank": feed_info["top_1m_rank"],
            "exact_url_match": feed_info["exact_url_match"],
            "domain_match": feed_info["domain_match"],
            "s1_phish_prob": round(s1_phish, 6),
            "s1_legit_prob": round(s1_legit, 6),
            "fetched_ok": fetched_ok,
            "s2_phish_prob": round(s2_phish, 6),
            "s2_legit_prob": round(s2_legit, 6),
            "risk_level": verdict.risk_level,
            "verdict_headline": verdict.headline,
            "verdict_reason": verdict.reason,
        }

        if has_label:
            rec["true_label"] = int(row["label"])

        if include_shap_top1 and explainer is not None:
            top_driver = explain_stage2_row(explainer, x_s2, models.full_cols, top_n=1)[0]
            rec["top_shap_feature"] = top_driver["feature"]
            rec["top_shap_value"] = round(float(top_driver["shap_value"]), 4)
            rec["top_shap_direction"] = top_driver["direction"]

        records.append(rec)

        if (len(records) % 100 == 0) or (len(records) == total):
            print(f"Processed {len(records)}/{total} URLs...")

    out_df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved batch results ({len(out_df)} rows) to: {output_csv}")
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run two-stage phishing check on a CSV file.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input CSV containing URLs.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "batch_predictions.csv",
        help="Path to save output CSV.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of rows to test.")
    parser.add_argument("--fetch-html", action="store_true", help="Fetch live HTML for Stage 2.")
    parser.add_argument("--timeout", type=float, default=4.0, help="HTTP fetch timeout in seconds.")
    parser.add_argument("--shap-top1", action="store_true", help="Include top-1 SHAP feature per row.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining and overwrite saved models.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_batch(
        input_csv=args.input,
        output_csv=args.output,
        limit=args.limit,
        fetch_html=args.fetch_html,
        timeout=args.timeout,
        include_shap_top1=args.shap_top1,
        force_retrain=args.retrain,
    )


if __name__ == "__main__":
    main()