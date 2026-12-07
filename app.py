import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from config import DATASET_PATH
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

st.set_page_config(
    page_title="Two-Stage Phishing Detection & XAI",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_cached_resources():
    models = load_two_stage_models()
    if models is None:
        df = pd.read_csv(DATASET_PATH)
        models = train_two_stage_models(df)
        save_two_stage_models(models)
    explainer = build_tree_explainer(models.stage2_model)
    phishing_urls, phishing_domains, top_ranks = load_threat_intel()
    return models, explainer, phishing_urls, phishing_domains, top_ranks


def detect_url_column(df: pd.DataFrame) -> str | None:
    for candidate in ("url", "URL", "Url", "link", "website"):
        if candidate in df.columns:
            return candidate
    return None


def render_shap_chart(drivers: list[dict[str, object]]) -> None:
    chart_df = pd.DataFrame(drivers)[["feature", "shap_value"]].copy()
    chart_df = chart_df.set_index("feature")
    st.markdown("**SHAP Feature Impact Chart (`+` -> Legitimate [1] | `-` -> Phishing [0])**")
    st.bar_chart(chart_df, horizontal=True)


def run_batch_in_app(
    in_df: pd.DataFrame,
    url_col: str,
    models,
    phishing_urls: set[str],
    phishing_domains: set[str],
    top_ranks: dict[str, int],
    limit: int | None = None,
    fetch_html: bool = True,
    timeout_sec: float = 4.0,
) -> pd.DataFrame:
    working_df = in_df.head(limit).copy() if (limit and limit > 0) else in_df.copy()
    has_label = "label" in working_df.columns
    rows: list[dict[str, object]] = []

    total = len(working_df)
    progress = st.progress(0, text="Running batch inspection...")

    for idx, (_, row) in enumerate(working_df.iterrows(), start=1):
        raw_url = str(row[url_col]).strip()
        if not raw_url:
            progress.progress(min(idx / max(1, total), 1.0), text=f"Processed {idx}/{total}...")
            continue

        feed_info = lookup_feed_status(raw_url, phishing_urls, phishing_domains, top_ranks)
        x_s1 = url_only_dataframe(raw_url)
        s1_legit, s1_phish = get_single_row_probs(models.stage1_model, x_s1)

        if fetch_html:
            fetched_ok, payload, _ = fetch_page_html(raw_url, timeout=timeout_sec)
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
            "s1_phish_prob": round(s1_phish, 4),
            "s1_legit_prob": round(s1_legit, 4),
            "fetched_ok": fetched_ok,
            "s2_phish_prob": round(s2_phish, 4),
            "s2_legit_prob": round(s2_legit, 4),
            "risk_level": verdict.risk_level,
            "verdict_headline": verdict.headline,
        }
        if has_label:
            rec["true_label"] = int(row["label"])

        rows.append(rec)
        progress.progress(min(idx / max(1, total), 1.0), text=f"Processed {idx}/{total}...")

    progress.empty()
    return pd.DataFrame(rows)


def main() -> None:
    st.title("🛡️ Two-Stage Phishing URL Detector & SHAP Explainer (v2.0)")
    st.caption("Label Convention: 0 = Phishing (አደገኛ) | 1 = Legitimate (ታማኝ)")

    models, explainer, phishing_urls, phishing_domains, top_ranks = get_cached_resources()

    with st.sidebar:
        st.header("Inspection Settings")
        run_stage2 = st.checkbox("Run Stage 2 (Live HTML + 50 Features + SHAP)", value=True)
        timeout_sec = st.slider(
            "HTTP Fetch Timeout (seconds)", min_value=2.0, max_value=12.0, value=5.0, step=1.0
        )
        top_k_shap = st.slider("Top SHAP Features to Display", min_value=3, max_value=10, value=5)
        st.markdown("---")
        st.markdown(
            f"**Loaded Feeds:**\n"
            f"- Phishing URLs: `{len(phishing_urls):,}`\n"
            f"- Phishing Domains: `{len(phishing_domains):,}`\n"
            f"- Top-1M Domains: `{len(top_ranks):,}`"
        )

    tab_single, tab_batch = st.tabs(["🔍 Single URL Inspector", "📄 Batch CSV Upload"])

    with tab_single:
        url_input = st.text_input(
            "Enter a URL to inspect",
            value="https://www.python.org",
            placeholder="https://example.com/login",
        ).strip()

        if st.button("Analyze URL", type="primary"):
            if not url_input:
                st.warning("Please enter a valid URL first.")
                return

            feed_info = lookup_feed_status(url_input, phishing_urls, phishing_domains, top_ranks)
            x_s1 = url_only_dataframe(url_input)
            s1_legit, s1_phish = get_single_row_probs(models.stage1_model, x_s1)

            st.subheader("1. Stage 1 Pre-Check (URL Structure & Threat Feeds — No Page Fetch)")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Domain", feed_info["domain"] or "(none)")
            c2.metric(
                "Top-1M Rank",
                str(feed_info["top_1m_rank"]) if feed_info["top_1m_rank"] else "Not in Top-1M",
            )
            c3.metric("Stage 1 Phishing (0)", f"{s1_phish:.4f}")
            c4.metric("Stage 1 Legitimate (1)", f"{s1_legit:.4f}")

            st.write(
                f"Feed Matches -> Exact URL: `{feed_info['exact_url_match']}` | "
                f"Filtered Domain: `{feed_info['domain_match']}`"
            )

            if run_stage2:
                st.subheader("2. Stage 2 Deep Inspection & SHAP Explanations")
                with st.spinner("Fetching page HTML and computing SHAP values..."):
                    fetched_ok, payload, final_url = fetch_page_html(url_input, timeout=timeout_sec)
                    if fetched_ok:
                        st.info(f"Fetched live HTML from `{final_url}` ({len(payload):,} characters).")
                        row_dict = build_stage2_row(
                            url_input, payload, True, models.full_cols, models.train_medians
                        )
                    else:
                        st.warning(f"Live HTML fetch skipped/failed (`{payload}`). Using safe fallback.")
                        row_dict = build_stage2_row(
                            url_input, "", False, models.full_cols, models.train_medians
                        )

                    x_s2 = pd.DataFrame([row_dict])[models.full_cols]
                    s2_legit, s2_phish = get_single_row_probs(models.stage2_model, x_s2)
                    drivers = explain_stage2_row(explainer, x_s2, models.full_cols, top_n=top_k_shap)

                m1, m2, m3 = st.columns(3)
                m1.metric("Stage 2 Phishing (0)", f"{s2_phish:.4f}")
                m2.metric("Stage 2 Legitimate (1)", f"{s2_legit:.4f}")
                m3.metric("Live HTML Fetched", "Yes" if fetched_ok else "No (Fallback)")

                shap_df = pd.DataFrame(drivers)
                st.dataframe(shap_df, use_container_width=True, hide_index=True)
                render_shap_chart(drivers)

                verdict = compute_two_stage_verdict(
                    feed_info=feed_info,
                    s1_phish_prob=s1_phish,
                    s2_phish_prob=s2_phish,
                    fetched_ok=fetched_ok,
                )
                st.subheader("3. Final Risk Verdict")
                if verdict.risk_level == "HIGH RISK":
                    st.error(f"**{verdict.risk_level} — {verdict.headline}**\n\n{verdict.reason}")
                elif verdict.risk_level == "LOW RISK":
                    st.success(f"**{verdict.risk_level} — {verdict.headline}**\n\n{verdict.reason}")
                else:
                    st.warning(f"**{verdict.risk_level} — {verdict.headline}**\n\n{verdict.reason}")

    with tab_batch:
        st.subheader("Batch CSV URL Checker")
        st.write(
            "Upload a CSV file containing URLs (`url` or `URL` column) to run two-stage checks and export results."
        )

        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        col_a, col_b = st.columns(2)
        batch_limit = col_a.number_input(
            "Max rows to process (0 = all)", min_value=0, max_value=10000, value=100, step=50
        )
        batch_fetch_html = col_b.checkbox("Fetch live HTML during batch run (slower)", value=True)

        if uploaded_file is not None:
            in_df = pd.read_csv(uploaded_file)
            url_col = detect_url_column(in_df)
            if url_col is None:
                st.error(
                    f"Could not find a URL column in uploaded CSV. Columns found: {list(in_df.columns)}"
                )
            else:
                st.info(f"Detected URL column: `{url_col}` ({len(in_df):,} rows in file).")
                if st.button("Run Batch Analysis", type="primary"):
                    limit_val = int(batch_limit) if int(batch_limit) > 0 else None
                    with st.spinner("Analyzing batch URLs..."):
                        res_df = run_batch_in_app(
                            in_df=in_df,
                            url_col=url_col,
                            models=models,
                            phishing_urls=phishing_urls,
                            phishing_domains=phishing_domains,
                            top_ranks=top_ranks,
                            limit=limit_val,
                            fetch_html=batch_fetch_html,
                            timeout_sec=timeout_sec,
                        )

                    st.success(f"Completed batch analysis on {len(res_df):,} URLs.")
                    if "risk_level" in res_df.columns:
                        st.markdown("**Risk Level Summary**")
                        st.dataframe(
                            res_df["risk_level"]
                            .value_counts()
                            .rename_axis("risk_level")
                            .reset_index(name="count"),
                            hide_index=True,
                        )

                    st.dataframe(res_df, use_container_width=True, hide_index=True)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Batch Results CSV",
                        data=csv_bytes,
                        file_name="two_stage_batch_results.csv",
                        mime="text/csv",
                    )


if __name__ == "__main__":
    main()