from dataclasses import dataclass


@dataclass
class TwoStageVerdict:
    risk_level: str
    headline: str
    reason: str


def compute_two_stage_verdict(
    feed_info: dict[str, object],
    s1_phish_prob: float,
    s2_phish_prob: float,
    fetched_ok: bool,
) -> TwoStageVerdict:
    """Combine Stage 1 pre-check signals and Stage 2 full-feature result into a verdict."""
    exact_match = bool(feed_info.get("exact_url_match", False))
    domain_match = bool(feed_info.get("domain_match", False))
    top_rank = feed_info.get("top_1m_rank")

    if exact_match or domain_match:
        match_type = "exact URL" if exact_match else "domain"
        return TwoStageVerdict(
            risk_level="HIGH RISK",
            headline="Known Phishing Threat Match",
            reason=f"Matched threat intelligence feed ({match_type} match).",
        )

    if not fetched_ok:
        if s2_phish_prob >= 0.5:
            return TwoStageVerdict(
                risk_level="HIGH RISK",
                headline="Unreachable Host + Phishing Signals",
                reason=(
                    f"Live page could not be fetched and Stage-2 phishing probability "
                    f"is {s2_phish_prob:.2f} (label=0)."
                ),
            )
        return TwoStageVerdict(
            risk_level="MODERATE RISK",
            headline="Unreachable Host — Incomplete Page Evidence",
            reason=(
                f"Live page could not be fetched; Stage-2 phishing probability is "
                f"{s2_phish_prob:.2f} without live HTML confirmation."
            ),
        )

    # Live HTML was fetched successfully
    if s2_phish_prob < 0.30:
        rank_note = f" (Top-1M rank #{top_rank})" if top_rank is not None else ""
        skew_note = (
            " Note: Stage-1 URL-only pre-check was high due to live URL feature skew."
            if s1_phish_prob >= 0.70
            else ""
        )
        return TwoStageVerdict(
            risk_level="LOW RISK",
            headline="Likely Legitimate (label=1)",
            reason=(
                f"Stage-2 phishing probability is low ({s2_phish_prob:.2f}) after "
                f"inspecting live HTML{rank_note}.{skew_note}"
            ),
        )

    if s2_phish_prob >= 0.70:
        return TwoStageVerdict(
            risk_level="HIGH RISK",
            headline="Likely Phishing (label=0)",
            reason=(
                f"Stage-2 phishing probability is high ({s2_phish_prob:.2f}) after "
                f"inspecting live HTML and URL features."
            ),
        )

    return TwoStageVerdict(
        risk_level="MODERATE RISK",
        headline="Mixed / Borderline Signals",
        reason=(
            f"Stage-2 phishing probability is {s2_phish_prob:.2f}; review top SHAP "
            f"drivers before trusting the URL."
        ),
    )