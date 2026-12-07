from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

from config import OPENPHISH_PATH, TOP_1M_PATH, VERIFIED_ONLINE_PATH


def ensure_scheme(raw_url: str, default_scheme: str = "http") -> str:
    cleaned = raw_url.strip()
    if "://" not in cleaned:
        return f"{default_scheme}://{cleaned}"
    return cleaned


def extract_domain(raw_url: str) -> str:
    """Return lowercase hostname without leading 'www.'."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return ""
    parsed = urlparse(ensure_scheme(raw_url))
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def normalize_url(raw_url: str, keep_query: bool = True) -> str:
    """Normalize scheme, host, trailing slash, and optionally query string."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return ""
    parsed = urlparse(ensure_scheme(raw_url))
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    scheme = (parsed.scheme or "http").lower()
    base = f"{scheme}://{host}{path}"
    if keep_query and parsed.query:
        return f"{base}?{parsed.query}"
    return base


def load_threat_intel(
    verified_path: Path = VERIFIED_ONLINE_PATH,
    openphish_path: Path = OPENPHISH_PATH,
    top1m_path: Path = TOP_1M_PATH,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Load known phishing URLs, phishing domains, and Top-1M domain ranks."""
    phishing_urls: set[str] = set()
    phishing_domains: set[str] = set()
    top_ranks: dict[str, int] = {}

    if verified_path.exists():
        v_df = pd.read_csv(verified_path, usecols=lambda c: c in {"url", "online", "verified"})
        if "url" in v_df.columns:
            for raw in v_df["url"].dropna():
                text = str(raw)
                norm_u = normalize_url(text, keep_query=True)
                dom = extract_domain(text)
                if norm_u:
                    phishing_urls.add(norm_u)
                if dom:
                    phishing_domains.add(dom)

    if openphish_path.exists():
        lines = openphish_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            text = line.strip()
            if not text:
                continue
            norm_u = normalize_url(text, keep_query=True)
            dom = extract_domain(text)
            if norm_u:
                phishing_urls.add(norm_u)
            if dom:
                phishing_domains.add(dom)

    if top1m_path.exists():
        t_df = pd.read_csv(top1m_path, header=None, names=["rank", "domain"])
        for rank, dom in zip(t_df["rank"], t_df["domain"]):
            clean_dom = extract_domain(str(dom))
            if clean_dom and clean_dom not in top_ranks:
                top_ranks[clean_dom] = int(rank)

    return phishing_urls, phishing_domains, top_ranks


def lookup_feed_status(
    raw_url: str,
    phishing_urls: set[str],
    phishing_domains: set[str],
    top_ranks: dict[str, int],
    popular_rank_cutoff: int = 100_000,
) -> dict[str, object]:
    """Check threat feeds and Top-1M rank with guardrails against popular-domain false hits."""
    norm_u = normalize_url(raw_url, keep_query=True)
    dom = extract_domain(raw_url)
    rank = top_ranks.get(dom)

    exact_url_match = norm_u in phishing_urls
    is_high_rank_popular = rank is not None and rank <= popular_rank_cutoff
    domain_match = (dom in phishing_domains) and (not is_high_rank_popular or exact_url_match)

    return {
        "normalized_url": norm_u,
        "domain": dom,
        "top_1m_rank": rank,
        "exact_url_match": exact_url_match,
        "domain_match": domain_match,
        "is_high_rank_popular": is_high_rank_popular,
    }