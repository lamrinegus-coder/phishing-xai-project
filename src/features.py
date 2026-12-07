import re
from urllib.parse import urlparse
import pandas as pd
import requests

from config import COMMON_TLD_PROB, URL_ONLY_COLS
from feeds import ensure_scheme, extract_domain

IPV4_PATTERN = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
HEX_ESCAPE_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")


def extract_url_features(raw_url: str) -> dict[str, float | int]:
    """Extract the 20 URL-structure features directly from a URL string."""
    url = raw_url.strip()
    parsed = urlparse(ensure_scheme(url, default_scheme="http"))
    host = (parsed.hostname or "").lower().strip(".")

    is_ip = 1 if IPV4_PATTERN.match(host) else 0
    parts = [p for p in host.split(".") if p]

    if is_ip:
        tld_len = 0
        tld_prob = 0.0
        no_of_subdomain = 0
    else:
        tld = parts[-1] if len(parts) >= 2 else ""
        tld_len = len(tld)
        tld_prob = COMMON_TLD_PROB.get(tld, 0.01)
        no_of_subdomain = max(0, len(parts) - 2)

    url_len = len(url)
    domain_len = len(host)

    hex_matches = HEX_ESCAPE_PATTERN.findall(url)
    no_of_obfuscated_char = len(hex_matches) * 3
    has_obfuscation = 1 if no_of_obfuscated_char > 0 else 0
    obfuscation_ratio = (no_of_obfuscated_char / url_len) if url_len > 0 else 0.0

    letters = sum(1 for c in url if c.isalpha())
    digits = sum(1 for c in url if c.isdigit())
    equals_cnt = url.count("=")
    qmark_cnt = url.count("?")
    amp_cnt = url.count("&")
    other_special = sum(1 for c in url if not c.isalnum() and c not in {"=", "?", "&"})
    total_special = equals_cnt + qmark_cnt + amp_cnt + other_special

    letter_ratio = (letters / url_len) if url_len > 0 else 0.0
    digit_ratio = (digits / url_len) if url_len > 0 else 0.0
    special_ratio = (total_special / url_len) if url_len > 0 else 0.0
    url_char_prob = round(max(0.01, min(0.10, 0.06 - (special_ratio * 0.05))), 5)
    is_https = 1 if (parsed.scheme or "").lower() == "https" else 0

    return {
        "URLLength": url_len,
        "DomainLength": domain_len,
        "IsDomainIP": is_ip,
        "TLDLegitimateProb": tld_prob,
        "URLCharProb": url_char_prob,
        "TLDLength": tld_len,
        "NoOfSubDomain": no_of_subdomain,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": no_of_obfuscated_char,
        "ObfuscationRatio": round(obfuscation_ratio, 6),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": round(letter_ratio, 6),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": round(digit_ratio, 6),
        "NoOfEqualsInURL": equals_cnt,
        "NoOfQMarkInURL": qmark_cnt,
        "NoOfAmpersandInURL": amp_cnt,
        "NoOfOtherSpecialCharsInURL": other_special,
        "SpacialCharRatioInURL": round(special_ratio, 6),
        "IsHTTPS": is_https,
    }


def fetch_page_html(raw_url: str, timeout: float = 5.0) -> tuple[bool, str, str]:
    """Safely fetch HTML from a URL. Returns (success, html_or_reason, final_url)."""
    candidate = ensure_scheme(raw_url, default_scheme="https")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(candidate, headers=headers, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "<html" not in resp.text.lower():
            return False, f"Non-HTML response ({content_type or 'unknown'})", str(resp.url)
        return True, resp.text, str(resp.url)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", candidate


def build_stage2_row(
    raw_url: str,
    html: str,
    fetched_ok: bool,
    full_cols: list[str],
    train_medians: pd.Series,
) -> dict[str, float | int]:
    """Construct all 50 Stage-2 features using URL features + live HTML when available."""
    row: dict[str, float | int] = {col: float(train_medians[col]) for col in full_cols}

    # Overwrite with exact 20 URL-only features
    url_feats = extract_url_features(raw_url)
    for key, val in url_feats.items():
        if key in row:
            row[key] = val

    # If the page could not be fetched, avoid inflating legitimacy via similarity/page medians
    if not fetched_ok or not html:
        for col in ("URLSimilarityIndex", "LineOfCode", "LargestLineLength", "NoOfSelfRef", "NoOfImage"):
            if col in row:
                row[col] = 0.0
        return row

    target_host = extract_domain(raw_url)
    lines = html.splitlines()

    img_tags = re.findall(r"<img\b[^>]*>", html, flags=re.IGNORECASE)
    script_tags = re.findall(r"<script\b[^>]*>", html, flags=re.IGNORECASE)
    css_tags = re.findall(r"<link\b[^>]*stylesheet[^>]*>", html, flags=re.IGNORECASE)
    form_tags = re.findall(r"<form\b[^>]*>", html, flags=re.IGNORECASE)
    password_inputs = re.findall(
        r"<input\b[^>]*type\s*=\s*['\"]?password['\"]?[^>]*>",
        html,
        flags=re.IGNORECASE,
    )
    hrefs = re.findall(r"""href\s*=\s*['"]([^'"]+)['"]""", html, flags=re.IGNORECASE)

    self_ref = 0
    ext_ref = 0
    for href in hrefs:
        cleaned = href.strip()
        if not cleaned or cleaned.startswith("#") or cleaned.lower().startswith("javascript:"):
            continue
        if cleaned.startswith("/"):
            self_ref += 1
        else:
            href_dom = extract_domain(cleaned)
            if not href_dom or href_dom == target_host:
                self_ref += 1
            else:
                ext_ref += 1

    html_lower = html.lower()
    social_tokens = ("facebook.com", "twitter.com", "x.com", "linkedin.com", "instagram.com")

    html_features: dict[str, float | int] = {
        "LineOfCode": len(lines),
        "LargestLineLength": max((len(ln) for ln in lines), default=0),
        "NoOfImage": len(img_tags),
        "NoOfJS": len(script_tags),
        "NoOfCSS": len(css_tags),
        "NoOfSelfRef": self_ref,
        "NoOfExternalRef": ext_ref,
        "HasPasswordField": 1 if password_inputs else 0,
        "HasSubmitButton": 1 if form_tags else 0,
        "HasSocialNet": 1 if any(tok in html_lower for tok in social_tokens) else 0,
    }
    for key, val in html_features.items():
        if key in row:
            row[key] = val

    return row


def url_only_dataframe(raw_url: str) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(raw_url)])[URL_ONLY_COLS]