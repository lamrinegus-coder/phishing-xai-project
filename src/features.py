import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

from config import COMMON_TLD_PROB, URL_ONLY_COLS
from feeds import ensure_scheme, extract_domain

IPV4_PATTERN = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
HEX_ESCAPE_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")
MAX_HTML_BYTES = 2 * 1024 * 1024  # 2 MB limit

HTML_LIVE_COLS: list[str] = [
    "LineOfCode",
    "LargestLineLength",
    "NoOfImage",
    "NoOfJS",
    "NoOfCSS",
    "NoOfSelfRef",
    "NoOfExternalRef",
    "HasPasswordField",
    "HasSubmitButton",
    "HasSocialNet",
]

STAGE2_LIVE_COLS: list[str] = list(dict.fromkeys([*URL_ONLY_COLS, *HTML_LIVE_COLS]))


def _is_unsafe_host(hostname: str) -> bool:
    """Block localhost, private, loopback, link-local, multicast, and reserved IPs."""
    host = (hostname or "").strip().lower().strip(".")
    if not host or host == "localhost" or host.endswith(".localhost"):
        return True

    # If hostname is already an IP literal
    try:
        ip_obj = ipaddress.ip_address(host)
        return (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )
    except ValueError:
        pass

    # Resolve DNS and verify all returned IPs are safe
    try:
        addr_info = socket.getaddrinfo(host, None)
        if not addr_info:
            return True
        for item in addr_info:
            ip_str = item[4][0].split("%")[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                return True
    except OSError:
        return True

    return False


def _validate_url_for_fetch(raw_url: str) -> tuple[bool, str, str]:
    """Validate scheme and target host against SSRF before making network calls."""
    candidate = ensure_scheme(raw_url.strip(), default_scheme="https")
    parsed = urlparse(candidate)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return False, f"Blocked scheme: {scheme or 'none'}", candidate

    hostname = parsed.hostname or ""
    if _is_unsafe_host(hostname):
        return False, f"Blocked unsafe/private host: {hostname}", candidate

    return True, "", candidate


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


def fetch_page_html(
    raw_url: str,
    timeout: float = 5.0,
    max_redirects: int = 5,
    max_bytes: int = MAX_HTML_BYTES,
) -> tuple[bool, str, str]:
    """Safely fetch HTML with SSRF checks, redirect validation, and byte cap."""
    ok, reason, current_url = _validate_url_for_fetch(raw_url)
    if not ok:
        return False, reason, current_url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }

    try:
        for _ in range(max_redirects + 1):
            resp = requests.get(
                current_url,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
            try:
                if resp.is_redirect or resp.is_permanent_redirect:
                    location = resp.headers.get("Location")
                    if not location:
                        return False, "Redirect without Location header", current_url
                    next_url = urljoin(current_url, location)
                    ok_next, reason_next, validated_next = _validate_url_for_fetch(next_url)
                    if not ok_next:
                        return False, reason_next, validated_next
                    current_url = validated_next
                    continue

                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "").lower()

                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in resp.iter_content(chunk_size=16384):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        return False, f"Response exceeded {max_bytes} bytes", current_url
                    chunks.append(chunk)

                html_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
                if "text/html" not in content_type and "<html" not in html_text.lower():
                    return False, f"Non-HTML response ({content_type or 'unknown'})", current_url
                return True, html_text, current_url
            finally:
                resp.close()

        return False, f"Exceeded max redirects ({max_redirects})", current_url
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", current_url


def build_stage2_row(
    raw_url: str,
    html: str,
    fetched_ok: bool,
    stage2_cols: list[str],
    train_medians: pd.Series,
) -> dict[str, float | int]:
    """Construct aligned Stage-2 features using URL features + live HTML features."""
    row: dict[str, float | int] = {}
    url_feats = extract_url_features(raw_url)

    for col in stage2_cols:
        if col in url_feats:
            row[col] = url_feats[col]
        elif col in HTML_LIVE_COLS:
            row[col] = 0
        elif col in train_medians.index:
            row[col] = float(train_medians[col])
        else:
            row[col] = 0.0

    if not fetched_ok or not html:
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