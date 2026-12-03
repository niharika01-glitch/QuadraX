import re
from urllib.parse import urlparse
import tldextract

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure", "account", "banking",
    "confirm", "kyc", "upi", "refund", "urgent", "suspended", "wallet", "free"
]

def extract_url_features(url: str) -> dict:
    """Extracts lexical and structural features from a URL."""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    ext = tldextract.extract(url)
    hostname = parsed.netloc
    path = parsed.path

    # Check if IP address is used instead of domain name
    has_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname.split(":")[0]) else 0

    # Count suspicious keywords
    lower_url = url.lower()
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_at": url.count("@"),
        "num_question": url.count("?"),
        "num_equals": url.count("="),
        "num_slashes": url.count("/"),
        "num_digits": sum(c.isdigit() for c in url),
        "is_https": 1 if parsed.scheme == "https" else 0,
        "has_ip_address": has_ip,
        "subdomain_count": len(ext.subdomain.split(".")) if ext.subdomain else 0,
        "suspicious_keyword_count": keyword_hits,
        "has_punycode": 1 if "xn--" in hostname else 0,
    }
    return features

# Human-readable labels for SHAP explanations
FEATURE_LABELS = {
    "url_length": "Unusually long URL length",
    "hostname_length": "Long domain/host name",
    "path_length": "Deep or lengthy URL path",
    "num_dots": "Excessive dots/subdomains",
    "num_hyphens": "Hyphens used in domain (common in spoofing)",
    "num_at": "Contains '@' symbol (redirects browser)",
    "num_question": "Multiple query parameters",
    "num_equals": "Multiple key-value parameters",
    "num_slashes": "Excessive directory depth ('/')",
    "num_digits": "High number of digits in URL",
    "is_https": "HTTPS encryption status",
    "has_ip_address": "Raw IP address used instead of domain",
    "subdomain_count": "Multiple nested subdomains",
    "suspicious_keyword_count": "Contains high-risk phishing keywords (e.g., verify, kyc, login)",
    "has_punycode": "Punycode/homograph characters detected",
}