
import re
import ipaddress
from urllib.parse import urlsplit

import numpy as np


MAX_TEXT_LENGTH = 20000

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+",
    re.IGNORECASE
)

KEYWORD_PATTERNS = {
    "urgency": re.compile(
        r"\b(urgent|immediately|act now|"
        r"limited time|action required)\b",
        re.IGNORECASE
    ),

    "credentials": re.compile(
        r"\b(password|credentials|"
        r"verify your account|confirm your identity|"
        r"security code|login details)\b",
        re.IGNORECASE
    ),

    "threats": re.compile(
        r"\b(suspended|suspension|terminated|"
        r"account locked|account closure)\b",
        re.IGNORECASE
    ),

    "financial": re.compile(
        r"\b(prize|winner|lottery|refund|"
        r"claim your reward|free money)\b",
        re.IGNORECASE
    )
}

FEATURE_NAMES = [
    "urgency",
    "credentials",
    "threats",
    "financial",
    "url_count",
    "http_urls",
    "ip_urls",
    "punycode_urls",
    "userinfo_urls"
]


def extract_urls(text):
    return [
        url.rstrip(".,;!?)")
        for url in URL_PATTERN.findall(text)
    ]


def is_ip_address(hostname):
    try:
        ipaddress.ip_address(hostname)
        return True

    except ValueError:
        return False


def analyze_email_features(text):
    if not isinstance(text, str):
        raise TypeError("Email text must be a string.")

    text = text[:MAX_TEXT_LENGTH]

    features = {
        name: len(pattern.findall(text))
        for name, pattern in KEYWORD_PATTERNS.items()
    }

    urls = extract_urls(text)

    features.update({
        "url_count": len(urls),
        "http_urls": 0,
        "ip_urls": 0,
        "punycode_urls": 0,
        "userinfo_urls": 0
    })

    for url in urls:
        try:
            parsed = urlsplit(url)

            hostname = parsed.hostname or ""

            if parsed.scheme.lower() == "http":
                features["http_urls"] += 1

            if is_ip_address(hostname):
                features["ip_urls"] += 1

            if any(
                part.startswith("xn--")
                for part in hostname.lower().split(".")
            ):
                features["punycode_urls"] += 1

            if "@" in parsed.netloc:
                features["userinfo_urls"] += 1

        except ValueError:
            continue

    return features


def extract_security_features(documents):
    rows = []

    for document in documents:
        features = analyze_email_features(document)

        rows.append([
            features[name]
            for name in FEATURE_NAMES
        ])

    matrix = np.array(
        rows, dtype=float
    ).reshape(-1, len(FEATURE_NAMES))

    # Reduce the influence of extremely high counts.
    return np.log1p(matrix)


def explain_security_features(text):
    features = analyze_email_features(text)

    warning_messages = {
        "urgency":
            "Urgent or time-sensitive language detected.",

        "credentials":
            "Language requesting or discussing credentials.",

        "threats":
            "Account suspension or termination language.",

        "financial":
            "Financial incentive or reward language.",

        "http_urls":
            "Contains links using unencrypted HTTP.",

        "ip_urls":
            "Contains a link using an IP address as its host.",

        "punycode_urls":
            "Contains an internationalized domain requiring review.",

        "userinfo_urls":
            "Contains a link with user information before the host."
    }

    warnings = []

    for feature, message in warning_messages.items():
        if features[feature] > 0:
            warnings.append(message)

    return warnings
