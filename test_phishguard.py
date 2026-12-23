
import pytest

from email_features import (
    analyze_email_features,
    extract_urls,
    extract_security_features,
    explain_security_features
)

from predictor import (
    normalize_email,
    analyze_sender,
    load_model,
    predict_email
)


@pytest.fixture(scope="module")
def trained_model():
    model, metadata = load_model()
    return model


def test_detects_urgency():
    result = analyze_email_features(
        "Urgent! Act now."
    )

    assert result["urgency"] == 2


def test_detects_credential_requests():
    result = analyze_email_features(
        "Verify your account and password."
    )

    assert result["credentials"] == 2


def test_extracts_urls():
    urls = extract_urls(
        "Visit https://example.com for information."
    )

    assert urls == ["https://example.com"]


def test_detects_ip_based_http_url():
    result = analyze_email_features(
        "Visit http://192.0.2.10/login immediately."
    )

    assert result["url_count"] == 1
    assert result["http_urls"] == 1
    assert result["ip_urls"] == 1


def test_detects_punycode_domain():
    result = analyze_email_features(
        "Visit https://xn--bcher-kva.example/"
    )

    assert result["punycode_urls"] == 1


def test_security_feature_dimensions():
    matrix = extract_security_features([
        "Regular meeting tomorrow.",
        "Urgent! Verify your account."
    ])

    assert matrix.shape == (2, 9)


def test_explains_security_warnings():
    warnings = explain_security_features(
        "Urgent! Your account has been suspended."
    )

    assert len(warnings) >= 2


def test_normalizes_email_text():
    result = normalize_email(
        "  HELLO    WORLD  "
    )

    assert result == "hello world"


def test_rejects_empty_email():
    with pytest.raises(ValueError):
        normalize_email("   ")


def test_rejects_oversized_email():
    with pytest.raises(ValueError):
        normalize_email("a" * 20001)


def test_detects_sender_domain_mismatch():
    result = analyze_sender(
        "support@bank.example",
        "support@unrelated.example"
    )

    assert len(result["warnings"]) == 1


def test_matching_sender_domains():
    result = analyze_sender(
        "support@bank.example",
        "billing@bank.example"
    )

    assert result["warnings"] == []


def test_model_prediction(trained_model):
    result = predict_email(
        trained_model,
        "Urgent! Verify your password immediately."
    )

    assert result["prediction"] in [0, 1]

    assert 0 <= result["phishing_probability"] <= 1

    assert "explanation" in result


def test_model_explanation(trained_model):
    result = predict_email(
        trained_model,
        "Urgent! Verify your account and password."
    )

    explanation = result["explanation"]

    assert explanation["phishing_indicators"]

    for item in explanation["phishing_indicators"]:
        assert item["contribution"] > 0

    for item in explanation["legitimate_indicators"]:
        assert item["contribution"] < 0
