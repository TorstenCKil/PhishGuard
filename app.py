
import pandas as pd
import streamlit as st

from predictor import (
    load_model,
    predict_email,
    analyze_sender
)

from email_features import MAX_TEXT_LENGTH


st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def get_model():
    return load_model()


def display_contributions(items, empty_message):
    if not items:
        st.caption(empty_message)
        return

    for item in items:
        feature = item["feature"]
        contribution = item["contribution"]

        st.text(
            f"{feature}: {contribution:+.3f}"
        )


st.title("🛡️ PhishGuard")

st.caption(
    "Machine Learning-Powered Phishing Email Detector"
)

st.info(
    "Educational security tool. Use fictional "
    "emails without personal information. "
    "If hosted online, submitted text is processed "
    "by the hosting server."
)

try:
    model, metadata = get_model()

except Exception:
    st.error(
        "The trained model could not be loaded. "
        "Run train.py with the project's Python "
        "environment first."
    )
    st.stop()


metrics = metadata["test_metrics"]

with st.sidebar:
    st.header("Model Performance")

    st.caption(metadata["model_name"])

    st.metric(
        "Test accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    st.metric(
        "Phishing precision",
        f"{metrics['precision']:.2%}"
    )

    st.metric(
        "Phishing recall",
        f"{metrics['recall']:.2%}"
    )

    st.metric(
        "Phishing F1 score",
        f"{metrics['f1']:.2%}"
    )

    st.divider()

    st.write(
        f"Dataset: {metadata['dataset_size']:,} emails"
    )

    st.write(
        f"Test set: {metadata['test_size']:,} emails"
    )

    st.caption(
        "Results apply to the project's held-out dataset."
    )

    st.divider()

    st.subheader("Project")

    st.markdown(
        "[View source code on GitHub]"
        "(https://github.com/zeshable/PhishGuard)"
    )


analyzer_tab, evaluation_tab = st.tabs([
    "Email Analyzer",
    "Model Evaluation"
])


with analyzer_tab:

    with st.form("email_analysis"):

        st.subheader("Email Input")

        sender = st.text_input(
            "Sender address (optional)",
            placeholder="sender@example.com",
            max_chars=320
        )

        reply_to = st.text_input(
            "Reply-To address (optional)",
            placeholder="reply@example.com",
            max_chars=320
        )

        email = st.text_area(
            "Email subject and body",
            height=220,
            max_chars=MAX_TEXT_LENGTH,
            placeholder="Paste a fictional email here..."
        )

        submitted = st.form_submit_button(
            "Analyze Email",
            type="primary",
            use_container_width=True
        )

    if submitted:
        try:
            result = predict_email(model, email)

            sender_result = analyze_sender(
                sender,
                reply_to
            )

            probability = result[
                "phishing_probability"
            ]

            st.divider()
            st.header("Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Estimated phishing probability",
                    f"{probability:.1%}"
                )

            with col2:
                if result["prediction"] == 1:
                    st.error("Potential Phishing")
                else:
                    st.success("Likely Legitimate")

            st.progress(probability)

            st.caption(
                "Model probability is an estimate "
                "and is not a verified real-world "
                "risk probability."
            )

            st.subheader("Security Warning Signs")

            warnings = result["warnings"]

            if warnings:
                for warning in warnings:
                    st.warning(warning)
            else:
                st.info(
                    "No supported warning signs detected. "
                    "This does not guarantee email safety."
                )

            st.subheader("URL Analysis")

            features = result["security_features"]

            url1, url2, url3 = st.columns(3)

            url1.metric(
                "Total URLs",
                features["url_count"]
            )

            url2.metric(
                "HTTP URLs",
                features["http_urls"]
            )

            url3.metric(
                "IP-based URLs",
                features["ip_urls"]
            )

            st.caption(
                "Links are inspected as text. "
                "No external URLs are opened."
            )

            if sender or reply_to:
                st.subheader("Sender Analysis")

                sender_domain = (
                    sender_result["sender_domain"]
                    or "Unavailable"
                )

                reply_domain = (
                    sender_result["reply_to_domain"]
                    or "Unavailable"
                )

                st.text(
                    f"Sender domain: {sender_domain}"
                )

                st.text(
                    f"Reply-To domain: {reply_domain}"
                )

                for warning in sender_result["warnings"]:
                    st.warning(warning)

                st.caption(
                    "Domain comparison cannot authenticate "
                    "the sender or verify SPF, DKIM or DMARC."
                )

            st.subheader("Why the Model Made This Prediction")

            explanation = result["explanation"]

            positive_col, negative_col = st.columns(2)

            with positive_col:
                st.markdown("**Toward phishing**")

                display_contributions(
                    explanation["phishing_indicators"],
                    "No positive features found."
                )

            with negative_col:
                st.markdown("**Toward legitimate**")

                display_contributions(
                    explanation["legitimate_indicators"],
                    "No negative features found."
                )

            st.caption(
                "Values represent contributions to the "
                "model's log-odds score."
            )

            st.subheader("Recommended Action")

            if result["prediction"] == 1:
                st.error(
                    "Avoid clicking links or opening "
                    "attachments. Verify the sender "
                    "through an independent channel."
                )
            else:
                st.info(
                    "Remain cautious and independently "
                    "verify unexpected requests for "
                    "money or sensitive information."
                )

        except ValueError as error:
            st.warning(str(error))

        except Exception:
            st.error(
                "Unable to analyze the email. "
                "Please try again."
            )


with evaluation_tab:
    st.header("Machine Learning Evaluation")

    st.write(
        "The final model was selected using validation "
        "performance and evaluated on a reserved test set."
    )

    st.subheader("Validation Model Comparison")

    comparison = pd.DataFrame(
        metadata["validation_results"]
    )

    display_columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_negatives"
    ]

    st.dataframe(
        comparison[display_columns].style.format({
            "accuracy": "{:.2%}",
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1": "{:.2%}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Final Test Confusion Matrix")

    matrix = pd.DataFrame(
        [
            [
                metrics["true_negatives"],
                metrics["false_positives"]
            ],
            [
                metrics["false_negatives"],
                metrics["true_positives"]
            ]
        ],

        index=[
            "Actual Legitimate",
            "Actual Phishing"
        ],

        columns=[
            "Predicted Legitimate",
            "Predicted Phishing"
        ]
    )

    st.dataframe(
        matrix,
        use_container_width=True
    )

    st.subheader("Security Limitations")

    st.markdown("""
- Dataset labels may include general spam.
- Results may differ on modern or unfamiliar phishing campaigns.
- The model does not scan attachments or visit URLs.
- Sender authentication is not independently verified.
- Predictions can contain false positives and false negatives.
- A legitimate classification does not establish email safety.
    """)


st.divider()

st.caption(
    "PhishGuard | Cybersecurity Portfolio Project"
)
