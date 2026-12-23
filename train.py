
from pathlib import Path
from time import perf_counter
import json

import joblib
import pandas as pd
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from email_features import (
    extract_security_features,
    MAX_TEXT_LENGTH
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "phishing_emails.csv"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42


def load_dataset():
    df = pd.read_csv(
        DATA_PATH,
        usecols=["Email Text", "Email Type"]
    )

    print(f"Original dataset size: {len(df):,}")

    df = df.dropna().copy()

    df["label"] = df["Email Type"].map({
        "Safe Email": 0,
        "Phishing Email": 1
    })

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df["text"] = (
        df["Email Text"]
        .str.slice(0, MAX_TEXT_LENGTH)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )

    df = df[df["text"] != ""]

    label_counts = df.groupby(
        "text"
    )["label"].nunique()

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    df = df[~df["text"].isin(conflicting_texts)]
    df = df.drop_duplicates(subset=["text"])

    print(f"Cleaned dataset size: {len(df):,}")

    return df


def create_vectorizer():
    return TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )


def create_model(enhanced=False):
    if enhanced:
        features = FeatureUnion([
            ("tfidf", create_vectorizer()),

            (
                "security_features",
                FunctionTransformer(
                    extract_security_features,
                    validate=False
                )
            )
        ])

    else:
        features = create_vectorizer()

    return Pipeline([
        ("features", features),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )
    ])


def calculate_metrics(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(
            y_true, predictions
        )),

        "precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),

        "recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),

        "f1": float(f1_score(
            y_true, predictions, zero_division=0
        )),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_val,
    y_val
):
    print(f"\nTraining {name}...")

    start = perf_counter()

    model.fit(X_train, y_train)

    elapsed = perf_counter() - start

    predictions = model.predict(X_val)

    metrics = calculate_metrics(
        y_val, predictions
    )

    metrics["model"] = name
    metrics["training_time"] = elapsed

    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

    return metrics


def train_phishguard():
    df = load_dataset()

    X = df["text"]
    y = df["label"]

    X_remaining, X_test, y_remaining, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.15,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_remaining,
            y_remaining,
            test_size=15 / 85,
            random_state=RANDOM_STATE,
            stratify=y_remaining
        )
    )

    print(f"\nTraining examples: {len(X_train):,}")
    print(f"Validation examples: {len(X_val):,}")
    print(f"Reserved test examples: {len(X_test):,}")

    candidates = {
        "Text-only Logistic Regression":
            create_model(enhanced=False),

        "Enhanced Logistic Regression":
            create_model(enhanced=True)
    }

    results = []

    for name, model in candidates.items():
        metrics = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_val,
            y_val
        )

        results.append(metrics)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by=["f1", "recall"],
        ascending=False
    )

    print("\nVALIDATION COMPARISON")

    print(comparison[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_negatives",
            "training_time"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    ))

    best_name = comparison.iloc[0]["model"]

    print(f"\nSelected model: {best_name}")

    # Retrain the selected model using both
    # the training and validation examples.
    final_model = create_model(
        enhanced=(
            best_name == "Enhanced Logistic Regression"
        )
    )

    final_model.fit(X_remaining, y_remaining)

    # Evaluate on the previously reserved test set.
    predictions = final_model.predict(X_test)

    final_metrics = calculate_metrics(
        y_test, predictions
    )

    print("\nFINAL HELD-OUT TEST RESULTS")

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

    print(json.dumps(final_metrics, indent=2))

    metadata = {
        "model_name": best_name,
        "dataset_size": len(df),
        "training_size": len(X_remaining),
        "test_size": len(X_test),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "validation_results": results,
        "test_metrics": final_metrics
    }

    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(
        final_model,
        MODEL_DIR / "phishguard.joblib"
    )

    with open(
        MODEL_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    print("\nModel saved successfully.")
    print("Evaluation metrics saved successfully.")


if __name__ == "__main__":
    train_phishguard()
