import hashlib
import logging
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "phishing_emails.csv"
MODEL_PATH = BASE_DIR / "models" / "phishguard.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

DATASET_URL = (
    "https://huggingface.co/datasets/zefang-liu/"
    "phishing-email-dataset/resolve/"
    "58597b0594a380409a81e7f7537da30a666577b1/"
    "Phishing_Email.csv"
)

EXPECTED_SHA256 = (
    "18ef4fff1acb8986f0ab01e83ede602542"
    "0c829656af5a377560fce17e153b97"
)

MAX_DOWNLOAD_SIZE = 60 * 1024 * 1024

logger = logging.getLogger(__name__)


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)

    return sha256.hexdigest()


def download_dataset():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        if calculate_file_hash(DATA_PATH) == EXPECTED_SHA256:
            return False

        raise RuntimeError("Existing dataset failed integrity verification.")

    temporary_path = DATA_PATH.with_suffix(".csv.part")

    request = Request(
        DATASET_URL,
        headers={"User-Agent": "PhishGuard/1.0"}
    )

    total_bytes = 0

    try:
        with urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as file:
                while chunk := response.read(1024 * 1024):
                    total_bytes += len(chunk)

                    if total_bytes > MAX_DOWNLOAD_SIZE:
                        raise RuntimeError(
                            "Dataset exceeded the allowed download size."
                        )

                    file.write(chunk)

        if calculate_file_hash(temporary_path) != EXPECTED_SHA256:
            raise RuntimeError("Downloaded dataset failed integrity verification.")

        temporary_path.replace(DATA_PATH)

        return True

    finally:
        temporary_path.unlink(missing_ok=True)


@st.cache_resource(show_spinner="Preparing the PhishGuard model...")
def initialize_model():
    if MODEL_PATH.is_file() and METRICS_PATH.is_file():
        return True

    downloaded_dataset = download_dataset()

    try:
        environment = os.environ.copy()

        environment["OMP_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["NUMEXPR_NUM_THREADS"] = "1"

        subprocess.run(
            [sys.executable, "-u", str(BASE_DIR / "train.py")],
            cwd=BASE_DIR,
            env=environment,
            check=True,
            timeout=900
        )

        if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
            raise RuntimeError("Model initialization failed.")

        return True

    except Exception:
        MODEL_PATH.unlink(missing_ok=True)
        raise

    finally:
        if downloaded_dataset:
            DATA_PATH.unlink(missing_ok=True)


st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="wide"
)

try:
    initialize_model()

except Exception:
    logger.exception("PhishGuard initialization failed.")

    st.error(
        "PhishGuard could not initialize its machine learning model. "
        "Please try again later."
    )

    st.stop()


page = st.navigation(
    [
        st.Page(
            "app.py",
            title="PhishGuard",
            default=True
        )
    ],
    position="hidden"
)

page.run()