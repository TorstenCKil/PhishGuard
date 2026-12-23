# PhishGuard
A machine learning-powered phishing email detection application featuring natural language processing, suspicious URL analysis, and explainable threat predictions.

**Live Demo:** [Launch PhishGuard](https://phishguard-zeshable.streamlit.app/)

## Features

- Machine learning-based phishing email classification
- Phishing probability estimation
- Cybersecurity-specific feature extraction
- Suspicious URL detection
- Urgency, credential request, and threat detection
- Explainable model predictions
- Interactive Streamlit dashboard
- Model evaluation and performance visualization

## Model Performance

PhishGuard was developed using a cleaned dataset of 17,513 labeled emails.
Model selection was performed using a separate validation dataset, followed
by evaluation on a reserved test dataset of 2,627 emails.


### Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 98.33% |
| Phishing Precision | 98.85% |
| Phishing Recall | 96.63% |
| Phishing F1 Score | 97.73% |
| True Positives | 947 |
| True Negatives | 1,636 |
| False Positives | 11 |
| False Negatives | 33 |


### Model Development

Logistic Regression and Multinomial Naive Bayes were initially compared
using validation data.

An enhanced Logistic Regression model was subsequently developed by
combining TF-IDF text features with cybersecurity-specific features.

## Cybersecurity Features

The application examines indicators associated with phishing emails,
including:

- Urgent or threatening language
- Requests for passwords or credentials
- Financial incentives
- Unencrypted HTTP URLs
- IP-based URLs
- Punycode domains
- URLs containing user information
- Sender and Reply-To domain discrepancies

## Technology Stack

- Python 3.12
- scikit-learn
- pandas
- NumPy
- SciPy
- Streamlit
- Joblib
- pytest
- Git and GitHub

## Installation

Clone the repository:

```bash
git clone https://github.com/zeshable/PhishGuard.git
cd PhishGuard
```

Create a Python 3.12 virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The project uses the Phishing Email Dataset available at:

https://huggingface.co/datasets/zefang-liu/phishing-email-dataset

Place the downloaded CSV file at:

```text
data/phishing_emails.csv
```

The original dataset contains 18,650 records. After preprocessing,
duplicate removal, and filtering, 17,513 labeled emails remain.

The raw dataset and serialized model are excluded from version control.

## Model Training

Train and evaluate the model:

```bash
python train.py
```

This generates the trained model and evaluation metrics locally.

## Running the Application

```bash
python -m streamlit run app.py
```

## Testing

```bash
python -m pytest -v
```

All 14 automated tests passed during project development.

Tests cover security feature extraction, input validation, sender analysis,
model prediction, and prediction explanations.

## Author

Torsten Kil

Computer Science | University of Wisconsin–Madison

GitHub: https://github.com/zeshable

## License

See the LICENSE file for licensing information.