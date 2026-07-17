# Phishing Detection API

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-black?logo=flask&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

The machine-learning backend of my thesis project, **"AI-Powered Phishing Detection and Prevention Platform."** It classifies a piece of text (an email or message body) as **Phishing** or **Legitimate** using a Random Forest model over TF-IDF features, and serves predictions through a small Flask REST API.

> ⚠️ **Scope:** This is a *defensive* / detection and research tool. It identifies phishing content — it does **not** generate phishing or attack anything.

## How it works

```mermaid
flowchart LR
    A[Raw email datasets<br/>9 CSV files] --> B[Preprocessing.py<br/>clean + label + merge]
    B --> C[processed_data.csv]
    C --> D[train_model.py<br/>TF-IDF + Random Forest]
    D --> E[(model artifacts<br/>phishing_model.pkl<br/>tfidf_vectorizer.pkl)]
    E --> F[flask_api.py<br/>/predict endpoint]
    G[Client / test_api.py] -->|POST text| F
    F -->|Phishing / Legitimate| G
```

1. **Preprocess** — merge several public phishing/ham email datasets, lowercase text, strip URLs and special characters.
2. **Train** — vectorize with TF-IDF (top 5,000 features), train a `RandomForestClassifier`, and save the model + vectorizer.
3. **Serve** — a Flask API loads the saved model and exposes `POST /predict`, returning `{"prediction": "Phishing" | "Legitimate"}`.

## Results

Metrics from the current trained model (`model/training_log.txt`), evaluated on a 20% held-out test set (219,860 samples):

| Class       | Precision | Recall | F1-score | Support |
|-------------|-----------|--------|----------|---------|
| Legitimate  | 0.58      | 1.00   | 0.73     | 118,069 |
| Phishing    | 0.99      | 0.17   | 0.28     | 101,791 |
| **Accuracy**|           |        | **0.61** | 219,860 |

**Reading these honestly:** the model is very *precise* when it flags phishing (0.99 — almost no false alarms) but catches only **17%** of phishing overall (low recall). In practice it over-predicts "Legitimate." This is a baseline / proof-of-concept result — see [Limitations & Future Work](#limitations--future-work) for the likely cause and how to improve it.

## Project structure

```
.
├── model/
│   ├── phishing_model.pkl      # trained Random Forest
│   ├── tfidf_vectorizer.pkl    # fitted TF-IDF vectorizer
│   ├── metrics.json            # machine-readable metrics (written by train_model.py)
│   ├── training_log.txt        # human-readable training log
│   └── api_log.txt             # runtime prediction log
├── scripts/
│   ├── Preprocessing.py        # build processed_data.csv from raw datasets
│   ├── train_model.py          # train + evaluate + save the model
│   ├── flask_api.py            # the REST API
│   └── test_api.py             # smoke test / demo client
├── requirements.txt
└── README.md
```

> The `datasets/` folder (raw + processed CSVs) is git-ignored. See [Retraining](#retraining-optional) to regenerate it.

## Setup

```bash
git clone https://github.com/yash01-ai/Phishing-API-Final.git
cd Phishing-API-Final

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the API

```bash
python scripts/flask_api.py
```

The API starts on `http://127.0.0.1:5000`. Two useful environment variables:

- `PORT` — change the port (e.g. `PORT=5055` — macOS uses 5000 for AirPlay).
- `FLASK_DEBUG=1` — enable Flask debug mode for local development (off by default).

### Call it

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Your account has been compromised! Click here to secure it."}'
# -> {"prediction": "Phishing"}
```

Or run the included demo client (start the API first):

```bash
python scripts/test_api.py
# override the target with API_URL=http://127.0.0.1:5055/predict
```

## Retraining (optional)

The repo ships with a pre-trained model so you can run the API immediately. To retrain from scratch:

1. Place the raw dataset CSVs in a `datasets/` folder (or point `DATASETS_DIR` at them). The pipeline expects files such as `CEAS_08.csv`, `Enron.csv`, `Ling.csv`, `Nazario.csv`, `SpamAssasin.csv`, etc.
2. Build the processed dataset: `python scripts/Preprocessing.py`
3. Train: `python scripts/train_model.py` — this regenerates the `.pkl` files, `training_log.txt`, and `metrics.json`.

> **Note on the `.pkl` files:** pickle/joblib files execute code when loaded, so only load model files you trust. The bundled model was trained with an older scikit-learn version and will emit a version-mismatch warning on newer versions — retraining removes it.

## Limitations & Future Work

This is a research prototype, and the metrics above reflect some deliberate simplifications worth calling out:

- **Coarse, file-level labels.** `Preprocessing.py` labels an *entire dataset file* as phishing or legitimate based on its filename (keywords `phish` / `fraud` / `spam`), rather than using each dataset's own per-row labels. Legitimate corpora almost certainly contain some phishing and vice-versa, which injects label noise and is the most likely driver of the low phishing recall. **Fix:** use the real per-row labels each dataset provides.
- **Only the first column is used as text.** The pipeline assumes column 0 is the message body; datasets with subject/header columns lose signal. **Fix:** map each dataset's actual text/subject/body columns explicitly.
- **Class imbalance & threshold.** Recall could be raised with class weighting (`class_weight="balanced"`), resampling, or tuning the decision threshold toward catching more phishing (trading some precision).
- **Simple features.** TF-IDF ignores word order and semantics. **Fix:** try n-grams, or contextual embeddings (e.g. a transformer such as DistilBERT) for a likely accuracy jump.
- **No persistence/auth on the API.** It's a single-process demo. Production use would add input validation (partially done), rate limiting, auth, and containerization.

## License

Released under the [MIT License](LICENSE).
