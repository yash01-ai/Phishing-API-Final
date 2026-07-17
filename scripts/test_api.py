"""Smoke test / demo for the Phishing Detection API.

Start the API first (`python scripts/flask_api.py`), then run this script.
Override the target with the API_URL environment variable if needed.
"""

import os
import requests

url = os.environ.get("API_URL", "http://127.0.0.1:5000/predict")

samples = [
    "Your PayPal account has been compromised! Click here to secure: http://scam-link.com",
    "Hi team, attaching the notes from today's stand-up. Talk tomorrow.",
    "URGENT: verify your bank details within 24 hours to avoid account suspension.",
]

for text in samples:
    try:
        response = requests.post(url, json={"text": text}, timeout=10)
        result = response.json()
    except requests.RequestException as e:
        print(f"[ERROR] Request failed: {e}")
        break
    print(f"{result} <- {text[:60]!r}")
