import os
import joblib
from pathlib import Path
from flask import Flask, request, jsonify
from datetime import datetime

# Resolve paths relative to the repo root so the app runs on any machine
base_path = Path(__file__).resolve().parent.parent
model_path = base_path / "model" / "phishing_model.pkl"
vectorizer_path = base_path / "model" / "tfidf_vectorizer.pkl"
log_file_path = base_path / "model" / "api_log.txt"

# Reject absurdly large inputs before vectorizing
MAX_INPUT_CHARS = 20000

# Ensure required files exist
if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    raise FileNotFoundError("[ERROR] Model or Vectorizer file not found. Train the model first!")

# Load model and vectorizer
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# Initialize Flask app
app = Flask(__name__)

# Logging function
def log_prediction(input_text, prediction):
    with open(log_file_path, "a") as log_file:
        log_file.write(f"{datetime.now()} - Input: {input_text} | Prediction: {prediction}\n")

# API Route: Home
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Phishing Detection API is running!"})

# API Route: Predict Phishing
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input text from request
        data = request.json
        input_text = data.get("text", "")

        if not input_text:
            return jsonify({"error": "No text provided"}), 400

        if len(input_text) > MAX_INPUT_CHARS:
            return jsonify({"error": f"Input too long (max {MAX_INPUT_CHARS} characters)"}), 400

        # Transform input using the vectorizer
        transformed_text = vectorizer.transform([input_text])

        # Make prediction
        prediction = model.predict(transformed_text)[0]
        result = "Phishing" if prediction == 1 else "Legitimate"

        # Log the prediction
        log_prediction(input_text, result)

        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run Flask app
if __name__ == "__main__":
    # Debug is off by default; enable locally with FLASK_DEBUG=1
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=debug, host="0.0.0.0", port=port)
