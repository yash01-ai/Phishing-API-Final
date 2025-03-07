import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from datetime import datetime

# Define paths
base_path = r"C:\Users\morey\OneDrive\Desktop\AI-Powered Phishing Detection and Prevention Platform"
model_path = os.path.join(base_path, "model", "phishing_model.pkl")
vectorizer_path = os.path.join(base_path, "model", "tfidf_vectorizer.pkl")
log_file_path = os.path.join(base_path, "model", "api_log.txt")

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
    app.run(debug=True, host="0.0.0.0", port=5000)
