import os
import pandas as pd
import joblib
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Define directory paths
base_path = r"C:\Users\morey\OneDrive\Desktop\AI-Powered Phishing Detection and Prevention Platform"
dataset_path = os.path.join(base_path, "datasets", "processed_data.csv")
model_path = os.path.join(base_path, "model")
research_path = os.path.join(base_path, "research")
log_file_path = os.path.join(model_path, "training_log.txt")

# Ensure required directories exist
os.makedirs(model_path, exist_ok=True)
os.makedirs(research_path, exist_ok=True)

# Load the processed dataset
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"[ERROR] Processed dataset not found at {dataset_path}")

df = pd.read_csv(dataset_path)

# Ensure dataset has required columns
if 'text' not in df.columns or 'label' not in df.columns:
    raise ValueError("[ERROR] Dataset must contain 'text' and 'label' columns!")

# 🔥 FIX: Remove empty (NaN) values 🔥
df.dropna(subset=["text"], inplace=True)
df["text"] = df["text"].astype(str)  # Convert all text to string

# Vectorize text data using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Split into training & testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"])

# Save trained model & vectorizer
model_file = os.path.join(model_path, "phishing_model.pkl")
vectorizer_file = os.path.join(model_path, "tfidf_vectorizer.pkl")

joblib.dump(model, model_file)
joblib.dump(vectorizer, vectorizer_file)

# Log training details
with open(log_file_path, "a") as log_file:
    log_file.write("\n----------------------------\n")
    log_file.write(f"Training Date & Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_file.write(f"Model: Random Forest\n")
    log_file.write(f"Accuracy: {accuracy:.4f}\n")
    log_file.write("Classification Report:\n")
    log_file.write(classification_rep)
    log_file.write("\n----------------------------\n")

# Display results
print(f"[SUCCESS] Model Trained!")
print(f"Accuracy: {accuracy:.4f}")
print(f"Model saved at: {model_file}")
print(f"Vectorizer saved at: {vectorizer_file}")
print(f"Training log saved at: {log_file_path}")
