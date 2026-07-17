import os
import pandas as pd
import re
from pathlib import Path
from sklearn.utils import shuffle

# Resolve the datasets directory relative to the repo root.
# Override with the DATASETS_DIR environment variable if your CSVs live elsewhere.
base_path = Path(__file__).resolve().parent.parent
dataset_path = Path(os.environ.get("DATASETS_DIR", base_path / "datasets"))
save_path = dataset_path / "processed_data.csv"

# List of datasets to process
dataset_files = [
    "CEAS_08.csv", "emails.csv", "Enron.csv", "Ling.csv", "malicious_phish.csv",
    "Nazario.csv", "Nigerian_Fraud.csv", "phishing_email.csv", "SpamAssasin.csv"
]

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)  # Remove special characters
    return text

# Load and process datasets
data_frames = []

for file in dataset_files:
    file_path = os.path.join(dataset_path, file)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path, encoding='latin1', on_bad_lines='skip')
        
        # Extract relevant columns (assuming text-related columns exist)
        text_column = df.columns[0]  # Assume the first column contains text
        df = df[[text_column]]
        df.rename(columns={text_column: "text"}, inplace=True)
        df["text"] = df["text"].apply(clean_text)
        
        # Assign labels based on file type
        if "phish" in file.lower() or "fraud" in file.lower() or "spam" in file.lower():
            df["label"] = 1  # Phishing
        else:
            df["label"] = 0  # Legitimate
        
        data_frames.append(df)
        print(f"[SUCCESS] Processed {file}")
    else:
        print(f"[WARNING] File not found: {file}")

# Combine all datasets
data = pd.concat(data_frames, ignore_index=True)

# Shuffle data to ensure randomness
data = shuffle(data, random_state=42)

# Save processed data
data.to_csv(save_path, index=False)

print(f"[SUCCESS] Preprocessed data saved at: {save_path}")
