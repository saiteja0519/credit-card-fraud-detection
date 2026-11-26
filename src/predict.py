
# ============================================
# CREDIT CARD FRAUD PREDICTION
# ============================================

from pathlib import Path
import joblib
import pandas as pd

# --------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "random_forest.pkl"
DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"

# --------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------

print("Loading trained model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# --------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------

print("Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")

data = pd.read_csv(DATA_PATH)

# --------------------------------------------
# 4. SELECT A SAMPLE TRANSACTION
# --------------------------------------------

data = data.drop_duplicates().dropna()

if data.empty:
    raise ValueError("No valid transactions found in dataset.")

sample = data[data["Class"] == 1].drop_duplicates().dropna().iloc[[0]].copy()

# Extract actual class for comparison
actual = int(sample["Class"].iloc[0])

# Remove target column
sample_features = sample.drop(columns=["Class"])

# --------------------------------------------
# 5. MAKE PREDICTION
# --------------------------------------------

prediction = model.predict(sample_features)

probability = model.predict_proba(sample_features)[:, 1]

predicted_class = int(prediction[0])
fraud_probability = float(probability[0]) * 100

# --------------------------------------------
# 6. DISPLAY RESULT
# --------------------------------------------

print("\n" + "=" * 50)
print("       CREDIT CARD FRAUD DETECTION")
print("=" * 50)

print(f"Actual Class       : {'FRAUD' if actual == 1 else 'LEGITIMATE'}")

print(f"Predicted Result   : {'FRAUD' if predicted_class == 1 else 'LEGITIMATE'}")

print(f"Fraud Probability  : {fraud_probability:.2f}%")

print(f"Prediction Status  : {'FRAUD DETECTED' if predicted_class == 1 else 'TRANSACTION SAFE (MODEL PREDICTION)'}")

print("=" * 50)
