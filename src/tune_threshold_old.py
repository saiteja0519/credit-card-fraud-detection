
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ================= PATHS =================
DATA_PATH = "data/creditcard.csv"
MODEL_PATH = "models/random_forest.pkl"
OUTPUT_PATH = "reports/threshold_analysis.csv"
PLOT_PATH = "reports/threshold_analysis.png"

# ================= LOAD DATA =================
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df = df.drop_duplicates()
df = df.dropna()

X = df.drop(columns=["Class"])
y = df["Class"]

# ================= SAME TEST SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ================= LOAD MODEL =================
print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

# ================= PREDICT PROBABILITIES =================
print("Calculating probabilities...")

probabilities = model.predict_proba(X_test)[:, 1]

# ================= THRESHOLD ANALYSIS =================
thresholds = [
    0.05, 0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

# ================= SAVE RESULTS =================
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nThreshold Analysis Results:\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ================= BEST F1 THRESHOLD =================
best_row = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\n==============================")
print("BEST F1 SCORE THRESHOLD")
print("==============================")

print(f"Threshold: {best_row['Threshold']:.2f}")
print(f"Precision: {best_row['Precision']:.4f}")
print(f"Recall: {best_row['Recall']:.4f}")
print(f"F1 Score: {best_row['F1 Score']:.4f}")
print(f"False Positives: {int(best_row['False Positives'])}")
print(f"False Negatives: {int(best_row['False Negatives'])}")

# ================= PLOT =================
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1 Score"],
    marker="o",
    label="F1 Score"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Random Forest Threshold Analysis")

plt.ylim(0, 1.05)
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    PLOT_PATH,
    dpi=300
)

plt.show()

print("\nThreshold analysis saved successfully.")
print(f"CSV: {OUTPUT_PATH}")
print(f"Plot: {PLOT_PATH}")
