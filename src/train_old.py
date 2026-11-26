
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# ================= PATHS =================
DATA_PATH = "data/creditcard.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ================= LOAD DATA =================
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df = df.drop_duplicates()
df = df.dropna()

X = df.drop(columns=["Class"])
y = df["Class"]

print("Dataset shape:", df.shape)
print("Fraud cases:", int(y.sum()))
print("Legitimate cases:", int((y == 0).sum()))

# ================= SPLIT DATA =================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ================= PREPROCESSING =================
preprocessor = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), ["Time", "Amount"])
    ],
    remainder="passthrough"
)

# ================= MODELS =================
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

metrics_results = {}

# ================= TRAIN & EVALUATE =================
for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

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

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    # ================= SAVE METRICS =================
    metrics_results[name] = {
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

    # ================= PRINT RESULTS =================
    print("\n", name)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # ================= SAVE MODEL =================
    if name == "Random Forest":

        joblib.dump(
            pipeline,
            os.path.join(MODEL_DIR, "random_forest.pkl")
        )

        print("Random Forest model saved.")

        # ================= FEATURE IMPORTANCE =================
        rf = pipeline.named_steps["classifier"]

        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf.feature_importances_
        })

        feature_importance = feature_importance.sort_values(
            by="Importance",
            ascending=False
        )

        feature_importance.to_csv(
            os.path.join(REPORT_DIR, "feature_importance.csv"),
            index=False
        )

        print("Feature importance saved.")

    if name == "Logistic Regression":

        joblib.dump(
            pipeline,
            os.path.join(MODEL_DIR, "logistic_regression.pkl")
        )

    # ================= PR CURVE =================
    precision_curve, recall_curve, _ = precision_recall_curve(
        y_test,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall_curve,
        precision_curve,
        label=name
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {name}")
    plt.legend()
    plt.grid(True)

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            REPORT_DIR,
            f"{filename}_pr_curve.png"
        ),
        bbox_inches="tight"
    )

    plt.close()

# ================= SAVE METRICS JSON =================
with open(
    os.path.join(REPORT_DIR, "metrics.json"),
    "w"
) as file:

    json.dump(
        metrics_results,
        file,
        indent=4
    )

print("\nMetrics saved successfully.")

print("\n==============================")
print("TRAINING COMPLETED")
print("==============================")
