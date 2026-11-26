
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
# 60% train, 20% validation, 20% test

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nSplit sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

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
threshold_candidates = np.arange(0.01, 1.00, 0.01)

# ================= TRAIN =================
for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # ================= VALIDATION =================
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    threshold_results = []

    for threshold in threshold_candidates:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        threshold_results.append({
            "Threshold": float(threshold),
            "Precision": precision_score(
                y_val,
                val_predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val,
                val_predictions,
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_val,
                val_predictions,
                zero_division=0
            )
        })

    threshold_df = pd.DataFrame(threshold_results)

    # Choose threshold using validation F1 only
    best_row = threshold_df.loc[
        threshold_df["F1 Score"].idxmax()
    ]

    best_threshold = float(best_row["Threshold"])

    print("Selected validation threshold:", best_threshold)

    # ================= FINAL TEST =================
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        test_predictions,
        zero_division=0,
        output_dict=True
    )

    # ================= SAVE METRICS =================
    metrics_results[name] = {
        "selected_threshold": best_threshold,
        "validation_precision": float(best_row["Precision"]),
        "validation_recall": float(best_row["Recall"]),
        "validation_f1": float(best_row["F1 Score"]),
        "test_precision": float(precision),
        "test_recall": float(recall),
        "test_f1_score": float(f1),
        "test_roc_auc": float(roc_auc),
        "test_pr_auc": float(pr_auc),
        "test_confusion_matrix": cm.tolist(),
        "test_classification_report": report
    }

    # ================= PRINT RESULTS =================
    print("\n", name)
    print("Selected Threshold:", best_threshold)
    print("Test Precision:", round(precision, 4))
    print("Test Recall:", round(recall, 4))
    print("Test F1:", round(f1, 4))
    print("Test ROC-AUC:", round(roc_auc, 4))
    print("Test PR-AUC:", round(pr_auc, 4))

    print("\nTest Confusion Matrix:")
    print(cm)

    print("\nTest Classification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    # ================= SAVE MODEL =================
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        os.path.join(MODEL_DIR, f"{filename}.pkl")
    )

    print(f"{name} model saved.")

    # ================= PR CURVE =================
    curve_precision, curve_recall, _ = (
        precision_recall_curve(
            y_test,
            test_probabilities
        )
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        curve_recall,
        curve_precision,
        label=name
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {name}")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(
            REPORT_DIR,
            f"{filename}_pr_curve.png"
        ),
        bbox_inches="tight"
    )

    plt.close()

    # ================= VALIDATION THRESHOLD REPORT =================
    threshold_df.to_csv(
        os.path.join(
            REPORT_DIR,
            f"{filename}_validation_thresholds.csv"
        ),
        index=False
    )

    # ================= RANDOM FOREST REPORTS =================
    if name == "Random Forest":

        # Save selected threshold
        with open(
            os.path.join(
                REPORT_DIR,
                "selected_threshold.json"
            ),
            "w"
        ) as file:

            json.dump(
                {
                    "model": name,
                    "threshold": best_threshold,
                    "selection_metric": "validation_f1"
                },
                file,
                indent=4
            )

        # Correct transformed feature names
        transformed_feature_names = (
            pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()
        )

        rf = pipeline.named_steps["classifier"]

        feature_importance = pd.DataFrame({
            "Feature": transformed_feature_names,
            "Importance": rf.feature_importances_
        })

        feature_importance = (
            feature_importance.sort_values(
                by="Importance",
                ascending=False
            )
        )

        feature_importance.to_csv(
            os.path.join(
                REPORT_DIR,
                "feature_importance.csv"
            ),
            index=False
        )

        print("Feature importance saved.")

# ================= SAVE METRICS =================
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
