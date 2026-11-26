import streamlit as st
import pandas as pd
import joblib
import json
import os
import requests
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Fraud Detection | AI Dashboard",
    page_icon="💳",
    layout="wide"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}
[data-testid="stMetric"] {
    background: #171c26;
    padding: 20px;
    border: 1px solid #293244;
    border-radius: 14px;
}
div[data-testid="stMetricValue"] {
    color: #60a5fa;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ================= PATHS =================

DATA_PATH = "data/creditcard.csv"
MODEL_PATH = "models/random_forest.pkl"
METRICS_PATH = "reports/metrics.json"
CURVE_PATH = "reports/random_forest_pr_curve.png"
FEATURE_PATH = "reports/feature_importance.csv"

API_URL = "http://127.0.0.1:8000"

os.makedirs("reports", exist_ok=True)

# ================= API CONNECTION =================

def api_request(method, endpoint, **kwargs):

    response = requests.request(
        method,
        f"{API_URL}{endpoint}",
        timeout=30,
        **kwargs
    )

    response.raise_for_status()

    return response.json()


# ================= LOAD DATA =================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    df = df.dropna()

    return df


# ================= LOAD MODEL =================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


# ================= LOAD METRICS =================

@st.cache_data
def load_metrics():

    if os.path.exists(METRICS_PATH):

        with open(METRICS_PATH, "r") as f:

            return json.load(f)

    return {}


# ================= LOAD FEATURE IMPORTANCE =================

@st.cache_data
def load_feature_importance():

    if os.path.exists(FEATURE_PATH):

        return pd.read_csv(FEATURE_PATH)

    return None


# ================= LOAD PROJECT DATA =================

try:

    df = load_data()
    model = load_model()
    metrics = load_metrics()

except Exception as e:

    st.error(f"Project loading error: {e}")
    st.stop()


# ================= HEADER =================

st.title("💳 AI Credit Card Fraud Detection")

st.markdown(
    "Machine learning-powered transaction analysis and fraud analytics."
)

st.caption("Machine Learning | Random Forest | Fraud Analytics")

st.divider()


# ================= SIDEBAR =================

st.sidebar.title("⚙️ Dashboard")

st.sidebar.markdown("### Navigation")

st.sidebar.info(
    "Credit Card Fraud Detection\n\n"
    "Machine Learning Analytics"
)

st.sidebar.markdown("---")

st.sidebar.caption("Model: Random Forest")
st.sidebar.caption("Dataset: Credit Card Transactions")


# ================= DATA OVERVIEW =================

total = len(df)
fraud = int(df["Class"].sum())
legitimate = total - fraud

fraud_ratio = (
    (fraud / total) * 100
    if total else 0
)

st.subheader("📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", f"{total:,}")
c2.metric("Fraud Transactions", f"{fraud:,}")
c3.metric("Legitimate Transactions", f"{legitimate:,}")
c4.metric("Fraud Rate", f"{fraud_ratio:.3f}%")

st.divider()


# ================= TRANSACTION DISTRIBUTION =================

st.subheader("📊 Transaction Distribution")

chart_data = pd.DataFrame({
    "Type": ["Legitimate", "Fraud"],
    "Transactions": [legitimate, fraud]
})

col1, col2 = st.columns([2, 1])

with col1:

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        chart_data["Type"],
        chart_data["Transactions"]
    )

    ax.set_ylabel("Transactions")
    ax.set_title("Transaction Distribution")
    ax.grid(axis="y", alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.markdown("### Dataset Insights")

    st.write(f"**Total records:** {total:,}")
    st.write(f"**Fraud cases:** {fraud:,}")
    st.write(f"**Normal cases:** {legitimate:,}")
    st.write(f"**Fraud percentage:** {fraud_ratio:.3f}%")

st.divider()


# ================= MODEL PERFORMANCE =================

st.subheader("🤖 Model Performance")

rf_metrics = metrics.get("Random Forest", {})
lr_metrics = metrics.get("Logistic Regression", {})

if rf_metrics:

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        "Precision",
        f"{rf_metrics.get('precision', 0):.2%}"
    )

    m2.metric(
        "Recall",
        f"{rf_metrics.get('recall', 0):.2%}"
    )

    m3.metric(
        "F1 Score",
        f"{rf_metrics.get('f1_score', 0):.2%}"
    )

    m4.metric(
        "ROC-AUC",
        f"{rf_metrics.get('roc_auc', 0):.2%}"
    )

    m5.metric(
        "PR-AUC",
        f"{rf_metrics.get('pr_auc', 0):.2%}"
    )

else:

    st.warning("Random Forest metrics are unavailable.")


# ================= MODEL COMPARISON =================

st.markdown("### 📈 Model Comparison")

comparison_data = {
    "Logistic Regression": lr_metrics,
    "Random Forest": rf_metrics
}

metric_columns = [
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "pr_auc"
]

comparison_rows = []

for model_name, model_metrics in comparison_data.items():

    row = {"Model": model_name}

    for metric_name in metric_columns:

        row[metric_name] = model_metrics.get(
            metric_name,
            np.nan
        )

    comparison_rows.append(row)

comparison_df = pd.DataFrame(
    comparison_rows
).set_index("Model")

if not comparison_df.empty:

    fig, ax = plt.subplots(figsize=(10, 5))

    comparison_df.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Models")
    ax.legend(title="Metrics")
    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

with st.expander("View detailed metrics JSON"):

    st.json(metrics)

st.divider()


# ================= CONFUSION MATRIX =================

st.subheader("🎯 Random Forest Confusion Matrix")

cm_data = rf_metrics.get("confusion_matrix")

if cm_data is not None:

    cm = np.array(cm_data)

    if cm.shape == (2, 2):

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.imshow(cm, interpolation="nearest")

        ax.set_title("Random Forest Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Fraud"])

        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Legitimate", "Fraud"])

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=14
                )

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        tn, fp, fn, tp = cm.ravel()

        a, b, c, d = st.columns(4)

        a.metric("True Negatives", f"{tn:,}")
        b.metric("False Positives", f"{fp:,}")
        c.metric("False Negatives", f"{fn:,}")
        d.metric("True Positives", f"{tp:,}")

    else:

        st.warning("Confusion matrix shape is invalid.")

else:

    st.warning("Random Forest confusion matrix not found.")

st.divider()


# ================= CLASSIFICATION REPORT =================

st.subheader("📋 Random Forest Classification Report")

report_data = rf_metrics.get("classification_report")

if report_data:

    report_df = pd.DataFrame(report_data).T

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

else:

    st.warning("Classification report unavailable.")

st.divider()


# ================= FEATURE IMPORTANCE =================

st.subheader("🔬 Random Forest Feature Importance")

try:

    estimator = model.named_steps["classifier"]

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    feature_names = [
        name.replace("num__", "")
            .replace("scaler__", "")
            .replace("remainder__", "")
        for name in feature_names
    ]

    importances = estimator.feature_importances_

    if len(importances) == len(feature_names):

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        top_features = importance_df.head(15)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            top_features["Feature"][::-1],
            top_features["Importance"][::-1]
        )

        ax.set_title("Top 15 Random Forest Features")
        ax.set_xlabel("Feature Importance")
        ax.grid(axis="x", alpha=0.25)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            top_features.reset_index(drop=True),
            use_container_width=True
        )

        st.download_button(
            label="📥 Download Feature Importance CSV",
            data=importance_df.to_csv(index=False),
            file_name="random_forest_feature_importance.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Feature names and importance values do not match."
        )

except Exception as e:

    st.error(
        f"Could not calculate feature importance: {e}"
    )

st.divider()


# ================= PRECISION RECALL CURVE =================

st.subheader("📈 Precision-Recall Curve")

if os.path.exists(CURVE_PATH):

    st.image(
        CURVE_PATH,
        caption="Random Forest Precision-Recall Curve",
        use_container_width=True
    )

else:

    st.warning("Precision-Recall curve image not found.")

st.divider()


# ================= INTERACTIVE THRESHOLD ANALYSIS =================

st.subheader("🎚️ Interactive Threshold Analysis")

st.write(
    "Evaluate how changing the decision threshold affects "
    "fraud detection performance on the test dataset."
)

X_all = df.drop(columns=["Class"])
y_all = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X_all,
    y_all,
    test_size=0.20,
    random_state=42,
    stratify=y_all
)


@st.cache_data
def get_test_probabilities(_model, X_test):

    probabilities = _model.predict_proba(X_test)[:, 1]

    return probabilities


test_probabilities = get_test_probabilities(
    model,
    X_test
)

threshold = st.slider(
    "Choose classification threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.30,
    step=0.01,
    key="evaluation_threshold"
)

threshold_predictions = (
    test_probabilities >= threshold
).astype(int)

dynamic_cm = confusion_matrix(
    y_test,
    threshold_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = dynamic_cm.ravel()

dynamic_precision = precision_score(
    y_test,
    threshold_predictions,
    zero_division=0
)

dynamic_recall = recall_score(
    y_test,
    threshold_predictions,
    zero_division=0
)

dynamic_f1 = f1_score(
    y_test,
    threshold_predictions,
    zero_division=0
)


# ================= DYNAMIC METRICS =================

st.markdown("### 📊 Threshold Metrics")

p1, p2, p3 = st.columns(3)

p1.metric("Precision", f"{dynamic_precision:.2%}")
p2.metric("Recall", f"{dynamic_recall:.2%}")
p3.metric("F1 Score", f"{dynamic_f1:.2%}")

st.markdown("### 🎯 Dynamic Confusion Matrix")

fig, ax = plt.subplots(figsize=(6, 4))

ax.imshow(dynamic_cm, interpolation="nearest")

ax.set_title(f"Confusion Matrix | Threshold {threshold:.2f}")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_xticklabels(["Legitimate", "Fraud"])

ax.set_yticks([0, 1])
ax.set_yticklabels(["Legitimate", "Fraud"])

for i in range(2):

    for j in range(2):

        ax.text(
            j,
            i,
            str(dynamic_cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# ================= ERROR ANALYSIS =================

st.markdown("### 🔎 Error Analysis")

e1, e2, e3, e4 = st.columns(4)

e1.metric("True Negatives", f"{tn:,}")
e2.metric("False Positives", f"{fp:,}")
e3.metric("False Negatives", f"{fn:,}")
e4.metric("True Positives", f"{tp:,}")

st.info(
    f"At threshold {threshold:.2f}, the model detected "
    f"{tp} fraud transactions, missed {fn}, and generated "
    f"{fp} false alarms."
)


# ================= THRESHOLD COMPARISON =================

st.markdown("### 📈 Threshold 0.50 vs 0.30")

comparison_threshold_rows = []

for selected_threshold in [0.30, 0.50]:

    predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)

    p = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    r = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    comparison_threshold_rows.append({
        "Threshold": selected_threshold,
        "Precision": p,
        "Recall": r,
        "F1 Score": f
    })

threshold_comparison_df = pd.DataFrame(
    comparison_threshold_rows
)

st.dataframe(
    threshold_comparison_df.round(4),
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(8, 4))

threshold_comparison_df.set_index(
    "Threshold"
).plot(
    kind="bar",
    ax=ax
)

ax.set_title("Threshold 0.30 vs 0.50")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.25)

plt.xticks(rotation=0)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Threshold selection shown here is exploratory. "
    "For final unbiased evaluation, choose a threshold "
    "on a validation set and evaluate once on a separate test set."
)

st.divider()


# ================= TRANSACTION ANALYZER =================

st.subheader("🔎 Transaction Analyzer")

st.write(
    "Select a transaction from the dataset "
    "and evaluate its fraud probability using the API."
)

index = st.number_input(
    "Transaction row index",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

transaction_threshold = st.slider(
    "Transaction Detection Threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.30,
    step=0.01,
    key="transaction_threshold"
)

if st.button(
    "🔍 Analyze Transaction",
    use_container_width=True
):

    try:

        row = df.iloc[[int(index)]].copy()

        actual = int(row["Class"].iloc[0])

        # Prepare transaction for API
        payload = row.drop(columns=["Class"]).iloc[0].to_dict()

        payload["threshold"] = float(transaction_threshold)

        # Send request to FastAPI
        api_result = api_request(
            "POST",
            "/predict",
            json=payload
        )

        probability = float(
            api_result["fraud_probability"]
        )

        prediction_label = api_result["prediction"]

        prediction = (
            1 if prediction_label == "FRAUD" else 0
        )

        st.markdown("### Prediction Result")

        left, right = st.columns(2)

        with left:

            if prediction == 1:

                st.error("🚨 FRAUDULENT TRANSACTION")

            else:

                st.success("✅ LEGITIMATE TRANSACTION")

        with right:

            st.metric(
                "Fraud Probability",
                f"{api_result['fraud_probability_percentage']:.2f}%"
            )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        st.caption(
            f"Classification threshold: "
            f"{transaction_threshold:.2f}"
        )

        st.markdown("### Actual Dataset Label")

        if actual == 1:

            st.warning("Actual label: FRAUD")

        else:

            st.info("Actual label: LEGITIMATE")

        st.markdown("### Transaction Features")

        st.dataframe(
            row.drop(columns=["Class"]),
            use_container_width=True
        )

        st.markdown("### Prediction Assessment")

        if prediction == actual:

            st.success("Prediction matches the dataset label.")

        else:

            st.warning("Prediction differs from the dataset label.")

        st.success("Prediction saved through FastAPI.")

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Start the backend at http://127.0.0.1:8000"
        )

    except requests.exceptions.RequestException as e:

        st.error(f"API request error: {e}")

    except Exception as e:

        st.error(f"Transaction analysis error: {e}")

st.divider()


# ================= MANUAL FRAUD PREDICTION =================

st.subheader("🧪 Manual Transaction Prediction")

st.write(
    "Enter transaction features manually and use the "
    "FastAPI backend to estimate fraud probability."
)

use_demo = st.checkbox(
    "Use a sample transaction from the dataset",
    key="manual_demo"
)

demo_row = None

if use_demo:

    demo_index = st.selectbox(
        "Select sample transaction",
        options=list(range(min(100, len(df)))),
        index=0
    )

    demo_row = df.iloc[int(demo_index)]


# ================= INPUT FORM =================

with st.form("manual_prediction_form"):

    st.markdown("### Basic Transaction Details")

    col1, col2 = st.columns(2)

    with col1:

        time_value = st.number_input(
            "Transaction Time",
            value=float(demo_row["Time"]) if demo_row is not None else 0.0
        )

    with col2:

        amount_value = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=float(demo_row["Amount"]) if demo_row is not None else 0.0
        )

    st.markdown("### Transaction Features")

    feature_values = {}

    # V1 to V14

    with st.expander(
        "Features V1 - V14",
        expanded=True
    ):

        cols = st.columns(2)

        for i in range(1, 15):

            feature_name = f"V{i}"

            default_value = (
                float(demo_row[feature_name])
                if demo_row is not None
                else 0.0
            )

            with cols[(i - 1) % 2]:

                feature_values[feature_name] = st.number_input(
                    feature_name,
                    value=default_value,
                    format="%.6f",
                    key=f"manual_{feature_name}"
                )

    # V15 to V28

    with st.expander(
        "Features V15 - V28",
        expanded=False
    ):

        cols = st.columns(2)

        for i in range(15, 29):

            feature_name = f"V{i}"

            default_value = (
                float(demo_row[feature_name])
                if demo_row is not None
                else 0.0
            )

            with cols[(i - 15) % 2]:

                feature_values[feature_name] = st.number_input(
                    feature_name,
                    value=default_value,
                    format="%.6f",
                    key=f"manual_{feature_name}"
                )

    manual_threshold = st.number_input(
        "Fraud Classification Threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.30,
        step=0.01
    )

    predict_button = st.form_submit_button(
        "🚨 Predict Transaction",
        use_container_width=True
    )


# ================= MANUAL API PREDICTION =================

if predict_button:

    try:

        input_data = {
            "Time": time_value,
            **feature_values,
            "Amount": amount_value
        }

        input_df = pd.DataFrame([input_data])

        # Ensure correct feature order
        input_df = input_df[X_all.columns]

        # Prepare API payload
        payload = input_df.iloc[0].to_dict()

        payload["threshold"] = float(manual_threshold)

        # Send transaction to FastAPI
        api_result = api_request(
            "POST",
            "/predict",
            json=payload
        )

        probability = float(
            api_result["fraud_probability"]
        )

        prediction_label = api_result["prediction"]

        prediction = (
            1 if prediction_label == "FRAUD" else 0
        )

        st.divider()

        st.markdown("## 🔍 Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.error("🚨 FRAUDULENT TRANSACTION")

            else:

                st.success("✅ LEGITIMATE TRANSACTION")

        with result_col2:

            st.metric(
                "Fraud Probability",
                f"{api_result['fraud_probability_percentage']:.2f}%"
            )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        st.caption(
            f"Classification threshold: "
            f"{manual_threshold:.2f}"
        )

        st.markdown("### 📊 Risk Assessment")

        if prediction == 1:

            st.warning(
                "This transaction has been classified as potentially "
                "fraudulent by the model. Further verification may be appropriate."
            )

        else:

            st.success(
                "This transaction has been classified as legitimate "
                "by the model at the selected threshold."
            )

        st.markdown("### 📋 Submitted Features")

        st.dataframe(
            input_df,
            use_container_width=True
        )

        st.success(
            "Prediction saved successfully through FastAPI."
        )

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Start the backend at http://127.0.0.1:8000"
        )

    except requests.exceptions.RequestException as e:

        st.error(f"API request error: {e}")

    except Exception as e:

        st.error(f"Prediction error: {e}")

st.divider()


# ================= PREDICTION HISTORY =================

st.subheader("📜 Prediction History")

try:

    # Get history from FastAPI
    history_response = api_request(
        "GET",
        "/history"
    )

    # Get statistics from FastAPI
    stats_response = api_request(
        "GET",
        "/history/stats"
    )

    history_df = pd.DataFrame(
        history_response["history"]
    )

    if not history_df.empty:

        st.markdown("### 📊 Prediction History Overview")

        h1, h2, h3 = st.columns(3)

        h1.metric(
            "Total Predictions",
            f"{stats_response['total_predictions']:,}"
        )

        h2.metric(
            "Fraud Predictions",
            f"{stats_response['fraud_predictions']:,}"
        )

        h3.metric(
            "Legitimate Predictions",
            f"{stats_response['legitimate_predictions']:,}"
        )

        # ================= FILTER HISTORY =================

        st.markdown("### 🔎 Filter Prediction History")

        filter_option = st.selectbox(
            "Filter by prediction",
            ["All", "FRAUD", "LEGITIMATE"]
        )

        if filter_option == "FRAUD":

            filtered_history = history_df[
                history_df["prediction"] == "FRAUD"
            ]

        elif filter_option == "LEGITIMATE":

            filtered_history = history_df[
                history_df["prediction"] == "LEGITIMATE"
            ]

        else:

            filtered_history = history_df.copy()

        st.markdown("### 📋 Prediction Records")

        st.dataframe(
            filtered_history,
            use_container_width=True,
            hide_index=True
        )

        # ================= CSV DOWNLOAD =================

        st.download_button(
            label="📥 Download Prediction History CSV",
            data=filtered_history.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        # ================= CLEAR HISTORY =================

        st.markdown("### 🗑️ Manage History")

        if st.button(
            "Clear Prediction History",
            type="secondary"
        ):

            api_request(
                "DELETE",
                "/history"
            )

            st.success("Prediction history cleared.")

            st.rerun()

    else:

        st.info(
            "No prediction history yet. "
            "Submit a prediction to create your first record."
        )

except requests.exceptions.ConnectionError:

    st.error(
        "Cannot connect to FastAPI. "
        "Make sure the backend is running at "
        "http://127.0.0.1:8000"
    )

except requests.exceptions.RequestException as e:

    st.error(f"API error: {e}")

except Exception as e:

    st.error(f"History error: {e}")

st.divider()


# ================= DATA EXPLORER =================

st.subheader("📁 Dataset Explorer")

with st.expander("Explore dataset records"):

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

st.divider()


# ================= FOOTER =================

st.markdown(
    "<div style='text-align:center;color:gray;'>"
    "AI Credit Card Fraud Detection System | "
    "Built with Python, Scikit-learn, FastAPI & Streamlit"
    "</div>",
    unsafe_allow_html=True
)