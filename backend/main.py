
import logging
from pathlib import Path
import pandas as pd
import joblib
import sqlite3
from datetime import datetime

from fastapi import FastAPI, HTTPException
from backend.schemas import TransactionInput
from backend.logging_config import logger


# ================= APP =================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="""
# Credit Card Fraud Detection API

A machine learning-powered REST API for detecting fraudulent
credit card transactions using a trained Random Forest model.

## Features

- Fraud detection using machine learning
- Fraud probability scoring
- Customizable prediction threshold
- Prediction history stored in SQLite
- Prediction statistics
- Input validation using Pydantic
- Logging and error handling
- Automated API testing

## Model

Random Forest Classifier trained on credit card transaction data.

## Decision Threshold

The default threshold is `0.30`.

- Probability >= threshold → FRAUD
- Probability < threshold → LEGITIMATE

**Note:** This API is an educational ML project and is not a
production financial fraud detection system.
""",
    version="1.0.0",
    contact={
        "name": "Credit Card Fraud Detection Project",
    },
    openapi_tags=[
        {
            "name": "Monitoring",
            "description": "API health and service status."
        },
        {
            "name": "Prediction",
            "description": "Machine learning-based fraud detection."
        },
        {
            "name": "History",
            "description": "Prediction history and statistics."
        }
    ]
)


# ================= PATHS =================

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "random_forest.pkl"
DB_PATH = ROOT_DIR / "reports" / "api_prediction_history.db"


# ================= LOAD MODEL =================

try:
    model = joblib.load(MODEL_PATH)
    logger.info("ML model loaded successfully")

except Exception:
    logger.exception("Failed to load ML model")
    raise


# ================= DATABASE =================

def initialize_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                transaction_time REAL,
                amount REAL,
                fraud_probability REAL,
                threshold REAL,
                prediction TEXT
            )
        """)

        conn.commit()

        logger.info("Database initialized successfully")

    except Exception:
        logger.exception("Database initialization failed")
        raise

    finally:
        conn.close()


initialize_database()


# ================= HOME =================

@app.get(
    "/",
    tags=["Monitoring"],
    summary="API Home",
    description="Returns the API welcome message and current status.",
    response_description="API information and status."
)
def home():

    logger.info("Home endpoint accessed")

    return {
        "message": "Credit Card Fraud Detection API is running",
        "status": "active"
    }


# ================= HEALTH CHECK =================

@app.get(
    "/health",
    tags=["Monitoring"],
    summary="Health Check",
    description="Checks whether the API and ML model are available.",
    response_description="Health status of the API."
)
def health_check():

    logger.info("Health check requested")

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ================= PREDICTION =================

@app.post(
    "/predict",
    tags=["Prediction"],
    summary="Predict Credit Card Fraud",
    description="""
Predict whether a credit card transaction is fraudulent.

Provide transaction Time, Amount, V1-V28 features and an optional
decision threshold.

The default decision threshold is 0.30.
""",
    response_description="Prediction result, fraud probability and threshold.",
    responses={
        200: {
            "description": "Transaction prediction completed successfully."
        },
        422: {
            "description": "Invalid transaction input."
        },
        500: {
            "description": "Internal prediction processing error."
        }
    }
)
def predict_transaction(transaction: TransactionInput):

    try:

        # Convert validated input into dictionary
        data = transaction.model_dump()

        # Remove threshold from model features
        threshold = data.pop("threshold")

        # Create feature DataFrame
        features = pd.DataFrame([data])

        # Predict fraud probability
        fraud_probability = float(
            model.predict_proba(features)[0][1]
        )

        # Apply classification threshold
        prediction = (
            "FRAUD"
            if fraud_probability >= threshold
            else "LEGITIMATE"
        )

        # ================= SAVE TO DATABASE =================

        conn = sqlite3.connect(DB_PATH)

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO prediction_history (
                    timestamp,
                    transaction_time,
                    amount,
                    fraud_probability,
                    threshold,
                    prediction
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                transaction.Time,
                transaction.Amount,
                fraud_probability,
                threshold,
                prediction
            ))

            conn.commit()

        finally:
            conn.close()

        # ================= LOG PREDICTION =================

        logger.info(
            "Prediction completed | result=%s | probability=%.4f | threshold=%.2f",
            prediction,
            fraud_probability,
            threshold
        )

        # ================= RESPONSE =================

        return {
            "prediction": prediction,
            "fraud_probability": fraud_probability,
            "fraud_probability_percentage": round(
                fraud_probability * 100, 2
            ),
            "threshold": threshold,
            "saved_to_database": True
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception("Prediction endpoint failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the prediction."
        )


# ================= GET PREDICTION HISTORY =================

@app.get(
    "/history",
    tags=["History"],
    summary="Get Prediction History",
    description="Returns all saved predictions in descending order.",
    response_description="Prediction history and total record count.",
    responses={
        200: {
            "description": "Prediction history retrieved successfully."
        },
        500: {
            "description": "Unable to retrieve prediction history."
        }
    }
)
def get_prediction_history():

    conn = sqlite3.connect(DB_PATH)

    try:

        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM prediction_history
            ORDER BY id DESC
        """)

        rows = cursor.fetchall()

        logger.info(
            "Prediction history retrieved | count=%s",
            len(rows)
        )

        return {
            "total_predictions": len(rows),
            "history": [dict(row) for row in rows]
        }

    except Exception:

        logger.exception("Failed to retrieve prediction history")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        )

    finally:
        conn.close()


# ================= HISTORY STATISTICS =================

@app.get(
    "/history/stats",
    tags=["History"],
    summary="Get Prediction Statistics",
    description="Returns the total, fraud and legitimate prediction counts.",
    response_description="Prediction statistics.",
    responses={
        200: {
            "description": "Statistics retrieved successfully."
        },
        500: {
            "description": "Unable to retrieve prediction statistics."
        }
    }
)
def get_history_stats():

    conn = sqlite3.connect(DB_PATH)

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN prediction = 'FRAUD' THEN 1 ELSE 0 END),
                SUM(CASE WHEN prediction = 'LEGITIMATE' THEN 1 ELSE 0 END)
            FROM prediction_history
        """)

        result = cursor.fetchone()

        stats = {
            "total_predictions": result[0] or 0,
            "fraud_predictions": result[1] or 0,
            "legitimate_predictions": result[2] or 0
        }

        logger.info("Prediction statistics retrieved")

        return stats

    except Exception:

        logger.exception("Failed to retrieve prediction statistics")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction statistics."
        )

    finally:
        conn.close()


# ================= CLEAR HISTORY =================

@app.delete(
    "/history",
    tags=["History"],
    summary="Clear Prediction History",
    description="Deletes all saved prediction history records.",
    response_description="Confirmation that prediction history was cleared.",
    responses={
        200: {
            "description": "Prediction history cleared successfully."
        },
        500: {
            "description": "Unable to clear prediction history."
        }
    }
)
def clear_prediction_history():

    conn = sqlite3.connect(DB_PATH)

    try:

        cursor = conn.cursor()

        cursor.execute("DELETE FROM prediction_history")

        conn.commit()

        logger.warning("Prediction history cleared")

        return {
            "message": "Prediction history cleared successfully"
        }

    except Exception:

        logger.exception("Failed to clear prediction history")

        raise HTTPException(
            status_code=500,
            detail="Unable to clear prediction history."
        )

    finally:
        conn.close()
