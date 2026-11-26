import backend.main as main_module
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


# ================= HEALTH TEST =================

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


# ================= HOME TEST =================

def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200


# ================= HISTORY TEST =================

def test_history_endpoint():
    response = client.get("/history")

    assert response.status_code == 200
    assert "total_predictions" in response.json()
    assert "history" in response.json()


# ================= HISTORY STATS TEST =================

def test_history_stats_endpoint():
    response = client.get("/history/stats")

    assert response.status_code == 200
    assert "total_predictions" in response.json()
    assert "fraud_predictions" in response.json()
    assert "legitimate_predictions" in response.json()


# ================= VALID PAYLOAD =================

def get_valid_payload():
    payload = {
        "Time": 1000,
        "Amount": 100,
        "threshold": 0.30
    }

    for i in range(1, 29):
        payload[f"V{i}"] = 0.0

    return payload


# ================= VALIDATION TESTS =================

def test_negative_amount_rejected():
    payload = get_valid_payload()
    payload["Amount"] = -100

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_threshold_rejected():
    payload = get_valid_payload()
    payload["threshold"] = 1.5

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_feature_rejected():
    payload = get_valid_payload()
    payload.pop("V28")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


# ================= PREDICTION TESTS =================

def test_valid_prediction():
    payload = get_valid_payload()

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_prediction_response_structure():
    payload = get_valid_payload()

    response = client.post("/predict", json=payload)

    data = response.json()

    assert "prediction" in data
    assert "fraud_probability" in data


def test_prediction_probability_range():
    payload = get_valid_payload()

    response = client.post("/predict", json=payload)

    data = response.json()

    probability = data["fraud_probability"]

    assert 0 <= probability <= 1


def test_prediction_label():
    payload = get_valid_payload()

    response = client.post("/predict", json=payload)

    data = response.json()

    assert data["prediction"] in ["FRAUD", "LEGITIMATE"]
def test_prediction_saved_to_history():
    # Get history before prediction
    history_before = client.get("/history").json()
    count_before = history_before["total_predictions"]

    # Make a prediction
    payload = get_valid_payload()
    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    # Get history after prediction
    history_after = client.get("/history").json()
    count_after = history_after["total_predictions"]

    # Verify prediction was saved
    assert count_after == count_before + 1
def test_prediction_error_handling(monkeypatch):

    class BrokenModel:
        def predict_proba(self, features):
            raise RuntimeError("Simulated model failure")

    # Temporarily replace the real model
    monkeypatch.setattr(main_module, "model", BrokenModel())

    payload = get_valid_payload()

    response = client.post("/predict", json=payload)

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "An internal error occurred while processing the prediction."
    )

def test_threshold_changes_prediction(monkeypatch):

    class MockModel:
        def predict_proba(self, features):
            return [[0.40, 0.60]]

    monkeypatch.setattr(main_module, "model", MockModel())

    # Threshold 0.50 -> FRAUD
    payload = get_valid_payload()
    payload["threshold"] = 0.50

    response_1 = client.post("/predict", json=payload)

    assert response_1.status_code == 200
    assert response_1.json()["prediction"] == "FRAUD"

    # Threshold 0.70 -> LEGITIMATE
    payload["threshold"] = 0.70

    response_2 = client.post("/predict", json=payload)

    assert response_2.status_code == 200
    assert response_2.json()["prediction"] == "LEGITIMATE"

def test_clear_history_endpoint(tmp_path, monkeypatch):

    # Use a temporary database instead of the real database
    test_db = tmp_path / "test_history.db"
    monkeypatch.setattr(main_module, "DB_PATH", test_db)

    # Initialize the temporary database
    main_module.initialize_database()

    # Insert a test record
    import sqlite3

    conn = sqlite3.connect(test_db)

    conn.execute("""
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
        "2026-11-27T04:00:00",
        1000,
        100,
        0.60,
        0.30,
        "FRAUD"
    ))

    conn.commit()
    conn.close()

    # Confirm one record exists
    before = client.get("/history").json()
    assert before["total_predictions"] == 1

    # Clear history
    response = client.delete("/history")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Prediction history cleared successfully"
    )

    # Confirm database is empty
    after = client.get("/history").json()
    assert after["total_predictions"] == 0
