# Credit Card Fraud Detection System

A machine learning-powered credit card fraud detection system that predicts whether a financial transaction is legitimate or potentially fraudulent. The project combines trained ML models, a FastAPI backend, SQLite prediction history, automated API testing, and a Streamlit dashboard.

## Features

- **Machine Learning Prediction:** Predicts fraudulent transactions using a trained Random Forest classifier.
- **Probability-Based Detection:** Evaluates fraud probability against a configurable detection threshold.
- **REST API:** Built with FastAPI for transaction prediction and history management.
- **Prediction History:** Stores prediction records in SQLite.
- **Statistics API:** Tracks total, fraudulent and legitimate predictions.
- **History Management:** Retrieve and clear saved prediction records.
- **Input Validation:** Validates transaction input through Pydantic schemas.
- **Automated Testing:** API test suite with 15 passing tests.
- **Interactive Dashboard:** Streamlit dashboard connected to the backend API.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Scikit-learn | Machine learning |
| Pandas | Data processing |
| FastAPI | REST API |
| Streamlit | Dashboard |
| SQLite | Prediction history |
| Plotly | Data visualization |
| Pytest | Automated testing |
| Requests | API integration |

## Project Architecture

```text
credit-card-fraud-detection/
│
├── backend/
│   ├── main.py
│   └── schemas.py
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── reports/
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── tests/
│
├── app.py
├── requirements.txt
└── .gitignore
```

## Machine Learning

The project uses trained classification models for fraud detection.

- Random Forest Classifier
- Logistic Regression

The prediction API uses the trained Random Forest model.

The prediction threshold can be adjusted to control the classification decision based on the estimated fraud probability.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Health check |
| POST | `/predict` | Predict transaction fraud |
| GET | `/history` | Retrieve prediction history |
| GET | `/history/stats` | Retrieve prediction statistics |
| DELETE | `/history` | Clear prediction history |

## API Documentation

FastAPI provides interactive API documentation through Swagger UI.

Run the backend and open:

```text
http://127.0.0.1:8000/docs
```

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/saiteja0519/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the credit card fraud detection dataset and place it at:

```text
data/creditcard.csv
```

The dataset is not included in this repository due to its size.

### 5. Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Streamlit dashboard

Open a second terminal:

```bash
streamlit run app.py
```

## Testing

The backend API test suite was executed using Pytest.

**Test results: 15 passed**

The API was also manually tested through Swagger UI, including:

- Health check
- Transaction prediction
- Prediction history retrieval
- Prediction statistics
- History deletion
- Threshold-based classification

## Project Status

- [x] Machine learning model training
- [x] Model serialization
- [x] Standalone prediction script
- [x] FastAPI backend
- [x] Input validation
- [x] Prediction history database
- [x] Statistics endpoint
- [x] History deletion endpoint
- [x] API automated testing
- [x] Swagger verification
- [x] Initial Streamlit dashboard
- [ ] Complete transaction analysis interface
- [ ] Complete history dashboard and visualizations

## Limitations

- Model performance depends on the quality and distribution of the training data.
- The fraud detection threshold affects the balance between false positives and false negatives.
- Predictions are model-based assessments and should not be treated as definitive financial decisions.
- The dataset is not included in the repository.

## Author

**Borra Kasi Naga Sai Lakshmi**

GitHub: [@saiteja0519](https://github.com/saiteja0519)

---

Developed as a machine learning and backend engineering project exploring fraud detection, REST APIs, data processing, database integration and dashboard development.
