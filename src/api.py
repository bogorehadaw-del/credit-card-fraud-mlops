
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat
from pathlib import Path
import joblib
import pandas as pd

# Load the trained model
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fraud_model.joblib"

model = joblib.load(MODEL_PATH)

# Get model feature names
FEATURES = list(model.feature_names_in_)

# Create FastAPI application
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Detect fraudulent transactions using XGBoost",
    version="1.0"
)

# Define input data
class Transaction(BaseModel):
    features: list[FiniteFloat] = Field(
        min_length=30,
        max_length=30
    )

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Detection API",
        "status": "running"
    }

# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }

# Prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):

    data = pd.DataFrame(
        [transaction.features],
        columns=FEATURES
    )

    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "result": "Fraud" if prediction == 1 else "Normal"
    }
