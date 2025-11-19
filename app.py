from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load model + training columns
model = joblib.load("lead_model.pkl")
columns = joblib.load("columns.pkl")

@app.get("/")
def home():
    return {"message": "Lead Scoring API running successfully!"}

@app.post("/predict")
def predict(data: dict):

    # Convert input to DataFrame
    df = pd.DataFrame([data])

    # One-hot encode like training
    df = pd.get_dummies(df)

    # Match training columns (missing → 0)
    df = df.reindex(columns=columns, fill_value=0)

    # Predict
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])

    return {
        "high_quality_lead": pred,
        "probability": round(prob, 4)
    }
