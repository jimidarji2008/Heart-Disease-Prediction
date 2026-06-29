from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(title="Heart Disease Prediction API")

# Load Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))

# Input Schema
class HeartInput(BaseModel):
    age: int
    cp: int
    trestbps: int
    chol: int
    thalach: int
    oldpeak: float

@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API Running"}

@app.post("/predict")
def predict(data: HeartInput):

    input_df = pd.DataFrame([{
        "age": data.age,
        "cp": data.cp,
        "trestbps": data.trestbps,
        "chol": data.chol,
        "thalach": data.thalach,
        "oldpeak": data.oldpeak
    }])

    prediction = model.predict(input_df)[0]

    result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"

    return {
        "prediction": int(prediction),
        "result": result
    }