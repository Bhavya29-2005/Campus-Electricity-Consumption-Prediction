
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import pandas as pd

app = FastAPI(title="Campus Electricity Prediction API")

MODEL_PATH = Path("models/production_model.pkl")

class PredictionInput(BaseModel):
    occupancy: float = Field(ge=0)
    lab_hours: float = Field(ge=0)
    equipment_hours: float = Field(ge=0)
    temperature_c: float
    ac_hours: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: PredictionInput):
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Production model is not available yet"
        )

    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([data.model_dump()])

    df["total_activity_hours"] = (
        df["lab_hours"] + df["equipment_hours"]
    )
    df["occupancy_per_lab_hour"] = (
        df["occupancy"] / (df["lab_hours"] + 1)
    )
    df["cooling_load_index"] = (
        df["temperature_c"] * df["ac_hours"]
    )

    prediction = model.predict(df)[0]

    return {"predicted_consumption_kwh": round(float(prediction), 2)}
