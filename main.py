from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("injury_model.joblib")
features = joblib.load("model_features.joblib")

class AthleteData(BaseModel):
    heart_rate: float
    body_temperature: float
    hydration_level: float
    sleep_quality: float
    recovery_score: float
    stress_level: float
    muscle_activity: float
    joint_angles: float
    gait_speed: float
    cadence: float
    step_count: float
    jump_height: float
    ground_reaction_force: float
    range_of_motion: float
    ambient_temperature: float
    humidity: float
    altitude: float
    playing_surface: int
    training_intensity: float
    training_duration: float
    training_load: float
    fatigue_index: float
    sport_type: int
    gender: int
    age: float
    bmi: float

@app.post("/predict")
def predict(data: AthleteData):
    row = data.dict()

    row["recovery_load_ratio"] = row["training_load"] / (row["recovery_score"] + 1)
    row["fatigue_recovery_ratio"] = row["fatigue_index"] / (row["recovery_score"] + 1)
    row["overall_wellness"] = (
        row["sleep_quality"] + row["hydration_level"] + row["recovery_score"] - row["stress_level"]
    ) / 4
    row["training_stress"] = row["training_load"] * row["training_intensity"]
    row["heat_stress"] = row["ambient_temperature"] * (100 - row["hydration_level"])

    X = pd.DataFrame([row])
    X = X[features]

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    if probability < 0.40:
        risk_level = "Low Risk"
        recommendation = "Continue normal training"
    elif probability < 0.70:
        risk_level = "Medium Risk"
        recommendation = "Reduce training load and monitor recovery"
    else:
        risk_level = "High Risk"
        recommendation = "Reduce intensity, increase recovery, and consider medical assessment"

    return {
        "injury_prediction": prediction,
        "injury_probability": probability,
        "risk_level": risk_level,
        "recommendation": recommendation
    }