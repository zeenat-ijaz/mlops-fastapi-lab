from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(__file__).parent / "model.joblib"
bundle = joblib.load(MODEL_PATH)
model, class_names = bundle["model"], bundle["classes"]

app = FastAPI(title="MLOps FastAPI Lab - Iris Classifier")


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def root():
    return {"status": "ok", "message": "Iris model is live. Open /docs to test."}


@app.post("/predict")
def predict(x: IrisInput):
    row = [[x.sepal_length, x.sepal_width, x.petal_length, x.petal_width]]
    idx = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0]
    return {"prediction": class_names[idx], "class_id": idx, "confidence": round(float(proba[idx]), 4)}
