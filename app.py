import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "maternal_risk_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


class PredictionRequest(BaseModel):
    Age: float
    SystolicBP: float
    DiastolicBP: float
    BS: float
    BodyTemp: float
    HeartRate: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    feature_names = metadata["feature_names"]
    class_labels = metadata["class_labels"]
    if list(model.feature_names_in_) != feature_names:
        raise ValueError("Saved model features do not match model_metadata.json")
    if list(model.classes_) != class_labels:
        raise ValueError("Saved model classes do not match model_metadata.json")

    app.state.model = model
    app.state.feature_names = feature_names
    app.state.class_labels = class_labels
    yield


app = FastAPI(
    title="Maternal Health Risk API",
    description="Educational prediction demo; not for clinical decisions.",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "message": "Maternal Health Risk API",
        "docs": "/docs",
        "health": "/health",
        "prediction": "POST /predict",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    body: PredictionRequest, request: Request
) -> dict[str, object]:
    model = request.app.state.model
    features = pd.DataFrame(
        [body.model_dump()], columns=request.app.state.feature_names
    )
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return {
        "risk_level": str(prediction),
        "class_probabilities": {
            label: float(probability)
            for label, probability in zip(
                request.app.state.class_labels, probabilities
            )
        },
    }
