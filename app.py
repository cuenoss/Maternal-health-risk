import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "maternal_risk_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


class PredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    Age: float = Field(ge=10, le=70, description="Age in years")
    SystolicBP: float = Field(
        ge=50, le=250, description="Systolic pressure in mmHg"
    )
    DiastolicBP: float = Field(
        ge=30, le=150, description="Diastolic pressure in mmHg"
    )
    BS: float = Field(ge=1, le=50, description="Blood sugar in mmol/L")
    BodyTemp: float = Field(
        ge=80, le=110, description="Body temperature in degrees Fahrenheit"
    )
    HeartRate: float = Field(ge=20, le=250, description="Heart rate in bpm")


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
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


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
