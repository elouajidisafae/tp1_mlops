from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator


# Configuration des chemins du projet
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = BASE_DIR / "models"
ACTIVE_MODEL_FILE = BASE_DIR / "registry" / "current_model.txt"
PREDICTION_LOG = BASE_DIR / "logs" / "predictions.log"

app = FastAPI(title="Customer Churn Prediction API")


# Validation des données reçues
class PredictRequest(BaseModel):
    tenure_months: int = Field(..., ge=0, le=200)
    num_complaints: int = Field(..., ge=0, le=50)
    avg_session_minutes: float = Field(..., ge=0.0, le=500.0)
    plan_type: str
    region: str
    request_id: str | None = None

    @field_validator("plan_type", "region")
    @classmethod
    def check_text_field(cls, value: str) -> str:
        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError("A non-empty value is required.")

        return cleaned_value


# Gestion du modèle actif
class ModelManager:

    def __init__(self):
        self.model_name: str | None = None
        self.model: Any = None

    @staticmethod
    def get_active_model() -> str:
        if not ACTIVE_MODEL_FILE.is_file():
            raise FileNotFoundError(
                "Aucun modèle actif. Exécutez le pipeline "
                "d'entraînement et de validation."
            )

        active_name = ACTIVE_MODEL_FILE.read_text(
            encoding="utf-8"
        ).strip()

        if not active_name:
            raise FileNotFoundError(
                "Le registre ne contient aucune version active."
            )

        return active_name

    def load(self) -> tuple[str, Any]:
        active_name = self.get_active_model()

        if self.model_name == active_name and self.model is not None:
            return active_name, self.model

        model_path = MODEL_DIRECTORY / active_name

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Le fichier du modèle est indisponible : {model_path}"
            )

        self.model = joblib.load(model_path)
        self.model_name = active_name

        return active_name, self.model


model_manager = ModelManager()


# Préparation des variables d'entrée
def prepare_features(request: PredictRequest) -> dict[str, Any]:
    return {
        "tenure_months": request.tenure_months,
        "num_complaints": request.num_complaints,
        "avg_session_minutes": request.avg_session_minutes,
        "plan_type": request.plan_type.strip().lower(),
        "region": request.region.strip().upper(),
    }


# Enregistrement des prédictions
def save_prediction(result: dict[str, Any]) -> None:
    PREDICTION_LOG.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    record = json.dumps(result, ensure_ascii=False)

    with PREDICTION_LOG.open("a", encoding="utf-8") as file:
        file.write(record + "\n")


# Vérification de la disponibilité du modèle
@app.get("/health")
def health() -> dict[str, Any]:
    try:
        return {
            "status": "ok",
            "current_model": model_manager.get_active_model(),
        }

    except Exception as error:
        return {
            "status": "error",
            "detail": str(error),
        }


# Service de prédiction
@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:

    request_id = (req.request_id or "").strip()

    if not request_id:
        request_id = str(uuid4())

    try:
        version, estimator = model_manager.load()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error

    features = prepare_features(req)
    input_data = pd.DataFrame([features])

    start_time = time.perf_counter()

    try:
        probability = float(
            estimator.predict_proba(input_data)[0][1]
        )

        prediction = int(probability >= 0.5)

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Impossible de calculer la prédiction : {error}"
        ) from error

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    result = {
        "request_id": request_id,
        "model_version": version,
        "prediction": prediction,
        "probability": round(probability, 6),
        "latency_ms": round(elapsed_ms, 3),
        "features": features,
        "ts": int(time.time()),
    }

    save_prediction(result)

    return result