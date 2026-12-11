"""Configuration commune et fonctions utilitaires du pipeline MLOps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


# Répertoires principaux du projet
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REGISTRY_DIR = ROOT / "registry"
REPORTS_DIR = ROOT / "reports"
SPLITS_DIR = DATA_DIR / "splits"


# Emplacements des artefacts du pipeline
CANDIDATE_PATH = MODELS_DIR / "candidate.joblib"
CANDIDATE_METADATA_PATH = REGISTRY_DIR / "candidate.json"
TEST_PATH = SPLITS_DIR / "test.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"


# Définition des variables du dataset
NUM_COLS = [
    "tenure_months",
    "num_complaints",
    "avg_session_minutes",
]

CAT_COLS = [
    "plan_type",
    "region",
]

FEATURES = NUM_COLS + CAT_COLS
TARGET = "churn"


def read_json(path: Path) -> Any:
    """Charge le contenu d'un fichier JSON."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    """Enregistre les données dans un fichier JSON formaté."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            value,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")


def sha256(path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier par blocs."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            digest.update(block)

    return digest.hexdigest()