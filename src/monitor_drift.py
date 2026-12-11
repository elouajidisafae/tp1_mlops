"""Surveillance des dérives entre les données d'entraînement et de production."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final

import pandas as pd


# Configuration du monitoring
MONITORING_TOKEN: str | None = os.getenv("MONITORING_TOKEN")

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
TRAIN_STATS_PATH: Final[Path] = ROOT / "registry" / "train_stats.json"
LOG_PATH: Final[Path] = ROOT / "logs" / "predictions.log"

MONITORED_FEATURES = (
    "tenure_months",
    "num_complaints",
    "avg_session_minutes",
)


def load_training_statistics() -> dict:
    """Charge les statistiques de référence."""

    if not TRAIN_STATS_PATH.exists():
        raise FileNotFoundError(
            "Statistiques d'entraînement indisponibles. "
            "Exécutez prepare_data.py au préalable."
        )

    return json.loads(
        TRAIN_STATS_PATH.read_text(encoding="utf-8")
    )


def load_recent_predictions(last_n: int) -> pd.DataFrame:
    """Récupère les dernières prédictions enregistrées."""

    if not LOG_PATH.exists():
        print(
            "[INFO] Aucun historique de prédiction disponible. "
            "Effectuez d'abord des requêtes sur /predict."
        )
        return pd.DataFrame()

    with LOG_PATH.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line.strip())
            for line in file
            if line.strip()
        ]

    if not records:
        print("[INFO] L'historique des prédictions est vide.")
        return pd.DataFrame()

    return pd.json_normalize(records[-last_n:])


def validate_features(data: pd.DataFrame) -> bool:
    """Vérifie la présence des variables surveillées."""

    missing = [
        f"features.{feature}"
        for feature in MONITORED_FEATURES
        if f"features.{feature}" not in data.columns
    ]

    if missing:
        print(f"[WARNING] Variables indisponibles : {missing}")
        return False

    return True


def calculate_drift_score(
    production_mean: float,
    reference_mean: float,
    reference_std: float,
) -> float:
    """Calcule l'écart normalisé entre production et entraînement."""

    denominator = reference_std if reference_std > 1e-9 else 1.0

    return abs(production_mean - reference_mean) / denominator


def analyze_drift(
    data: pd.DataFrame,
    statistics: dict,
    threshold: float,
) -> int:
    """Analyse les variables numériques et compte les alertes."""

    alert_count = 0

    print(f"\n=== Analyse des {len(data)} dernières prédictions ===")

    for feature in MONITORED_FEATURES:

        current_mean = float(data[f"features.{feature}"].mean())

        reference_mean = float(statistics[feature]["mean"])
        reference_std = float(statistics[feature]["std"])

        drift_score = calculate_drift_score(
            current_mean,
            reference_mean,
            reference_std,
        )

        print(f"\nVariable : {feature}")
        print(f"  Moyenne production    : {current_mean:.3f}")
        print(f"  Moyenne entraînement : {reference_mean:.3f}")
        print(f"  Score de dérive      : {drift_score:.3f}")

        if drift_score >= threshold:
            alert_count += 1

            print(
                f"  [ALERTE] Dérive potentielle détectée "
                f"(score >= {threshold})."
            )

    return alert_count


def display_summary(alert_count: int) -> None:
    """Présente le bilan du monitoring."""

    print("\n=== Bilan du monitoring ===")

    if alert_count == 0:
        print("[OK] Aucune dérive détectée.")
        return

    print(f"[WARNING] Nombre d'alertes : {alert_count}")
    print(
        "Une analyse complémentaire est recommandée "
        "avant un éventuel réentraînement."
    )

    if MONITORING_TOKEN:
        print(
            "[INFO] Une intégration avec un service "
            "de monitoring externe est possible."
        )


def main(last_n: int = 200, z_threshold: float = 3.0) -> None:

    statistics = load_training_statistics()
    predictions = load_recent_predictions(last_n)

    if predictions.empty:
        return

    if not validate_features(predictions):
        return

    alerts = analyze_drift(
        predictions,
        statistics,
        z_threshold,
    )

    display_summary(alerts)


if __name__ == "__main__":
    main()