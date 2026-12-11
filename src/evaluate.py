"""Evaluate the candidate model on the independent test dataset."""

from __future__ import annotations

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from pipeline_utils import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_PATH,
    METRICS_PATH,
    TEST_PATH,
    read_json,
    sha256,
    write_json,
)


def check_required_files() -> None:
    required_files = (
        CANDIDATE_PATH,
        CANDIDATE_METADATA_PATH,
        TEST_PATH,
    )

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Fichier requis introuvable : {file_path}. "
                "Veuillez exécuter train.py au préalable."
            )


def verify_integrity(metadata: dict) -> tuple[str, str]:
    model_digest = sha256(CANDIDATE_PATH)
    test_digest = sha256(TEST_PATH)

    if model_digest != metadata["model_sha256"]:
        raise ValueError(
            "Échec du contrôle d'intégrité du modèle candidat."
        )

    if test_digest != metadata["test_sha256"]:
        raise ValueError(
            "Le jeu de test diffère de celui enregistré."
        )

    return model_digest, test_digest


def compute_metrics(
    y_true,
    probabilities,
    threshold: float,
    baseline_class: int,
) -> dict:

    predictions = (probabilities >= threshold).astype(int)

    baseline = np.full(
        len(y_true),
        baseline_class,
        dtype=int,
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "f1_threshold_05": float(
            f1_score(
                y_true,
                probabilities >= 0.5,
                zero_division=0,
            )
        ),
        "baseline_class": baseline_class,
        "baseline_f1": float(
            f1_score(y_true, baseline, zero_division=0)
        ),
    }


def main() -> None:

    # Vérification des fichiers et de leur intégrité
    check_required_files()

    metadata = read_json(CANDIDATE_METADATA_PATH)
    model_digest, test_digest = verify_integrity(metadata)

    # Chargement du modèle et des données de test
    model = joblib.load(CANDIDATE_PATH)

    test_data = pd.read_csv(
        TEST_PATH,
        keep_default_na=False,
        na_values=[""],
    )

    features = test_data[metadata["features"]]
    target = test_data[metadata["target"]].astype(int)

    decision_threshold = float(metadata["threshold"])

    # Prédiction sans réentraînement ni optimisation
    probabilities = model.predict_proba(features)[:, 1]

    scores = compute_metrics(
        target,
        probabilities,
        decision_threshold,
        metadata["baseline_class"],
    )

    # Construction du rapport d'évaluation
    evaluation_report = {
        "run_id": metadata["run_id"],
        "model_sha256": model_digest,
        "test_sha256": test_digest,
        "candidate_metadata_sha256": sha256(
            CANDIDATE_METADATA_PATH
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": len(test_data),
        "threshold": decision_threshold,
        **scores,
    }

    write_json(METRICS_PATH, evaluation_report)

    print("\n--- Résultats de l'évaluation ---")
    print(f"F1-score du candidat : {scores['f1']:.4f}")
    print(f"F1-score de référence : {scores['baseline_f1']:.4f}")
    print(f"[SUCCESS] Rapport sauvegardé dans : {METRICS_PATH}")


if __name__ == "__main__":
    main()