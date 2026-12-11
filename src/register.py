"""Validation, versionnement et activation des modèles de churn."""

from __future__ import annotations

import argparse
import math
import shutil
from datetime import datetime, timezone

from pipeline_utils import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_PATH,
    METRICS_PATH,
    MODELS_DIR,
    REGISTRY_DIR,
    TEST_PATH,
    read_json,
    sha256,
    write_json,
)


HISTORY_PATH = REGISTRY_DIR / "metadata.json"
ACTIVE_MODEL_PATH = MODELS_DIR / "model.joblib"
ACTIVE_METADATA_PATH = REGISTRY_DIR / "current_model.json"
ACTIVE_VERSION_PATH = REGISTRY_DIR / "current_model.txt"


def validate_gate(threshold: float) -> None:
    """Vérifie la validité du seuil de performance."""

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            "Le seuil F1 doit être une valeur comprise entre 0 et 1."
        )


def verify_evaluation(metadata: dict, metrics: dict) -> None:
    """Contrôle la cohérence du rapport avec le candidat évalué."""

    expected_values = {
        "run_id": metadata["run_id"],
        "model_sha256": sha256(CANDIDATE_PATH),
        "test_sha256": sha256(TEST_PATH),
        "candidate_metadata_sha256": sha256(
            CANDIDATE_METADATA_PATH
        ),
        "threshold": metadata["threshold"],
    }

    inconsistent_fields = [
        key
        for key, value in expected_values.items()
        if metrics.get(key) != value
    ]

    if inconsistent_fields:
        raise ValueError(
            f"Rapport d'évaluation incohérent : {inconsistent_fields}. "
            "Exécutez de nouveau evaluate.py."
        )

    if metadata["model_sha256"] != expected_values["model_sha256"]:
        raise ValueError(
            "L'intégrité du modèle candidat n'est plus garantie. "
            "Relancez train.py puis evaluate.py."
        )

    if metadata["test_sha256"] != expected_values["test_sha256"]:
        raise ValueError(
            "Les données de test ont été modifiées. "
            "Relancez train.py."
        )

    for metric_name in ("f1", "baseline_f1"):
        score = metrics[metric_name]

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(
                f"Valeur incorrecte pour la métrique {metric_name}."
            )


def passes_quality_gate(metrics: dict, threshold: float) -> bool:
    """Détermine si le candidat satisfait les critères de validation."""

    candidate_f1 = metrics["f1"]
    reference_f1 = metrics["baseline_f1"]

    meets_threshold = candidate_f1 >= threshold
    exceeds_baseline = candidate_f1 > reference_f1

    return meets_threshold and exceeds_baseline


def register_candidate(
    metadata: dict,
    metrics: dict,
    threshold: float,
    accepted: bool,
) -> dict:
    """Archive une version du candidat avec ses métadonnées."""

    version_name = f"churn_model_{metadata['run_id']}.joblib"

    shutil.copyfile(
        CANDIDATE_PATH,
        MODELS_DIR / version_name,
    )

    return {
        **metadata,
        "model_file": version_name,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "gate_f1": threshold,
        "passed_gate": accepted,
    }


def update_registry(entry: dict) -> None:
    """Actualise l'historique sans dupliquer les exécutions."""

    history = (
        read_json(HISTORY_PATH)
        if HISTORY_PATH.exists()
        else []
    )

    updated_history = [
        record
        for record in history
        if record.get("run_id") != entry["run_id"]
    ]

    updated_history.append(entry)

    write_json(HISTORY_PATH, updated_history)


def activate_model(entry: dict) -> None:
    """Définit le candidat accepté comme modèle courant."""

    version_name = entry["model_file"]

    shutil.copyfile(
        MODELS_DIR / version_name,
        ACTIVE_MODEL_PATH,
    )

    write_json(ACTIVE_METADATA_PATH, entry)

    ACTIVE_VERSION_PATH.write_text(
        version_name,
        encoding="utf-8",
    )


def main(gate_f1: float = 0.70) -> bool:

    validate_gate(gate_f1)

    metadata = read_json(CANDIDATE_METADATA_PATH)
    metrics = read_json(METRICS_PATH)

    verify_evaluation(metadata, metrics)

    accepted = passes_quality_gate(metrics, gate_f1)

    entry = register_candidate(
        metadata,
        metrics,
        gate_f1,
        accepted,
    )

    update_registry(entry)

    print("=== Validation du modèle candidat ===")
    print(f"F1-score obtenu : {metrics['f1']:.4f}")
    print(f"Seuil requis : {gate_f1:.4f}")
    print(f"F1-score de référence : {metrics['baseline_f1']:.4f}")

    if accepted:
        activate_model(entry)

        print("[SUCCESS] Quality Gate validé.")
        print(f"Version activée : {entry['model_file']}")

    else:
        print("[FAILED] Le candidat ne satisfait pas les critères.")
        print("La version actuellement active reste inchangée.")

    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--gate-f1",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    raise SystemExit(
        0 if main(gate_f1=args.gate_f1) else 1
    )