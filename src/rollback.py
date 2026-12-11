"""Restauration d'une version validée du modèle dans le registre local."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib


# Configuration du registre
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REGISTRY_DIR = ROOT / "registry"

METADATA_PATH = REGISTRY_DIR / "metadata.json"
CURRENT_MODEL_PATH = REGISTRY_DIR / "current_model.txt"
CURRENT_METADATA_PATH = REGISTRY_DIR / "current_model.json"
TRAIN_STATS_PATH = REGISTRY_DIR / "train_stats.json"
MODEL_ALIAS_PATH = MODELS_DIR / "model.joblib"

NUM_COLS = [
    "tenure_months",
    "num_complaints",
    "avg_session_minutes",
]


def write_json(path: Path, value) -> None:
    """Enregistre les informations au format JSON."""

    content = json.dumps(
        value,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    path.write_text(content + "\n", encoding="utf-8")


def load_accepted_models() -> list[dict]:
    """Récupère uniquement les modèles ayant passé le Quality Gate."""

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Historique du registre indisponible. "
            "Exécutez d'abord le script d'enregistrement."
        )

    history = json.loads(
        METADATA_PATH.read_text(encoding="utf-8-sig")
    )

    accepted_models = [
        entry
        for entry in history
        if entry.get("passed_gate") is True
    ]

    if not accepted_models:
        raise ValueError(
            "Le registre ne contient aucune version validée."
        )

    return accepted_models


def get_current_version() -> str | None:
    """Identifie la version actuellement active."""

    if not CURRENT_MODEL_PATH.exists():
        return None

    return CURRENT_MODEL_PATH.read_text(
        encoding="utf-8-sig"
    ).strip()


def select_model(
    accepted_models: list[dict],
    current: str | None,
    target: str | None,
) -> dict:
    """Sélectionne une version précise ou la précédente version acceptée."""

    if target is not None:
        for entry in accepted_models:
            if entry["model_file"] == target:
                return entry

        raise ValueError(
            f"La version '{target}' est inconnue ou non validée."
        )

    versions = [
        entry["model_file"]
        for entry in accepted_models
    ]

    if current not in versions:
        raise ValueError(
            "La version active ne figure pas parmi les modèles acceptés. "
            "Indiquez une version valide avec --target."
        )

    current_index = versions.index(current)

    if current_index == 0:
        raise ValueError(
            "Aucune version validée antérieure n'est disponible."
        )

    return accepted_models[current_index - 1]


def verify_model_file(entry: dict) -> Path:
    """Vérifie la disponibilité et l'intégrité du modèle sélectionné."""

    filename = entry["model_file"]

    if Path(filename).name != filename:
        raise ValueError(
            "Le nom du modèle ne doit pas contenir de chemin."
        )

    model_path = MODELS_DIR / filename

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Fichier modèle indisponible : {model_path}"
        )

    reference_hash = entry.get("model_sha256")

    if reference_hash:
        calculated_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if calculated_hash != reference_hash:
            raise ValueError(
                "Échec du contrôle SHA-256 du modèle sélectionné."
            )

    return model_path


def recover_threshold(entry: dict) -> float:
    """Récupère et valide le seuil de classification enregistré."""

    threshold = entry.get("threshold")

    if threshold is None:
        threshold = entry.get("metrics", {}).get("best_threshold")

    if threshold is None:
        raise ValueError(
            "Aucun seuil de classification associé à cette version."
        )

    threshold = float(threshold)

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            "Le seuil de classification enregistré est invalide."
        )

    return threshold


def recover_training_stats(model_path: Path) -> dict:
    """Restaure les statistiques depuis le scaler du modèle sauvegardé."""

    pipeline = joblib.load(model_path)

    preprocessor = pipeline.named_steps["prep"]
    scaler = preprocessor.named_transformers_["num"]

    if hasattr(scaler, "named_steps"):
        scaler = scaler.named_steps["scaler"]

    expected_size = len(NUM_COLS)

    dimensions = (
        len(scaler.mean_),
        len(scaler.var_),
        len(scaler.scale_),
    )

    if any(size != expected_size for size in dimensions):
        raise ValueError(
            "Les dimensions du scaler ne correspondent pas "
            "aux variables numériques attendues."
        )

    return {
        column: {
            "mean": float(mean),
            "std": math.sqrt(float(variance)),
            "scale": float(scale),
        }
        for column, mean, variance, scale in zip(
            NUM_COLS,
            scaler.mean_,
            scaler.var_,
            scaler.scale_,
        )
    }


def restore_model(
    model_path: Path,
    entry: dict,
    statistics: dict,
) -> None:
    """Synchronise le modèle actif et les fichiers du registre."""

    shutil.copyfile(model_path, MODEL_ALIAS_PATH)

    write_json(CURRENT_METADATA_PATH, entry)
    write_json(TRAIN_STATS_PATH, statistics)

    CURRENT_MODEL_PATH.write_text(
        entry["model_file"],
        encoding="utf-8",
    )


def main(target: str | None = None) -> None:

    accepted_models = load_accepted_models()
    previous_version = get_current_version()

    selected = select_model(
        accepted_models,
        previous_version,
        target,
    )

    model_path = verify_model_file(selected)
    threshold = recover_threshold(selected)
    statistics = recover_training_stats(model_path)

    restored_entry = {
        **selected,
        "threshold": threshold,
    }

    # Restauration uniquement après les contrôles de validation
    restore_model(
        model_path,
        restored_entry,
        statistics,
    )

    print("=== Restauration du modèle ===")
    print(f"Ancienne version : {previous_version or '(aucune)'}")
    print(f"Version restaurée : {selected['model_file']}")
    print(f"Seuil de classification : {threshold:.3f}")
    print("[SUCCESS] Modèle et métadonnées synchronisés.")
    print("[SUCCESS] Statistiques de référence restaurées.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--target",
        help="Nom de la version validée à restaurer.",
    )

    args = parser.parse_args()

    try:
        main(target=args.target)

    except (ValueError, FileNotFoundError) as error:
        parser.exit(
            status=1,
            message=f"[FAILED] Restauration impossible : {error}\n",
        )