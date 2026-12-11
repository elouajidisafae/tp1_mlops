"""Entraînement du modèle candidat et sélection du seuil sur la validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline_utils import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_PATH,
    CAT_COLS,
    FEATURES,
    MODELS_DIR,
    NUM_COLS,
    REGISTRY_DIR,
    ROOT,
    SPLITS_DIR,
    TARGET,
    sha256,
    write_json,
)


PROCESSED_DATA_PATH = ROOT / "data" / "processed.csv"
TRAIN_STATS_PATH = REGISTRY_DIR / "train_stats.json"


def load_dataset(path: Path) -> pd.DataFrame:
    """Charge et vérifie les données prétraitées."""

    if not path.exists():
        raise FileNotFoundError(
            "Dataset prétraité indisponible. "
            "Exécutez prepare_data.py au préalable."
        )

    dataset = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""],
    )

    dataset = dataset[FEATURES + [TARGET]].copy()

    if dataset.isna().any().any():
        raise ValueError(
            "Le dataset contient des valeurs manquantes. "
            "Un nettoyage supplémentaire est nécessaire."
        )

    if set(dataset[TARGET].unique()) != {0, 1}:
        raise ValueError(
            "La variable cible doit contenir les classes 0 et 1."
        )

    return dataset


def split_dataset(
    dataset: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Répartit les données en ensembles train, validation et test."""

    development_set, test_set = train_test_split(
        dataset,
        test_size=0.25,
        random_state=seed,
        stratify=dataset[TARGET],
    )

    train_set, validation_set = train_test_split(
        development_set,
        test_size=0.20,
        random_state=seed,
        stratify=development_set[TARGET],
    )

    return train_set, validation_set, test_set


def build_pipeline(seed: int) -> Pipeline:
    """Construit le pipeline de transformation et de classification."""

    preprocessing = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CAT_COLS,
            ),
        ]
    )

    classifier = LogisticRegression(
        max_iter=200,
        random_state=seed,
    )

    return Pipeline(
        steps=[
            ("prep", preprocessing),
            ("clf", classifier),
        ]
    )


def find_best_threshold(y_true, y_proba) -> tuple[float, float]:
    """Recherche le seuil maximisant le F1-score de validation."""

    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.linspace(0.1, 0.9, 81):

        threshold = float(threshold)
        predictions = y_proba >= threshold

        score = float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        )

        current_rank = (
            score,
            -abs(threshold - 0.5),
        )

        best_rank = (
            best_score,
            -abs(best_threshold - 0.5),
        )

        if current_rank > best_rank:
            best_threshold = threshold
            best_score = score

    return best_threshold, best_score


def save_splits(
    train_set: pd.DataFrame,
    validation_set: pd.DataFrame,
    test_set: pd.DataFrame,
) -> None:
    """Sauvegarde les trois partitions du dataset."""

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    partitions = {
        "train": train_set,
        "validation": validation_set,
        "test": test_set,
    }

    for name, partition in partitions.items():
        partition.to_csv(
            SPLITS_DIR / f"{name}.csv",
            index=False,
        )


def extract_training_stats(model: Pipeline) -> dict:
    """Récupère les statistiques apprises par le scaler."""

    scaler = (
        model.named_steps["prep"]
        .named_transformers_["num"]
    )

    statistics = {}

    for column, mean, variance, scale in zip(
        NUM_COLS,
        scaler.mean_,
        scaler.var_,
        scaler.scale_,
    ):
        statistics[column] = {
            "mean": float(mean),
            "std": float(np.sqrt(variance)),
            "scale": float(scale),
        }

    return statistics


def build_metadata(
    version: str,
    seed: int,
    threshold: float,
    validation_f1: float,
    train_set: pd.DataFrame,
    validation_set: pd.DataFrame,
    test_set: pd.DataFrame,
) -> dict:
    """Construit les informations de traçabilité du candidat."""

    return {
        "run_id": uuid4().hex,
        "version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sklearn_version": sklearn.__version__,
        "model_file": CANDIDATE_PATH.name,
        "model_sha256": sha256(CANDIDATE_PATH),
        "data_sha256": sha256(PROCESSED_DATA_PATH),
        "test_sha256": sha256(SPLITS_DIR / "test.csv"),
        "features": FEATURES,
        "target": TARGET,
        "threshold": threshold,
        "threshold_selected_on": "validation",
        "validation_f1": validation_f1,
        "baseline_class": int(train_set[TARGET].mode().iloc[0]),
        "split_rows": {
            "train": len(train_set),
            "validation": len(validation_set),
            "test": len(test_set),
        },
    }


def main(version: str = "v1", seed: int = 42) -> None:

    print("=== Entraînement du modèle de churn ===")

    # Chargement et partitionnement des données
    dataset = load_dataset(PROCESSED_DATA_PATH)

    train_set, validation_set, test_set = split_dataset(
        dataset,
        seed,
    )

    print(f"Entraînement : {len(train_set)} observations")
    print(f"Validation   : {len(validation_set)} observations")
    print(f"Test         : {len(test_set)} observations")

    # Apprentissage uniquement sur les données d'entraînement
    model = build_pipeline(seed)

    model.fit(
        train_set[FEATURES],
        train_set[TARGET],
    )

    # Optimisation du seuil uniquement sur la validation
    validation_probabilities = model.predict_proba(
        validation_set[FEATURES]
    )[:, 1]

    threshold, validation_f1 = find_best_threshold(
        validation_set[TARGET],
        validation_probabilities,
    )

    # Sauvegarde des partitions et du modèle candidat
    save_splits(train_set, validation_set, test_set)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, CANDIDATE_PATH)

    # Exportation des statistiques de référence
    statistics = extract_training_stats(model)
    write_json(TRAIN_STATS_PATH, statistics)

    # Enregistrement des métadonnées du candidat
    metadata = build_metadata(
        version,
        seed,
        threshold,
        validation_f1,
        train_set,
        validation_set,
        test_set,
    )

    write_json(CANDIDATE_METADATA_PATH, metadata)

    print("\n=== Résultats de la validation ===")
    print(f"Seuil optimal : {threshold:.2f}")
    print(f"F1-score de validation : {validation_f1:.4f}")
    print(f"[SUCCESS] Modèle sauvegardé : {CANDIDATE_PATH}")
    print(f"[SUCCESS] Statistiques exportées : {TRAIN_STATS_PATH}")
    print(f"[SUCCESS] Métadonnées : {CANDIDATE_METADATA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--version", default="v1")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    main(
        version=args.version,
        seed=args.seed,
    )