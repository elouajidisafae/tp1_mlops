"""Nettoyage et contrôle qualité des données de churn client."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd


# Configuration des fichiers
ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = ROOT / "data"

RAW_PATH: Final[Path] = DATA_DIR / "raw.csv"
PROCESSED_PATH: Final[Path] = DATA_DIR / "processed.csv"
TRAIN_STATS_PATH: Final[Path] = ROOT / "registry" / "train_stats.json"


# Définition du schéma attendu
NUMERIC_COLUMNS = [
    "tenure_months",
    "num_complaints",
    "avg_session_minutes",
]

CATEGORICAL_COLUMNS = [
    "plan_type",
    "region",
]

EXPECTED_COLUMNS = set(
    NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["churn"]
)

MAX_MISSING_RATE = 0.05


def data_quality_checks(df: pd.DataFrame) -> None:
    """Contrôle le schéma, les valeurs manquantes et les types."""

    missing_columns = EXPECTED_COLUMNS.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Schéma incomplet : colonnes absentes {missing_columns}"
        )

    missing_rates = df.isna().mean()

    invalid_rates = missing_rates[
        missing_rates > MAX_MISSING_RATE
    ]

    if not invalid_rates.empty:
        raise ValueError(
            "Le taux de valeurs manquantes dépasse 5 % : "
            f"{invalid_rates.to_dict()}"
        )

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Type invalide pour '{column}' : "
                "une variable numérique est attendue."
            )


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les transformations de nettoyage."""

    cleaned = df.copy()

    # Correction des durées négatives
    cleaned["avg_session_minutes"] = (
        cleaned["avg_session_minutes"].clip(lower=0.0)
    )

    # Harmonisation des variables catégorielles
    transformations = {
        "plan_type": "lower",
        "region": "upper",
    }

    for column, operation in transformations.items():

        values = cleaned[column].astype(str).str.strip()

        if operation == "lower":
            cleaned[column] = values.str.lower()
        else:
            cleaned[column] = values.str.upper()

    return cleaned


def compute_numeric_stats(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, dict[str, float]]:
    """Calcule les statistiques descriptives des variables numériques."""

    return {
        column: {
            "mean": float(df[column].mean()),
            "std": float(df[column].std(ddof=1) or 1.0),
        }
        for column in numeric_cols
    }


def load_raw_dataset() -> pd.DataFrame:
    """Charge les données brutes en préservant le code régional NA."""

    if not RAW_PATH.is_file():
        raise FileNotFoundError(
            f"Source de données indisponible : {RAW_PATH}. "
            "Exécutez generate_data.py avant le prétraitement."
        )

    return pd.read_csv(
        RAW_PATH,
        keep_default_na=False,
        na_values=[""],
    )


def main() -> None:
    print("=== Prétraitement des données clients ===")

    raw_dataset = load_raw_dataset()

    processed_dataset = clean_raw_data(raw_dataset)

    data_quality_checks(processed_dataset)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    processed_dataset.to_csv(
        PROCESSED_PATH,
        index=False,
    )

    print("[OK] Contrôles qualité validés.")
    print(f"Nombre de lignes traitées : {len(processed_dataset)}")
    print(f"Nombre de colonnes : {len(processed_dataset.columns)}")
    print(f"[SUCCESS] Dataset nettoyé enregistré : {PROCESSED_PATH}")


if __name__ == "__main__":
    main()