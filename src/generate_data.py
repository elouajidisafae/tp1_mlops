"""Génération de données synthétiques pour la prédiction du churn client."""

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd


# Configuration des chemins
ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = ROOT / "data"
RAW_PATH: Final[Path] = DATA_DIR / "raw.csv"


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Convertit les logits en probabilités."""
    return 1.0 / (1.0 + np.exp(-x))


def generate_customer_features(
    rng: np.random.Generator,
    n: int,
) -> dict[str, np.ndarray]:
    """Simule les caractéristiques des clients."""

    tenure = rng.integers(1, 60, size=n)
    complaints = rng.poisson(1.2, size=n)

    session_duration = rng.normal(35, 12, size=n)
    session_duration = np.clip(session_duration, 1, 120)

    subscription = rng.choice(
        ["basic", "premium"],
        size=n,
        p=[0.72, 0.28],
    )

    customer_region = rng.choice(
        ["NA", "EU", "AF", "AS"],
        size=n,
        p=[0.25, 0.30, 0.25, 0.20],
    )

    return {
        "tenure_months": tenure,
        "num_complaints": complaints,
        "avg_session_minutes": session_duration,
        "plan_type": subscription,
        "region": customer_region,
    }


def calculate_churn_probability(
    features: dict[str, np.ndarray],
) -> np.ndarray:
    """Estime le risque de départ selon les caractéristiques du client."""

    # Influence du type d'abonnement
    subscription_effect = np.where(
        features["plan_type"] == "premium",
        -0.35,
        0.0,
    )

    # Calcul du score logistique
    churn_score = (
        1.2
        + 0.55 * features["num_complaints"]
        - 0.03 * features["tenure_months"]
        - 0.02 * features["avg_session_minutes"]
        + subscription_effect
    )

    # Ajustements liés à la région
    churn_score += np.where(
        features["region"] == "EU", -0.05, 0.0
    )

    churn_score += np.where(
        features["region"] == "AF", 0.08, 0.0
    )

    return sigmoid(churn_score)


def generate_churn_dataset(
    n: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Construit un dataset de churn synthétique et reproductible."""

    rng = np.random.default_rng(seed)

    features = generate_customer_features(rng, n)

    probabilities = calculate_churn_probability(features)

    # Génération de la cible binaire
    churn_labels = rng.binomial(
        n=1,
        p=probabilities,
        size=n,
    )

    features["avg_session_minutes"] = np.round(
        features["avg_session_minutes"], 2
    )

    dataset = pd.DataFrame(features)
    dataset["churn"] = churn_labels

    return dataset


def main(n: int = 1200, seed: int = 42) -> None:
    """Génère et exporte les données au format CSV."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = generate_churn_dataset(n=n, seed=seed)
    dataset.to_csv(RAW_PATH, index=False)

    print("=== Génération des données clients ===")
    print(f"Nombre de clients : {len(dataset)}")
    print(f"Graine aléatoire : {seed}")
    print(f"[SUCCESS] Données sauvegardées dans : {RAW_PATH}")


if __name__ == "__main__":
    main()