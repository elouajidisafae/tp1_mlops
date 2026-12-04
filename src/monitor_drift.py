from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final

import pandas as pd


MONITORING_TOKEN: str | None = os.getenv("MONITORING_TOKEN")

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
TRAIN_STATS_PATH: Final[Path] = ROOT / "registry" / "train_stats.json"
LOG_PATH: Final[Path] = ROOT / "logs" / "predictions.log"


def main(last_n: int = 200, z_threshold: float = 3.0) -> None:
    if not TRAIN_STATS_PATH.exists():
        raise FileNotFoundError(
            "train_stats.json introuvable. "
            "Lancer d'abord prepare_data.py pour générer les statistiques."
        )

    if not LOG_PATH.exists():
        print("[INFO] Aucun log trouvé. Appeler l'endpoint /predict d'abord.")
        return

    stats = json.loads(TRAIN_STATS_PATH.read_text(encoding="utf-8"))

    rows: list[dict] = []
    with LOG_PATH.open("r", encoding="utf-8") as log_file:
        for line in log_file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        print("[INFO] Fichier de logs vide.")
        return

    rows = rows[-last_n:]

    df = pd.json_normalize(rows)

    log_feature_cols = [
        "features.tenure_months",
        "features.num_complaints",
        "features.avg_session_minutes",
    ]

    missing_cols = [col for col in log_feature_cols if col not in df.columns]
    if missing_cols:
        print(f"[WARN] Colonnes manquantes dans les logs : {missing_cols}")
        return

    print(f"=== Drift check sur {len(df)} requêtes récentes ===")
    alerts = 0

    mapping: dict[str, str] = {
        "features.tenure_months": "tenure_months",
        "features.num_complaints": "num_complaints",
        "features.avg_session_minutes": "avg_session_minutes",
    }

    for log_col, stat_key in mapping.items():
        mean_prod = float(df[log_col].mean())
        mean_train = float(stats[stat_key]["mean"])
        std_train = float(stats[stat_key]["std"])

        if std_train <= 1e-9:
            std_train = 1.0

        z = abs(mean_prod - mean_train) / std_train

        print(
            f"- {stat_key}: "
            f"mean_prod={mean_prod:.3f} | "
            f"mean_train={mean_train:.3f} | "
            f"z={z:.3f}"
        )

        if z >= z_threshold:
            alerts += 1
            print(
                f"  ALERTE: drift probable sur {stat_key} "
                f"(z >= {z_threshold})"
            )

    if alerts > 0 and MONITORING_TOKEN:
        print(
            "[INFO] Drift détecté — envoi possible vers un outil de "
            f"monitoring externe (token={MONITORING_TOKEN[:3]}***)"
        )

    if alerts == 0:
        print("Résultat : aucun drift détecté.")
    else:
        print(
            f"Résultat : {alerts} alerte(s) de drift. "
            "Analyse recommandée + retraining possible."
        )


if __name__ == "__main__":
    main()