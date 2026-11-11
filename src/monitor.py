"""Generate an Evidently data drift report from API requests."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "models" / "reference_data.csv"
CURRENT_PATH = ROOT / "logs" / "predictions.csv"
REPORT_PATH = ROOT / "reports" / "drift_report.html"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def generate_report() -> Path:
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Référence absente: {REFERENCE_PATH}")
    if not CURRENT_PATH.exists():
        raise ValueError("Aucune prédiction enregistrée; envoyez d'abord des requêtes.")
    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)
    if len(current) < 10:
        raise ValueError("Au moins 10 prédictions sont nécessaires pour le rapport.")
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset()])
    result = report.run(current_data=current[FEATURES], reference_data=reference[FEATURES])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    print(f"Rapport généré: {generate_report()}")
