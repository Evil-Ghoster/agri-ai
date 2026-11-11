"""Train and export the crop recommendation model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import mlflow
    import mlflow.sklearn
except ImportError:  # Allows lightweight local tests without experiment tracking.
    mlflow = None

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "models"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def build_models() -> dict[str, Any]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=16, random_state=42, n_jobs=-1
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1500, random_state=42)),
            ]
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }


def train(data_path: Path = DATA_PATH) -> dict[str, Any]:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable: {data_path}. Placez Crop_recommendation.csv dans data/raw/."
        )
    data = pd.read_csv(data_path)
    missing = set(FEATURES + ["label"]) - set(data.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le dataset: {sorted(missing)}")

    X, y = data[FEATURES], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if mlflow is not None:
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    results: dict[str, Any] = {}
    best_name, best_model, best_f1 = "", None, -1.0

    for name, model in build_models().items():
        run_context = (
            mlflow.start_run(run_name=name)
            if mlflow is not None
            else _null_context()
        )
        with run_context:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            accuracy = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average="macro")
            if mlflow is not None:
                mlflow.log_params({"model": name, "random_state": 42})
                mlflow.log_metrics({"accuracy": accuracy, "f1_macro": f1})
                mlflow.sklearn.log_model(model, "model")
            results[name] = {"accuracy": accuracy, "f1_macro": f1}
            if f1 > best_f1:
                best_name, best_model, best_f1 = name, model, f1

    _atomic_dump(best_model, MODEL_DIR / "model.pkl")
    _atomic_write_csv(
        X_train.assign(label=y_train).sample(
            min(len(X_train), 1000), random_state=42
        ),
        MODEL_DIR / "reference_data.csv",
    )
    metrics = {
        "best_model": best_name,
        "features": FEATURES,
        "classes": sorted(str(value) for value in y.unique()),
        "models": results,
    }
    _atomic_write_json(metrics, MODEL_DIR / "metrics.json")
    return metrics


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


def _atomic_dump(model: Any, target: Path) -> None:
    """Sérialiser un modèle sans jamais laisser de fichier partiel.

    Écrit dans un fichier temporaire puis remplace atomiquement la cible,
    afin qu'un modèle servi en production reste toujours complet.
    """
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        joblib.dump(model, tmp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], target: Path) -> None:
    """Écrire un JSON via un fichier temporaire et remplacement atomique."""
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_csv(frame: pd.DataFrame, target: Path) -> None:
    """Écrire un CSV via un fichier temporaire et remplacement atomique."""
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        frame.to_csv(tmp, index=False)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    summary = train()
    print(json.dumps(summary, indent=2))
