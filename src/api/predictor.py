"""Model loading and prediction service."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .schemas import CropInput, CropPrediction, CropProbability

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


class Predictor:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable: {model_path}. Lancez `python -m src.train`."
            )
        self.model: Any = joblib.load(model_path)

    @property
    def classes(self) -> list[str]:
        return [str(value) for value in self.model.classes_]

    def predict_many(self, values: Sequence[CropInput]) -> list[CropPrediction]:
        """Prédire un lot en un seul appel au modèle (DataFrame unique).

        Les lignes sont indépendantes : le résultat est identique à une suite
        d'appels à ``predict``, mais nettement plus rapide en batch.
        """
        if not values:
            return []
        frame = pd.DataFrame(
            [[getattr(item, name) for name in FEATURES] for item in values],
            columns=FEATURES,
        )
        all_probabilities = self.model.predict_proba(frame)
        return [self._to_prediction(row) for row in all_probabilities]

    def predict(self, values: CropInput) -> CropPrediction:
        return self.predict_many([values])[0]

    def _to_prediction(self, probabilities: Any) -> CropPrediction:
        ranked = probabilities.argsort()[::-1][:3]
        return CropPrediction(
            recommended_crop=str(self.model.classes_[ranked[0]]),
            confidence=float(probabilities[ranked[0]]),
            top3=[
                CropProbability(
                    crop=str(self.model.classes_[index]),
                    probability=float(probabilities[index]),
                )
                for index in ranked
            ],
        )
