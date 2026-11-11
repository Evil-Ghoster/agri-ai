"""API request and response schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CropInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "N": 90,
                    "P": 42,
                    "K": 43,
                    "temperature": 20.9,
                    "humidity": 82.0,
                    "ph": 6.5,
                    "rainfall": 202.9,
                }
            ]
        }
    )

    N: float = Field(ge=0, le=140)
    P: float = Field(ge=0, le=145)
    K: float = Field(ge=0, le=205)
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=5000)


class CropProbability(BaseModel):
    crop: str
    probability: float = Field(ge=0, le=1)


class CropPrediction(BaseModel):
    recommended_crop: str
    confidence: float = Field(ge=0, le=1)
    top3: list[CropProbability]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    uptime_seconds: float
    requests_count: int
    average_latency_ms: float


class BatchPredictionRequest(BaseModel):
    """Prédictions multiples : entre 1 et 100 éléments."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "items": [
                        {
                            "N": 90,
                            "P": 42,
                            "K": 43,
                            "temperature": 20.9,
                            "humidity": 82.0,
                            "ph": 6.5,
                            "rainfall": 202.9,
                        },
                        {
                            "N": 50,
                            "P": 40,
                            "K": 30,
                            "temperature": 25.0,
                            "humidity": 70.0,
                            "ph": 6.0,
                            "rainfall": 150.0,
                        },
                    ]
                }
            ]
        }
    )

    items: list[CropInput] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Liste de 1 à 100 jeux de caractéristiques du sol et du climat.",
    )


class BatchPredictionResponse(BaseModel):
    """Une prédiction par élément de la requête, dans l'ordre d'envoi."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "predictions": [
                        {
                            "recommended_crop": "rice",
                            "confidence": 0.98,
                            "top3": [{"crop": "rice", "probability": 0.98}],
                        }
                    ],
                    "count": 1,
                }
            ]
        }
    )

    predictions: list[CropPrediction] = Field(
        ..., description="Prédictions, dans le même ordre que la requête."
    )
    count: int = Field(..., ge=1, description="Nombre de prédictions retournées.")


class TrainingRequest(BaseModel):
    """Paramètres du réentraînement manuel."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"data_path": None},
                {"data_path": "data/raw/Crop_recommendation.csv"},
            ]
        }
    )

    data_path: str | None = Field(
        default=None,
        description=(
            "Chemin (absolu ou relatif au projet) du CSV d'entraînement. "
            "Par défaut : data/raw/Crop_recommendation.csv."
        ),
    )


class TrainingResponse(BaseModel):
    """Résultat du réentraînement manuel."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "success",
                    "message": "Entraînement terminé avec succès.",
                    "metrics": {"best_model": "random_forest"},
                }
            ]
        }
    )

    status: str = Field(..., description="Statut de l'opération (ex. 'success').")
    message: str = Field(..., description="Message explicite sur le résultat.")
    metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Métriques du nouvel entraînement (meilleur modèle, accuracy, f1...).",
    )


class ChatRequest(BaseModel):
    """Message en langage naturel pour l'assistant agricole."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "message": (
                        "Recommande une culture avec N=90 P=42 K=43 temperature=20.9 "
                        "humidity=82 ph=6.5 rainfall=202.9"
                    ),
                    "inputs": None,
                },
                {
                    "message": "Je veux recommander une culture avec N=90 et P=42",
                    "inputs": None,
                },
                {
                    "message": "Quel est le meilleur choix pour ma parcelle ?",
                    "inputs": {
                        "N": 90,
                        "P": 42,
                        "K": 43,
                        "temperature": 20.9,
                        "humidity": 82.0,
                        "ph": 6.5,
                        "rainfall": 202.9,
                    },
                },
            ]
        }
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Message en langage naturel (français ou anglais).",
    )
    inputs: CropInput | None = Field(
        default=None,
        description=(
            "Valeurs explicites des sept caractéristiques. "
            "Si fournies, elles priment sur le contenu du message."
        ),
    )


class ChatResponse(BaseModel):
    """Réponse de l'assistant agricole."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "message": "La culture recommandée est rice avec une confiance de 100%.",
                    "prediction": {
                        "recommended_crop": "rice",
                        "confidence": 1.0,
                        "top3": [{"crop": "rice", "probability": 1.0}],
                    },
                    "needs_input": [],
                },
                {
                    "message": "Informations insuffisantes pour effectuer une prédiction.",
                    "prediction": None,
                    "needs_input": ["K", "temperature", "humidity", "ph", "rainfall"],
                },
            ]
        }
    )

    message: str = Field(..., description="Réponse en langage naturel, en français.")
    prediction: CropPrediction | None = Field(
        default=None,
        description="Prédiction si les données sont suffisantes, sinon null.",
    )
    needs_input: list[str] = Field(
        default_factory=list,
        description="Champs manquants (N, P, K, temperature, humidity, ph, rainfall).",
    )
