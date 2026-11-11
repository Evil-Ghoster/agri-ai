"""FastAPI application for crop recommendations."""

from __future__ import annotations

import csv
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import ValidationError
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from ..train import DATA_PATH, train
from .chat import extract_features, is_agriculture_related
from .predictor import FEATURES, Predictor
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChatRequest,
    ChatResponse,
    CropInput,
    CropPrediction,
    HealthResponse,
    TrainingRequest,
    TrainingResponse,
)
from .security import (
    ADMIN_API_KEY_ENV,
    ADMIN_API_KEY_HEADER,
    SecurityHeadersMiddleware,
    require_admin_key,
)

API_VERSION = "1.2.0"

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.pkl"
LOG_PATH = ROOT / "logs" / "predictions.csv"
REPORT_PATH = ROOT / "reports" / "drift_report.html"

CORS_ORIGINS_ENV = "AGRI_CORS_ORIGINS"
LOG_LEVEL_ENV = "AGRI_LOG_LEVEL"

# Verrou global : un seul réentraînement à la fois. Les endpoints synchrones
# s'exécutant dans le threadpool de l'event loop, les requêtes de prédiction
# ne sont pas bloquées pendant un entraînement.
_TRAINING_LOCK = threading.Lock()
# Écritures du journal de prédictions : append atomique par requête.
_LOG_LOCK = threading.Lock()

logger = logging.getLogger("agri_ai")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(_handler)
    try:
        logger.setLevel(os.environ.get(LOG_LEVEL_ENV, "INFO").strip().upper())
    except ValueError:
        logger.setLevel(logging.INFO)


def parse_cors_origins(value: str) -> list[str]:
    """Parser une liste d'origines séparées par des virgules."""
    return [origin.strip() for origin in value.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(MODEL_PATH)
    app.state.started_at = time.monotonic()
    app.state.request_count = 0
    app.state.total_latency = 0.0
    app.state.metrics_lock = threading.Lock()
    yield


app = FastAPI(
    title="Agri AI - Crop Recommendation",
    version=API_VERSION,
    description=(
        "API de recommandation de culture à partir des caractéristiques du sol "
        "et du climat.\n\n"
        "Endpoints : `/predict`, `/predict/batch`, `/chat`, `/admin/train` "
        "(protégé par clé API), `/health`, `/crops`, `/monitoring/report`."
    ),
    lifespan=lifespan,
)

# Ordre d'exécution (du plus externe au plus interne) : CORS -> sécurité ->
# gzip -> application. Les en-têtes de sécurité sont donc appliqués même aux
# réponses compressées.
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(SecurityHeadersMiddleware)
_cors_origins = parse_cors_origins(os.environ.get(CORS_ORIGINS_ENV, ""))
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", ADMIN_API_KEY_HEADER],
        max_age=600,
    )


def log_predictions(rows: list[tuple[CropInput, CropPrediction]]) -> None:
    """Journaliser plusieurs prédictions en une seule ouverture de fichier."""
    if not rows:
        return
    values, _ = rows[0]
    fields = ["timestamp", *values.model_dump().keys(), "recommended_crop", "confidence"]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_PATH.exists()
    with _LOG_LOCK, LOG_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for item, prediction in rows:
            writer.writerow(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **item.model_dump(),
                    "recommended_crop": prediction.recommended_crop,
                    "confidence": prediction.confidence,
                }
            )


def log_prediction(values: CropInput, prediction: CropPrediction) -> None:
    log_predictions([(values, prediction)])


def run_prediction(values: CropInput, request: Request) -> CropPrediction:
    """Prédire et journaliser : logique partagée par /predict et /chat."""
    prediction = request.app.state.predictor.predict(values)
    log_prediction(values, prediction)
    return prediction


def _finalize_request(request: Request, started: float) -> None:
    with request.app.state.metrics_lock:
        request.app.state.request_count += 1
        request.app.state.total_latency += time.monotonic() - started


@app.get("/", tags=["Service"], summary="Présentation de l'API")
def root() -> dict[str, str]:
    return {"message": "Agri AI est opérationnelle.", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health(request: Request) -> HealthResponse:
    with request.app.state.metrics_lock:
        count = request.app.state.request_count
        total_latency = request.app.state.total_latency
    return HealthResponse(
        status="ok",
        model_version=API_VERSION,
        uptime_seconds=round(time.monotonic() - request.app.state.started_at, 3),
        requests_count=count,
        average_latency_ms=round(total_latency / count * 1000 if count else 0.0, 3),
    )


@app.get("/crops", tags=["Prediction"], summary="Liste des cultures supportées")
def crops(request: Request) -> list[str]:
    return request.app.state.predictor.classes


@app.post(
    "/predict",
    response_model=CropPrediction,
    tags=["Prediction"],
    summary="Recommander une culture",
    responses={422: {"description": "Les valeurs fournies sont invalides."}},
)
def predict(values: CropInput, request: Request) -> CropPrediction:
    started = time.monotonic()
    prediction = run_prediction(values, request)
    _finalize_request(request, started)
    return prediction


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Recommander des cultures pour plusieurs parcelles",
    description=(
        "Effectue une prédiction pour chaque élément de `items` (entre 1 et 100). "
        "La logique est exactement celle de `/predict`, exécutée en un seul appel "
        "au modèle chargé une seule fois en mémoire ; chaque prédiction est "
        "journalisée dans `logs/predictions.csv`."
    ),
    responses={
        422: {
            "description": (
                "Liste vide, plus de 100 éléments ou caractéristiques invalides."
            )
        }
    },
)
def predict_batch(
    payload: BatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    started = time.monotonic()
    predictions = request.app.state.predictor.predict_many(payload.items)
    log_predictions(list(zip(payload.items, predictions, strict=True)))
    _finalize_request(request, started)
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))


@app.post(
    "/admin/train",
    response_model=TrainingResponse,
    tags=["Admin"],
    summary="Réentraîner le modèle (protégé par clé API)",
    description=(
        "Déclenche un réentraînement complet via `src.train` : sélection du meilleur "
        "modèle, écriture **atomique** de `models/model.pkl` et `models/metrics.json`, "
        "puis rechargement du modèle en mémoire uniquement si l'entraînement réussit. "
        "En cas d'échec, l'ancien modèle reste fonctionnel.\n\n"
        f"Sécurité : fournir la clé dans l'en-tête `{ADMIN_API_KEY_HEADER}`, comparée "
        f"à la variable d'environnement `{ADMIN_API_KEY_ENV}`. Si cette variable "
        "n'est pas configurée, l'endpoint est désactivé (503). Les échecs "
        "d'authentification sont limités par adresse cliente (429). Un seul "
        "entraînement à la fois (409 sinon) ; les prédictions restent disponibles "
        "pendant l'entraînement. Le corps de la requête est optionnel : sans "
        "`data_path`, le dataset par défaut `data/raw/Crop_recommendation.csv` est "
        f"utilisé. `data_path` doit désigner un fichier CSV situé dans {ROOT}."
    ),
    dependencies=[Depends(require_admin_key)],
    responses={
        401: {"description": "Clé API absente ou incorrecte."},
        404: {"description": "Dataset introuvable."},
        409: {"description": "Un entraînement est déjà en cours."},
        422: {"description": "Chemin ou dataset invalide."},
        429: {"description": "Trop de tentatives d'authentification."},
        500: {"description": "Échec de l'entraînement ou du rechargement du modèle."},
        503: {
            "description": (
                f"Endpoint désactivé : {ADMIN_API_KEY_ENV} n'est pas configurée."
            )
        },
    },
)
def admin_train(
    request: Request, payload: TrainingRequest | None = None
) -> TrainingResponse:
    data_path = DATA_PATH
    if payload is not None and payload.data_path:
        candidate = Path(payload.data_path).expanduser()
        data_path = candidate if candidate.is_absolute() else ROOT / candidate
        data_path = data_path.resolve()
        try:
            data_path.relative_to(ROOT)
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"data_path doit rester dans le répertoire du projet ({ROOT}) "
                    "par mesure de sécurité."
                ),
            ) from None
        if data_path.suffix.lower() != ".csv":
            raise HTTPException(
                status_code=422,
                detail=f"data_path doit désigner un fichier CSV: {data_path}",
            )
    if not data_path.is_file():
        raise HTTPException(status_code=404, detail=f"Dataset introuvable: {data_path}")

    if not _TRAINING_LOCK.acquire(blocking=False):
        logger.info("Réentraînement refusé : un entraînement est déjà en cours.")
        raise HTTPException(
            status_code=409,
            detail="Un entraînement est déjà en cours. Réessayez plus tard.",
        )
    try:
        logger.info("Réentraînement démarré (dataset=%s).", data_path)
        try:
            metrics = train(data_path)
        except FileNotFoundError as exc:
            logger.warning("Réentraînement échoué, dataset introuvable : %s", exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            logger.warning("Réentraînement échoué, dataset invalide : %s", exc)
            raise HTTPException(
                status_code=422, detail=f"Dataset invalide : {exc}"
            ) from exc
        except Exception as exc:
            logger.exception("Réentraînement échoué : %s", exc)
            raise HTTPException(
                status_code=500, detail=f"L'entraînement a échoué : {exc}"
            ) from exc
        try:
            request.app.state.predictor = Predictor(MODEL_PATH)
        except Exception as exc:
            logger.exception("Rechargement du modèle impossible après entraînement.")
            raise HTTPException(
                status_code=500,
                detail=(
                    "Entraînement réussi mais rechargement du modèle impossible : "
                    f"{exc}"
                ),
            ) from exc
        logger.info(
            "Réentraînement terminé avec succès (meilleur modèle : %s).",
            metrics.get("best_model", "inconnu"),
        )
        return TrainingResponse(
            status="success",
            message=(
                "Entraînement terminé avec succès. "
                "Le nouveau modèle est chargé en mémoire."
            ),
            metrics=metrics,
        )
    finally:
        _TRAINING_LOCK.release()


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Dialoguer avec l'assistant agricole",
    description=(
        "Analyse un message en langage naturel (français ou anglais) et recommande "
        "une culture à partir des sept caractéristiques détectées : azote (N), "
        "phosphore (P), potassium (K), température, humidité, pH, pluviométrie.\n\n"
        "Ce n'est **pas** une LLM générative : seul le classifieur agricole existant "
        "est utilisé, sans aucun service externe. Si des valeurs sont fournies dans "
        "`inputs`, elles priment sur le message. Si des valeurs manquent, aucune "
        "prédiction n'est inventée : `needs_input` liste les champs manquants."
    ),
    responses={
        422: {
            "description": "Message vide/trop long ou valeurs extraites invalides."
        }
    },
)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    if payload.inputs is not None:
        values = payload.inputs
    else:
        extracted = extract_features(payload.message)
        missing = [name for name in FEATURES if name not in extracted]
        if missing:
            if not extracted and not is_agriculture_related(payload.message):
                return ChatResponse(
                    message=(
                        "Je ne peux répondre qu'aux questions liées à la "
                        "recommandation de cultures agricoles. Fournissez N, P, K, "
                        "température, humidité, pH et pluviométrie pour obtenir "
                        "une recommandation."
                    )
                )
            return ChatResponse(
                message="Informations insuffisantes pour effectuer une prédiction.",
                needs_input=missing,
            )
        try:
            values = CropInput(**extracted)
        except ValidationError as exc:
            first = exc.errors()[0]
            field = ".".join(str(part) for part in first["loc"])
            raise HTTPException(
                status_code=422,
                detail=f"Valeur extraite invalide pour '{field}' : {first['msg']}",
            ) from exc

    started = time.monotonic()
    prediction = run_prediction(values, request)
    _finalize_request(request, started)
    percent = f"{round(prediction.confidence * 100, 1):g}"
    return ChatResponse(
        message=(
            f"La culture recommandée est {prediction.recommended_crop} "
            f"avec une confiance de {percent}%."
        ),
        prediction=prediction,
    )


@app.get("/monitoring/report", tags=["Monitoring"], summary="Rapport de dérive")
def monitoring_report() -> FileResponse:
    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Rapport absent. Générez-le avec `python -m src.monitor` après plusieurs prédictions.",
        )
    return FileResponse(REPORT_PATH, media_type="text/html")
