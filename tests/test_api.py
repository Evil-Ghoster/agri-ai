"""Tests for the Agri AI FastAPI application."""

import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.api import main as api_main
from src.api import security
from src.api.chat import extract_features, is_agriculture_related
from src.api.main import app
from src.train import DATA_PATH

ADMIN_KEY = "test-admin-key"

VALID_INPUT = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 20.9,
    "humidity": 82,
    "ph": 6.5,
    "rainfall": 202.9,
}

SECOND_INPUT = {
    "N": 50,
    "P": 40,
    "K": 30,
    "temperature": 25,
    "humidity": 70,
    "ph": 6,
    "rainfall": 150,
}

FULL_FRENCH_MESSAGE = (
    "Recommande une culture avec N 90 P 42 K 43 température 20.9 "
    "humidité 82 pH 6.5 pluie 202.9"
)


def _logged_rows() -> int:
    """Nombre de lignes de prédictions dans logs/predictions.csv (hors en-tête)."""
    log_path = api_main.LOG_PATH
    if not log_path.exists():
        return 0
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return max(len(lines) - 1, 0)


@pytest.fixture
def admin_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv(api_main.ADMIN_API_KEY_ENV, ADMIN_KEY)
    return ADMIN_KEY


@pytest.fixture(autouse=True)
def _reset_admin_rate_limiter() -> Iterator[None]:
    """Isoler les tests : remettre à zéro le limiteur d'authentification admin."""
    security.admin_failure_limiter.clear()
    yield
    security.admin_failure_limiter.clear()


@pytest.fixture
def fake_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """Faux dataset CSV isolé : les tests de /admin/train n'ont pas besoin
    du vrai dataset (DVC), seulement d'un fichier existant."""
    path = tmp_path / "dataset.csv"
    path.write_text(
        "N,P,K,temperature,humidity,ph,rainfall,label\n", encoding="utf-8"
    )
    monkeypatch.setattr(api_main, "DATA_PATH", path)
    return path


# ---------------------------------------------------------------------------
# Sécurité : en-têtes, CORS, rate limiting, restrictions de chemin
# ---------------------------------------------------------------------------


def test_security_headers_on_responses() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cross-origin-opener-policy"] == "same-origin"


def test_cors_disabled_by_default() -> None:
    with TestClient(app) as client:
        response = client.get("/health", headers={"Origin": "https://exemple.fr"})
    assert "access-control-allow-origin" not in response.headers


def test_parse_cors_origins() -> None:
    assert api_main.parse_cors_origins("a.fr, b.org ,") == ["a.fr", "b.org"]
    assert api_main.parse_cors_origins("") == []
    assert api_main.parse_cors_origins("  ") == []


def test_sliding_window_rate_limiter() -> None:
    limiter = security.SlidingWindowRateLimiter()
    assert limiter.check("client", 2, 10.0, now=100.0) == (True, 0.0)
    limiter.record("client", now=100.0)
    limiter.record("client", now=101.0)
    allowed, retry_after = limiter.check("client", 2, 10.0, now=102.0)
    assert not allowed
    assert 0.0 < retry_after <= 10.0
    # Fenêtre glissée : les anciens évènements expirent.
    assert limiter.check("client", 2, 10.0, now=112.0)[0]
    limiter.reset("client")
    assert limiter.check("client", 2, 10.0, now=102.0) == (True, 0.0)


def test_parse_rate_limit() -> None:
    assert security.parse_rate_limit("5/60") == (5, 60.0)
    assert security.parse_rate_limit("10/1.5") == (10, 1.5)
    assert security.parse_rate_limit("invalide") is None
    assert security.parse_rate_limit("0/60") is None
    assert security.parse_rate_limit("5/-1") is None


def test_admin_train_rate_limited_after_failures(
    admin_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(security.ADMIN_RATE_LIMIT_ENV, "2/60")
    with TestClient(app) as client:
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 401
        )
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 401
        )
        limited = client.post("/admin/train", headers={"X-API-Key": "faux"})
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1
        assert "Trop de tentatives" in limited.json()["detail"]


def test_admin_train_success_resets_rate_limit(
    admin_key: str,
    fake_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(security.ADMIN_RATE_LIMIT_ENV, "2/60")
    model_path = _isolated_model_path(tmp_path)
    monkeypatch.setattr(api_main, "MODEL_PATH", model_path)
    monkeypatch.setattr(api_main, "train", lambda data_path: {"best_model": "fake"})
    with TestClient(app) as client:
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 401
        )
        assert (
            client.post("/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}).status_code
            == 200
        )
        # Le compteur est remis à zéro après un succès :
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 401
        )
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 401
        )
        assert (
            client.post("/admin/train", headers={"X-API-Key": "faux"}).status_code
            == 429
        )


def test_admin_train_rejects_path_outside_project(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train",
            json={"data_path": "/etc/passwd"},
            headers={"X-API-Key": ADMIN_KEY},
        )
    assert response.status_code == 422
    assert "répertoire du projet" in response.json()["detail"]


def test_admin_train_rejects_non_csv_path(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train",
            json={"data_path": "README.md"},
            headers={"X-API-Key": ADMIN_KEY},
        )
    assert response.status_code == 422
    assert "CSV" in response.json()["detail"]


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict() -> None:
    payload = {
        "N": 90, "P": 42, "K": 43, "temperature": 20.9,
        "humidity": 82, "ph": 6.5, "rainfall": 202.9,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert {"recommended_crop", "confidence", "top3"} <= response.json().keys()


def test_predict_rejects_invalid_input() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"N": -1})
    assert response.status_code == 422


def test_health_reports_request_count() -> None:
    with TestClient(app) as client:
        client.post("/predict", json=VALID_INPUT)
        first = client.get("/health").json()["requests_count"]
        assert first >= 1
        client.post("/chat", json={"message": FULL_FRENCH_MESSAGE})
        second = client.get("/health").json()["requests_count"]
    assert second == first + 1


# ---------------------------------------------------------------------------
# POST /predict/batch
# ---------------------------------------------------------------------------


def test_predict_batch_three_items() -> None:
    items = [VALID_INPUT, SECOND_INPUT, dict(VALID_INPUT, rainfall=120)]
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    for prediction in body["predictions"]:
        assert {"recommended_crop", "confidence", "top3"} <= prediction.keys()
    # Même logique que /predict : le premier élément donne le même résultat.
    with TestClient(app) as client:
        single = client.post("/predict", json=VALID_INPUT).json()
    assert body["predictions"][0] == single


def test_predict_batch_empty_list() -> None:
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"items": []})
    assert response.status_code == 422


def test_predict_batch_more_than_100_items() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"items": [VALID_INPUT] * 101}
        )
    assert response.status_code == 422


def test_predict_batch_accepts_exactly_100_items() -> None:
    items = [dict(VALID_INPUT, N=float(index)) for index in range(100)]
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 100
    assert len(body["predictions"]) == 100


def test_predict_batch_matches_sequential_predictions() -> None:
    """predict_many doit donner exactement les mêmes résultats que predict."""
    items = [dict(VALID_INPUT, N=float(index)) for index in range(5)]
    with TestClient(app) as client:
        batch = client.post("/predict/batch", json={"items": items}).json()
        singles = [client.post("/predict", json=item).json() for item in items]
    assert batch["predictions"] == singles


def test_predict_batch_large_response_is_gzipped() -> None:
    items = [VALID_INPUT] * 100
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json={"items": items},
            headers={"Accept-Encoding": "gzip"},
        )
    assert response.status_code == 200
    assert response.headers.get("content-encoding") == "gzip"


def test_predict_batch_invalid_item() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"items": [VALID_INPUT, {"N": -1}]}
        )
    assert response.status_code == 422


def test_predict_batch_logs_every_prediction() -> None:
    before = _logged_rows()
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"items": [VALID_INPUT, SECOND_INPUT]}
        )
    assert response.status_code == 200
    assert _logged_rows() == before + 2


def test_predict_batch_counts_as_one_request() -> None:
    with TestClient(app) as client:
        before = client.get("/health").json()["requests_count"]
        client.post("/predict/batch", json={"items": [VALID_INPUT, SECOND_INPUT]})
        after = client.get("/health").json()["requests_count"]
    assert after == before + 1


# ---------------------------------------------------------------------------
# POST /admin/train
# ---------------------------------------------------------------------------


def test_admin_train_disabled_without_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(api_main.ADMIN_API_KEY_ENV, raising=False)
    with TestClient(app) as client:
        response = client.post(
            "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
        )
    assert response.status_code == 503
    assert api_main.ADMIN_API_KEY_ENV in response.json()["detail"]


def test_admin_train_missing_api_key(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post("/admin/train", json={})
    assert response.status_code == 401


def test_admin_train_wrong_api_key(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train", json={}, headers={"X-API-Key": "mauvaise-cle"}
        )
    assert response.status_code == 401


def test_admin_train_api_key_checked_before_body(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train",
            json={"data_path": 123},
            headers={"X-API-Key": "mauvaise-cle"},
        )
    assert response.status_code == 401


def test_admin_train_without_body_uses_default_dataset(
    admin_key: str,
    fake_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = _isolated_model_path(tmp_path)
    monkeypatch.setattr(api_main, "MODEL_PATH", model_path)
    seen: dict[str, Path] = {}

    def fake_train(data_path: Path) -> dict:
        seen["path"] = data_path
        return {"best_model": "fake"}

    monkeypatch.setattr(api_main, "train", fake_train)
    with TestClient(app) as client:
        response = client.post("/admin/train", headers={"X-API-Key": ADMIN_KEY})
    assert response.status_code == 200
    assert seen["path"] == api_main.DATA_PATH


def test_admin_train_missing_dataset(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train",
            json={"data_path": "data/raw/dataset_inexistant.csv"},
            headers={"X-API-Key": ADMIN_KEY},
        )
    assert response.status_code == 404
    assert "Dataset introuvable" in response.json()["detail"]


def _isolated_model_path(tmp_path: Path) -> Path:
    """Copier le modèle réel vers un chemin isolé pour ne pas l'écraser."""
    model_path = tmp_path / "model.pkl"
    shutil.copy(api_main.MODEL_PATH, model_path)
    return model_path


def test_admin_train_success_reloads_model(
    admin_key: str,
    fake_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = _isolated_model_path(tmp_path)
    monkeypatch.setattr(api_main, "MODEL_PATH", model_path)

    def fake_train(data_path: Path) -> dict:
        model = RandomForestClassifier(n_estimators=1, random_state=0)
        frame = pd.DataFrame(
            [[0.0] * 7, [1.0] * 7], columns=api_main.FEATURES
        )
        model.fit(frame, ["alpha", "beta"])
        joblib.dump(model, model_path)
        return {
            "best_model": "fake",
            "features": api_main.FEATURES,
            "classes": ["alpha", "beta"],
            "models": {"fake": {"accuracy": 1.0, "f1_macro": 1.0}},
        }

    monkeypatch.setattr(api_main, "train", fake_train)
    with TestClient(app) as client:
        response = client.post(
            "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "success"
        assert body["metrics"]["best_model"] == "fake"
        assert "chargé en mémoire" in body["message"]
        # Le nouveau modèle est bien rechargé en mémoire :
        assert client.get("/crops").json() == ["alpha", "beta"]
        prediction = client.post("/predict", json=VALID_INPUT).json()
        assert prediction["recommended_crop"] in {"alpha", "beta"}


def test_admin_train_failure_keeps_old_model(
    admin_key: str,
    fake_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = _isolated_model_path(tmp_path)
    monkeypatch.setattr(api_main, "MODEL_PATH", model_path)

    def failing_train(data_path: Path) -> dict:
        raise RuntimeError("erreur simulée d'entraînement")

    monkeypatch.setattr(api_main, "train", failing_train)
    with TestClient(app) as client:
        response = client.post(
            "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
        )
        assert response.status_code == 500
        assert "entraînement a échoué" in response.json()["detail"]
        # L'ancien modèle reste fonctionnel :
        assert client.post("/predict", json=VALID_INPUT).status_code == 200
        assert client.get("/crops") != ["alpha", "beta"]
    # Le verrou est bien libéré après l'échec :
    assert not api_main._TRAINING_LOCK.locked()


def test_admin_train_conflict_while_lock_held(
    admin_key: str,
    fake_dataset: Path,
) -> None:
    assert api_main._TRAINING_LOCK.acquire(blocking=False)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
            )
        assert response.status_code == 409
        assert "déjà en cours" in response.json()["detail"]
    finally:
        api_main._TRAINING_LOCK.release()


def test_admin_train_rejects_concurrent_training(
    admin_key: str,
    fake_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = _isolated_model_path(tmp_path)
    monkeypatch.setattr(api_main, "MODEL_PATH", model_path)

    started = threading.Event()
    release = threading.Event()

    def slow_train(data_path: Path) -> dict:
        started.set()
        assert release.wait(timeout=10)
        return {"best_model": "slow", "models": {}}

    monkeypatch.setattr(api_main, "train", slow_train)
    results: dict[str, object] = {}

    def run_first_request() -> None:
        with TestClient(app) as client:
            results["first"] = client.post(
                "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
            )

    thread = threading.Thread(target=run_first_request)
    thread.start()
    try:
        assert started.wait(timeout=10), "L'entraînement n'a pas démarré."
        with TestClient(app) as client:
            conflict = client.post(
                "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
            )
            assert conflict.status_code == 409
            # Les prédictions restent disponibles pendant l'entraînement :
            assert client.post("/predict", json=VALID_INPUT).status_code == 200
    finally:
        release.set()
        thread.join(timeout=15)
    assert not thread.is_alive()
    assert results["first"].status_code == 200  # type: ignore[union-attr]


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Dataset non fourni")
def test_admin_train_real_training(admin_key: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/admin/train", json={}, headers={"X-API-Key": ADMIN_KEY}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "success"
        assert body["metrics"]["best_model"]
        assert client.post("/predict", json=VALID_INPUT).status_code == 200


# ---------------------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------------------


def test_extract_features_french_and_english() -> None:
    message = (
        "Quel est le meilleur choix pour N=90, P=42, K=43, temperature=20.9, "
        "humidity=82, ph=6.5, rainfall=202.9"
    )
    assert extract_features(message) == {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 20.9,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    french = (
        "Recommande une culture avec azote 90 phosphore 42 potassium 43 "
        "température 20,9 humidité 82 pH 6,5 pluie 202,9"
    )
    assert extract_features(french) == {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 20.9,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    assert extract_features("Bonjour, aucune valeur ici.") == {}


def test_extract_features_partial_and_relevance() -> None:
    message = "Je veux recommander une culture avec N=90 et P=42"
    assert extract_features(message) == {"N": 90.0, "P": 42.0}
    assert is_agriculture_related(message)
    assert not is_agriculture_related("Parle-moi de la programmation informatique.")


def test_chat_with_complete_french_message() -> None:
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": FULL_FRENCH_MESSAGE})
    assert response.status_code == 200
    body = response.json()
    assert body["needs_input"] == []
    assert body["prediction"] is not None
    assert {"recommended_crop", "confidence", "top3"} <= body["prediction"].keys()
    assert body["message"].startswith("La culture recommandée est ")
    assert body["message"].endswith("%.")


def test_chat_with_complete_english_message() -> None:
    message = (
        "Quel est le meilleur choix pour N=90, P=42, K=43, temperature=20.9, "
        "humidity=82, ph=6.5, rainfall=202.9"
    )
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": message})
    assert response.status_code == 200
    body = response.json()
    assert body["needs_input"] == []
    assert body["prediction"] is not None
    assert body["prediction"]["recommended_crop"] == "rice"


def test_chat_with_explicit_inputs() -> None:
    payload = {
        "message": "Quel est le meilleur choix pour ma parcelle ?",
        "inputs": VALID_INPUT,
    }
    with TestClient(app) as client:
        response = client.post("/chat", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["needs_input"] == []
    assert body["prediction"] is not None


def test_chat_reports_missing_fields() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/chat", json={"message": "Je veux recommander une culture avec N=90 et P=42"}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] is None
    assert body["needs_input"] == ["K", "temperature", "humidity", "ph", "rainfall"]
    assert body["message"] == "Informations insuffisantes pour effectuer une prédiction."


def test_chat_rejects_non_agriculture_message() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/chat", json={"message": "Bonjour, quelle est la capitale de la France ?"}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] is None
    assert body["needs_input"] == []
    assert "cultures agricoles" in body["message"]


def test_chat_rejects_invalid_extracted_value() -> None:
    message = (
        "Recommande une culture avec N=90 P=42 K=43 temperature=20.9 "
        "humidity=82 ph=25 rainfall=202.9"
    )
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": message})
    assert response.status_code == 422
    assert "ph" in response.json()["detail"]


def test_chat_rejects_empty_message() -> None:
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_rejects_too_long_message() -> None:
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": "a" * 1001})
    assert response.status_code == 422


def test_chat_logs_prediction() -> None:
    before = _logged_rows()
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": FULL_FRENCH_MESSAGE})
    assert response.status_code == 200
    assert response.json()["prediction"] is not None
    assert _logged_rows() == before + 1
