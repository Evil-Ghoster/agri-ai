"""Security utilities: admin API key, rate limiting and security headers.

Aucune clé n'est codée en dur : la clé d'administration est lue dans la
variable d'environnement ``AGRI_ADMIN_API_KEY`` et n'est jamais journalisée
ni renvoyée dans les réponses.
"""

from __future__ import annotations

import logging
import math
import os
import secrets
import time
from collections import deque

from fastapi import Header, HTTPException, Request
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("agri_ai.security")

ADMIN_API_KEY_ENV = "AGRI_ADMIN_API_KEY"
ADMIN_API_KEY_HEADER = "X-API-Key"
ADMIN_RATE_LIMIT_ENV = "AGRI_ADMIN_RATE_LIMIT"
DEFAULT_ADMIN_RATE_LIMIT = "10/60"

MAX_TRACKED_CLIENTS = 10_000


class SlidingWindowRateLimiter:
    """Limiteur en fenêtre glissante, en mémoire (par processus).

    Suffisant pour un déploiement mono-processus ; pour plusieurs workers,
    mutualiser l'état dans un store partagé (Redis, base de données).
    """

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}

    def check(
        self,
        key: str,
        max_events: int,
        window: float,
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Vérifier si *key* est autorisée. Retourne (autorisé, retry_after_s)."""
        now = time.monotonic() if now is None else now
        events = self._prune(key, window, now)
        if len(events) >= max_events:
            retry_after = max(1.0, window - (now - events[0]))
            return False, retry_after
        return True, 0.0

    def record(self, key: str, now: float | None = None) -> None:
        """Enregistrer un évènement pour *key*."""
        now = time.monotonic() if now is None else now
        self._events.setdefault(key, deque()).append(now)
        if len(self._events) > MAX_TRACKED_CLIENTS:
            self._evict_oldest()

    def reset(self, key: str) -> None:
        """Remettre le compteur de *key* à zéro (succès d'authentification)."""
        self._events.pop(key, None)

    def clear(self) -> None:
        """Réinitialiser tout l'état (principalement pour les tests)."""
        self._events.clear()

    def _prune(self, key: str, window: float, now: float) -> deque[float]:
        events = self._events.get(key)
        if events is None:
            return deque()
        while events and now - events[0] > window:
            events.popleft()
        return events

    def _evict_oldest(self) -> None:
        for key in list(self._events)[: MAX_TRACKED_CLIENTS // 2]:
            self._events.pop(key, None)


admin_failure_limiter = SlidingWindowRateLimiter()


def parse_rate_limit(spec: str) -> tuple[int, float] | None:
    """Parser une spécification ``max/window`` (ex. ``10/60``). None si invalide."""
    try:
        max_events_str, window_str = spec.split("/", 1)
        max_events, window = int(max_events_str), float(window_str)
    except ValueError:
        return None
    if max_events < 1 or window <= 0:
        return None
    return max_events, window


def _rate_limit_settings() -> tuple[int, float]:
    """Lire la configuration de limitation, avec repli explicite si invalide."""
    spec = os.environ.get(ADMIN_RATE_LIMIT_ENV, DEFAULT_ADMIN_RATE_LIMIT).strip()
    parsed = parse_rate_limit(spec)
    if parsed is None:
        logger.warning(
            "Configuration %s invalide ('%s') ; valeur par défaut '%s' utilisée.",
            ADMIN_RATE_LIMIT_ENV,
            spec,
            DEFAULT_ADMIN_RATE_LIMIT,
        )
        return parse_rate_limit(DEFAULT_ADMIN_RATE_LIMIT) or (10, 60.0)
    return parsed


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def require_admin_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias=ADMIN_API_KEY_HEADER),
) -> None:
    """Vérifier la clé d'administration avant la validation du corps de requête.

    La clé est comparée en temps constant à ``AGRI_ADMIN_API_KEY`` ; si cette
    variable n'est pas configurée, l'endpoint est désactivé (503). Les échecs
    d'authentification sont limités par fenêtre glissante et par adresse
    cliente (429 avec ``Retry-After``). La clé n'apparaît jamais dans les logs.
    """
    client = _client_key(request)
    max_events, window = _rate_limit_settings()
    allowed, retry_after = admin_failure_limiter.check(client, max_events, window)
    if not allowed:
        logger.warning(
            "Trop de tentatives d'authentification admin depuis %s.", client
        )
        raise HTTPException(
            status_code=429,
            detail=(
                "Trop de tentatives d'authentification. "
                f"Réessayez dans {math.ceil(retry_after)} secondes."
            ),
            headers={"Retry-After": str(math.ceil(retry_after))},
        )

    configured_key = os.environ.get(ADMIN_API_KEY_ENV, "").strip()
    if not configured_key:
        logger.warning(
            "Réentraînement refusé : %s n'est pas configurée.", ADMIN_API_KEY_ENV
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Entraînement manuel désactivé : la variable d'environnement "
                f"{ADMIN_API_KEY_ENV} n'est pas configurée sur le serveur."
            ),
        )
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode("utf-8"), configured_key.encode("utf-8")
    ):
        admin_failure_limiter.record(client)
        raise HTTPException(
            status_code=401,
            detail=f"Clé API absente ou incorrecte (en-tête {ADMIN_API_KEY_HEADER}).",
        )
    admin_failure_limiter.reset(client)


SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
}


class SecurityHeadersMiddleware:
    """Middleware ASGI pur (sans surcoût de BaseHTTPMiddleware).

    Ajoute les en-têtes de sécurité standards à toutes les réponses HTTP.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, send_with_headers)


__all__ = [
    "ADMIN_API_KEY_ENV",
    "ADMIN_API_KEY_HEADER",
    "ADMIN_RATE_LIMIT_ENV",
    "DEFAULT_ADMIN_RATE_LIMIT",
    "SecurityHeadersMiddleware",
    "SlidingWindowRateLimiter",
    "admin_failure_limiter",
    "parse_rate_limit",
    "require_admin_key",
]
