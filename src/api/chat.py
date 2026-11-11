"""Natural language parsing for the chat endpoint.

Extrait les sept caractéristiques agronomiques (N, P, K, température,
humidité, pH, pluviométrie) d'un message en français ou en anglais.
Ce module n'utilise aucun service externe : uniquement des expressions
régulières et le classifieur servi par l'API.
"""

from __future__ import annotations

import re

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

FEATURE_ALIASES: dict[str, tuple[str, ...]] = {
    "N": ("n", "azote", "nitrogen"),
    "P": ("p", "phosphore", "phosphorus"),
    "K": ("k", "potassium"),
    "temperature": ("temperature", "température", "temp"),
    "humidity": ("humidity", "humidité", "humidite"),
    "ph": ("ph",),
    "rainfall": ("rainfall", "pluie", "précipitations", "precipitations"),
}

AGRICULTURE_KEYWORDS: tuple[str, ...] = (
    "agricole",
    "agriculture",
    "azote",
    "champ",
    "climat",
    "crop",
    "culture",
    "engrais",
    "fertilizer",
    "harvest",
    "humidité",
    "humidity",
    "météo",
    "nitrogen",
    "ph",
    "plante",
    "pluie",
    "potassium",
    "prédire",
    "predict",
    "phosphore",
    "phosphorus",
    "rainfall",
    "recommand",
    "recommend",
    "récolte",
    "semis",
    "soil",
    "sol",
    "température",
    "temperature",
)

_NUMBER = r"(-?\d+(?:[.,]\d+)?)"


def extract_features(message: str) -> dict[str, float]:
    """Extraire les caractéristiques numériques d'un message.

    Accepte les variantes françaises et anglaises, les séparateurs
    ``=``, ``:`` ou espace, et les décimales avec point ou virgule.
    Retourne uniquement les champs trouvés (première occurrence).
    """
    extracted: dict[str, float] = {}
    for feature, aliases in FEATURE_ALIASES.items():
        for alias in aliases:
            pattern = (
                rf"\b{re.escape(alias)}\b"
                rf"(?:\s*(?:=|:)\s*|\s+)"
                rf"(?:de\s+|d')?"
                rf"{_NUMBER}"
            )
            match = re.search(pattern, message, flags=re.IGNORECASE)
            if match:
                extracted[feature] = float(match.group(1).replace(",", "."))
                break
    return extracted


def is_agriculture_related(message: str) -> bool:
    """Vérifier si le message évoque l'agriculture ou la recommandation."""
    lowered = message.lower()
    return any(keyword in lowered for keyword in AGRICULTURE_KEYWORDS)
