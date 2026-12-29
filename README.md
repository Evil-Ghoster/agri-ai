---
title: Agri AI - Crop Recommendation
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Agri AI — Recommandation de culture

API MLOps qui recommande une culture à partir de sept caractéristiques du sol et
du climat. Le meilleur modèle parmi Random Forest, régression logistique et
Gradient Boosting est exporté puis servi par FastAPI.

![Pipeline](docs/pipeline.svg)

## Démo en ligne

L'API est déployée sur Render : <https://agri-ai-vyu1.onrender.com>

- Documentation Swagger : <https://agri-ai-vyu1.onrender.com/docs>
- État du service : <https://agri-ai-vyu1.onrender.com/health>

```bash
curl -X POST https://agri-ai-vyu1.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":202.9}'
```

Réponse :

```json
{"recommended_crop":"rice","confidence":1.0,"top3":[{"crop":"rice","probability":1.0}]}
```

Le plan gratuit Render se met en veille après 15 minutes sans trafic : la
première requête suivante peut prendre jusqu'à une minute. Les routes
`/predict`, `/predict/batch`, `/chat` et `/health` fonctionnent en ligne ;
`/admin/train` reste désactivé, car le dataset n'est pas dans l'image Docker.

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
pytest
```

Le dataset `Crop_recommendation.csv` doit être placé dans `data/raw/`. Il est
versionné avec DVC et n'est pas commité dans Git.

## API

```bash
uvicorn src.api.main:app --reload
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":202.9}'
```

Documentation Swagger : <http://localhost:8000/docs>

Routes disponibles : `/health`, `/crops`, `/predict`, `/predict/batch`,
`/chat`, `/admin/train` et `/monitoring/report`. Après au moins dix
prédictions, générez le rapport avec `python -m src.monitor`.

### Prédictions multiples — `POST /predict/batch`

Une seule requête pour 1 à 100 parcelles. La logique est identique à
`/predict` (modèle chargé une seule fois), chaque prédiction est journalisée
dans `logs/predictions.csv` et la requête compte pour une seule entrée dans
`/health`.

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":202.9},
      {"N":50,"P":40,"K":30,"temperature":25,"humidity":70,"ph":6,"rainfall":150}
    ]
  }'
```

Réponse attendue :

```json
{
  "predictions": [
    {"recommended_crop": "rice", "confidence": 0.98, "top3": [{"crop": "rice", "probability": 0.98}]},
    {"recommended_crop": "maize", "confidence": 0.9, "top3": [{"crop": "maize", "probability": 0.9}]}
  ],
  "count": 2
}
```

Une liste vide, plus de 100 éléments ou une entrée invalide renvoient `422`.

### Réentraînement manuel — `POST /admin/train`

Endpoint protégé par clé API. Configurez la clé côté serveur (jamais dans le
code) :

```bash
export AGRI_ADMIN_API_KEY="change-moi-cette-cle"
```

Puis déclenchez le réentraînement (dataset par défaut :
`data/raw/Crop_recommendation.csv`) :

```bash
curl -X POST http://localhost:8000/admin/train \
  -H "X-API-Key: change-moi-cette-cle"
```

Réponse attendue :

```json
{
  "status": "success",
  "message": "Entraînement terminé avec succès. Le nouveau modèle est chargé en mémoire.",
  "metrics": {"best_model": "random_forest", "features": ["N", "P", "K"], "classes": ["..."], "models": {"...": {"accuracy": 0.99, "f1_macro": 0.99}}}
}
```

Comportement et codes de retour :

- `401` : clé absente ou incorrecte (en-tête `X-API-Key`) ;
- `404` : dataset introuvable ;
- `409` : un entraînement est déjà en cours (verrou global, un seul à la fois) ;
- `422` : dataset invalide ;
- `500` : échec de l'entraînement — l'ancien modèle reste alors fonctionnel ;
- `503` : `AGRI_ADMIN_API_KEY` n'est pas configurée, l'endpoint est désactivé.

Le nouveau modèle et les métriques (`models/model.pkl`,
`models/metrics.json`) sont écrits via un fichier temporaire puis un
remplacement atomique : jamais de modèle partiellement écrit. Le modèle est
rechargé en mémoire uniquement si l'entraînement réussit. Les prédictions
restent disponibles pendant l'entraînement. Un chemin de dataset personnalisé
peut être passé : `{"data_path": "data/raw/mon_dataset.csv"}`.

### Chat — `POST /chat`

Testez le modèle avec un message en langage naturel (français ou anglais).
Ce n'est pas une LLM générative : seul le classifieur agricole est utilisé,
sans service externe. Les sept variables sont extraites du message
(`azote/nitrogen/N`, `phosphore/P`, `potassium/K`, `température`,
`humidité`, `pH`, `pluie/rainfall`) ; des valeurs explicites peuvent aussi
être passées dans `inputs`.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Recommande une culture avec N=90 P=42 K=43 temperature=20.9 humidity=82 ph=6.5 rainfall=202.9"}'
```

Réponse attendue :

```json
{
  "message": "La culture recommandée est rice avec une confiance de 100%.",
  "prediction": {"recommended_crop": "rice", "confidence": 1.0, "top3": [{"crop": "rice", "probability": 1.0}]},
  "needs_input": []
}
```

Si des valeurs manquent, aucune prédiction n'est inventée :

```json
{
  "message": "Informations insuffisantes pour effectuer une prédiction.",
  "prediction": null,
  "needs_input": ["K", "temperature", "humidity", "ph", "rainfall"]
}
```

Les messages non liés à l'agriculture reçoivent une réponse explicite
précisant le périmètre de l'assistant. Les prédictions issues du chat sont
journalisées dans `logs/predictions.csv` comme les autres.

## Performance

- `/predict/batch` effectue **un seul appel au modèle** pour tout le lot
  (`Predictor.predict_many`) : ~127x plus rapide que 100 appels unitaires
  sur le modèle Random Forest, résultats strictement identiques.
- Le journal `logs/predictions.csv` est écrit en une seule ouverture de
  fichier par requête, protégée par un verrou (écritures concurrentes sûres).
- Les compteurs de `/health` (requêtes, latence moyenne) sont mis à jour
  sous verrou : précis même sous charge concurrente.
- Les réponses volumineuses (> 1 Ko) sont compressées en gzip
  (`Accept-Encoding: gzip`).

## Sécurité

| Variable d'environnement | Rôle | Défaut |
|---|---|---|
| `AGRI_ADMIN_API_KEY` | Clé exigée sur `POST /admin/train` (en-tête `X-API-Key`). Non configurée = endpoint désactivé (503). | désactivé |
| `AGRI_ADMIN_RATE_LIMIT` | Limite des échecs d'authentification admin, format `max/secondes`. | `10/60` |
| `AGRI_CORS_ORIGINS` | Origines CORS autorisées, séparées par des virgules. Vide = CORS désactivé. | vide |
| `AGRI_LOG_LEVEL` | Niveau de log applicatif. | `INFO` |

Mesures en place :

- comparaison de la clé en temps constant (`secrets.compare_digest`) ; la
  clé n'est jamais codée en dur, journalisée ni renvoyée ;
- limitation des échecs d'authentification admin par adresse cliente
  (fenêtre glissante en mémoire) → `429` avec en-tête `Retry-After` ;
- contrôle de clé **avant** la validation du corps de la requête (401
  prioritaire sur 422 pour un JSON valide) ;
- `data_path` de `/admin/train` restreint à un fichier CSV **dans le
  répertoire du projet** (anti path traversal) ;
- en-têtes de sécurité sur toutes les réponses :
  `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
  `Cross-Origin-Opener-Policy` ;
- écriture atomique du modèle (fichier temporaire + remplacement) : jamais
  de modèle partiellement écrit, l'ancien reste fonctionnel en cas d'échec ;
- conteneur Docker sans utilisateur root.

## Déploiement en production

L'image Docker n'installe que `requirements-prod.txt` (runtime de l'API :
pandas, scikit-learn, joblib, fastapi, uvicorn, pydantic). Les dépendances de
développement/entraînement (mlflow, dvc, evidently, pytest) restent dans
`requirements.txt` : l'image est ainsi nettement plus légère et plus rapide à
construire.

```bash
# Avec plusieurs workers (le verrou d'entraînement et le limiteur de débit
# sont par processus : voir la note ci-dessous)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4 --proxy-headers

# Docker
docker build -t agri-ai .
docker run --rm -p 7860:7860 -e AGRI_ADMIN_API_KEY="votre-cle-secrete" agri-ai
```

Le dataset n'est **pas** embarqué dans l'image. Pour utiliser
`POST /admin/train` dans le conteneur, montez le répertoire des données en
écriture :

```bash
docker run --rm -p 7860:7860 \
  -e AGRI_ADMIN_API_KEY="votre-cle-secrete" \
  -v "$PWD/data:/app/data" \
  -v "$PWD/models:/app/models" \
  agri-ai
```

La génération du rapport de dérive (`python -m src.monitor`) nécessite
`evidently` : exécutez-la avec l'environnement complet (`requirements.txt`),
par exemple en tâche planifiée hors du conteneur d'API, puis servez le
rapport via `GET /monitoring/report`.

Bonnes pratiques :

- derrière un reverse proxy (nginx, Traefik…) : terminaison TLS côté proxy
  et `--proxy-headers` côté uvicorn pour que le limiteur de débit voie les
  vraies adresses clientes ;
- la clé `AGRI_ADMIN_API_KEY` doit venir d'un secret manager ou d'un
  fichier `.env` non versionné (`.env` est ignoré par Git) ;
- multi-workers : les prédictions et le chargement du modèle sont sûrs dans
  chaque worker ; en revanche le verrou d'entraînement, le limiteur de débit
  et les compteurs de `/health` sont **par processus**. Pour plusieurs
  workers, prévoyez soit un worker dédié à l'admin, soit un verrou partagé
  (Redis, BD) et une métrique agrégée côté supervision ;
- persistance : `logs/predictions.csv` (journal des prédictions) et
  `models/` vivent dans le conteneur ; montez des volumes si vous voulez
  conserver ces données entre redéploiements ;
- supervision : `/health` (requêtes, latence moyenne, uptime) et
  `GET /monitoring/report` pour la dérive ; le conteneur Docker a un
  `HEALTHCHECK` sur `/health`.

## Docker et CI/CD

```bash
docker build -t agri-ai .
docker run --rm -p 7860:7860 agri-ai
```

Le workflow GitHub Actions exécute les tests, construit l'image puis déclenche
le déploiement Render à chaque push sur `main`, via le secret
`RENDER_DEPLOY_HOOK` (URL du Deploy Hook du service Render).

Le `Dockerfile` écoute sur le port de la variable `PORT` (défaut `7860`), ce qui
convient à Render comme à un lancement local.
