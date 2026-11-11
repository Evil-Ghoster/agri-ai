# 🌾 Projet IA — Recommandation de culture (MLOps de A à Z)

> Document de référence à donner à l'agent de code. Il contient : (1) la présentation du projet, (2) l'explication du pipeline imposé, (3) le plan d'implémentation détaillé, (4) le prompt maître et les prompts par phase.

---

## 1. Présentation du projet

### 1.1 Contexte et consigne
Projet d'Intelligence Artificielle à thème libre. Livrables obligatoires :

| # | Livrable | Contenu attendu |
|---|----------|-----------------|
| 1 | **Capture du pipeline** | Schéma de l'architecture complète (6 étapes) |
| 2 | **Repository GitHub** | Code de l'IA + code de l'endpoint API |
| 3 | **Lien Hugging Face Spaces** | Déploiement final, API accessible avec documentation **Swagger** |

### 1.2 Thème choisi
**IA spécialisée en agriculture / cultivation : recommandation de culture.**

Un agriculteur renseigne les caractéristiques de son sol et du climat ; l'IA lui recommande la culture la plus adaptée.

- **Entrées (7 variables)** : `N` (azote), `P` (phosphore), `K` (potassium), `temperature` (°C), `humidity` (%), `ph`, `rainfall` (mm)
- **Sortie** : la culture recommandée (`label`, ~22 classes : rice, maize, chickpea, kidneybeans, banana, mango, coffee, cotton, etc.) + les 3 meilleures probabilités
- **Type de problème** : classification multiclasse
- **Dataset** : *Crop Recommendation Dataset* (Kaggle), fichier `Crop_recommendation.csv`, ~2200 lignes, sans valeurs manquantes
- **Modèle** : `RandomForestClassifier` de scikit-learn (comparé à une régression logistique et à un gradient boosting via MLflow)

### 1.3 Pourquoi ce sujet
- Données tabulaires simples : l'entraînement prend quelques secondes, le temps est consacré au **pipeline MLOps**, qui est le cœur de l'évaluation.
- Cas d'usage concret et compréhensible lors d'une soutenance.
- Le data drift a du sens : le climat et les sols changent selon les régions et les saisons.

### 1.4 Stack technique

| Besoin | Outil |
|--------|-------|
| Versionner les données | **DVC** |
| Modèle ML | **scikit-learn** |
| Suivi des expériences | **MLflow** |
| API | **FastAPI** + **Swagger** (`/docs`) |
| Monitoring | **Evidently AI** |
| CI/CD | **GitHub Actions** |
| Conteneurisation | **Docker** |
| Déploiement | **Hugging Face Spaces** (SDK Docker) |

---

## 2. Le pipeline imposé, expliqué

Le schéma fourni comporte 6 étapes numérotées, qui forment une **boucle** : le monitoring ré-alimente l'entraînement.

```
 [DVC: données] → [1. Entraînement: sklearn + MLflow] → model.pkl
                                                           │
                                                           ▼
 [6. Monitor: Evidently] ◄── [5. Deploy] ◄── [4. Build: Docker] ◄── [3. CI/CD: GitHub] ◄── [2. Code: FastAPI]
        │
        └──(data drift détecté)──► retour à l'étape 1 (ré-entraînement)
```

### Étape 1 — Entraînement
- Les données sont versionnées avec **DVC** (le CSV n'est pas dans Git, seul le fichier `.dvc` l'est).
- Le script `train.py` entraîne le modèle avec **scikit-learn**.
- **MLflow** enregistre à chaque exécution : paramètres, métriques (accuracy, F1), et le modèle.
- Le meilleur modèle est exporté en `model.pkl`.

### Étape 2 — Code
- Le `model.pkl` est exposé par une API **FastAPI** (`/predict`, `/health`).
- La documentation **Swagger** est générée automatiquement sur `/docs`.
- **Evidently AI** analyse les requêtes reçues pour détecter la dérive des données.

### Étape 3 — CI/CD (GitHub)
- Chaque `push` sur `main` déclenche un workflow **GitHub Actions** : installation, tests (`pytest`), build Docker, puis déploiement.

### Étape 4 — Build (Docker)
- Une image Docker contient l'API, le modèle et les dépendances : l'application tourne partout de la même façon.

### Étape 5 — Deploy
- L'image est déployée sur **Hugging Face Spaces** (SDK Docker). Sur le schéma d'origine, l'icône de déploiement ressemble à AWS ; **on la remplace par le logo Hugging Face** dans la capture finale.
- Les utilisateurs accèdent à l'API et à Swagger via une URL publique.

### Étape 6 — Monitor
- Trois axes de surveillance, comme sur le schéma : **Modèle** (qualité des prédictions, distribution des classes prédites), **Data Drift** (comparaison données d'entraînement vs requêtes réelles avec Evidently), **Infra** (santé du service : `/health`, temps de réponse, logs du Space).
- Si un drift est détecté, on ré-entraîne (retour à l'étape 1).

---

## 3. Plan d'implémentation détaillé

### Phase 0 — Préparation de l'environnement
**Objectif** : repo propre, environnement isolé.

1. Créer le dépôt GitHub `agri-ai` (public) et le cloner.
2. Créer un environnement virtuel Python 3.11 : `python -m venv .venv`.
3. Créer l'arborescence :

```
agri-ai/
├── data/
│   └── raw/                  # Crop_recommendation.csv (géré par DVC)
├── src/
│   ├── __init__.py
│   ├── train.py              # entraînement + MLflow
│   ├── monitor.py            # rapport Evidently
│   └── api/
│       ├── __init__.py
│       ├── main.py           # application FastAPI
│       ├── schemas.py        # modèles Pydantic
│       └── predictor.py      # chargement du modèle + prédiction
├── models/                   # model.pkl (+ metrics.json)
├── logs/                     # predictions.csv (requêtes loggées)
├── reports/                  # rapports Evidently HTML
├── tests/
│   ├── test_api.py
│   └── test_train.py
├── docs/
│   └── pipeline.png          # capture du pipeline (livrable)
├── .github/workflows/ci.yml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── dvc.yaml
├── requirements.txt
└── README.md
```

4. Créer `requirements.txt` avec des versions **épinglées** : `pandas`, `scikit-learn`, `joblib`, `mlflow`, `dvc`, `fastapi`, `uvicorn[standard]`, `pydantic`, `evidently`, `pytest`, `httpx`.
5. Commit initial.

**Critère de validation** : `pip install -r requirements.txt` passe sans erreur.

---

### Phase 1 — Données + DVC (étape 1 du pipeline)
1. Télécharger `Crop_recommendation.csv` dans `data/raw/`.
2. `dvc init`, puis `dvc add data/raw/Crop_recommendation.csv`.
3. Configurer un remote DVC simple : dossier local hors du repo (`dvc remote add -d storage ../dvc-storage`) ou Google Drive.
4. `git add data/raw/Crop_recommendation.csv.dvc data/raw/.gitignore .dvc` puis commit.
5. Faire une courte exploration (nombre de lignes, classes équilibrées, pas de valeurs manquantes) et la noter dans le README.

**Critère de validation** : `dvc status` est propre, le CSV n'apparaît pas dans `git status`.

---

### Phase 2 — Entraînement + MLflow (étape 1)
1. Écrire `src/train.py` :
   - charger le CSV, séparer features/cible, `train_test_split` (80/20, `stratify=y`, `random_state=42`) ;
   - entraîner **au moins 3 modèles** (RandomForest, LogisticRegression avec scaling, GradientBoosting) dans des *runs* MLflow distincts ;
   - pour chaque run : `mlflow.log_params`, `mlflow.log_metrics` (accuracy, f1_macro), `mlflow.sklearn.log_model` ;
   - sélectionner le meilleur selon `f1_macro`, l'exporter avec `joblib.dump` dans `models/model.pkl` et écrire `models/metrics.json` ;
   - sauvegarder aussi `models/reference_data.csv` (échantillon du jeu d'entraînement) pour Evidently ;
   - garder le modèle **léger** (par ex. `n_estimators=100`, `max_depth` limitée) pour que `model.pkl` reste sous ~10 Mo.
2. Définir la stage DVC dans `dvc.yaml` (deps : CSV + `train.py` ; outs : `models/model.pkl`).
3. Lancer `mlflow ui` et **faire une capture** des runs (utile pour la soutenance).
4. Écrire `tests/test_train.py` (le modèle charge, accuracy > 0.9 sur le jeu de test).

**Critère de validation** : `python -m src.train` produit `model.pkl` avec accuracy attendue ≥ 0.95, et `dvc repro` fonctionne.

---

### Phase 3 — API FastAPI + Swagger (étape 2)
1. `schemas.py` — modèles Pydantic :
   - `CropInput` : `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` avec bornes réalistes (`Field(ge=..., le=...)`) et un exemple (`json_schema_extra`).
   - `CropPrediction` : `recommended_crop`, `confidence`, `top3` (liste culture + probabilité).
2. `predictor.py` : charge `model.pkl` **une seule fois** au démarrage (lifespan) et expose `predict(input)`.
3. `main.py` — routes :
   - `GET /` : message d'accueil + lien vers `/docs`
   - `GET /health` : statut, version du modèle, uptime
   - `GET /crops` : liste des cultures supportées
   - `POST /predict` : prédiction (loggée dans `logs/predictions.csv`)
   - `GET /monitoring/report` : renvoie le rapport Evidently HTML (Phase 5)
4. **Soigner Swagger** : `title`, `description` (en Markdown), `version`, `tags` par route, `summary`, `description`, `response_model`, exemples de requête et codes d'erreur (422 pour les valeurs invalides).
5. Écrire `tests/test_api.py` avec `TestClient` : `/health` = 200, `/predict` valide = 200, `/predict` invalide = 422.

**Critère de validation** : `uvicorn src.api.main:app --reload` puis `http://localhost:8000/docs` affiche une doc complète, et on peut tester `/predict` depuis Swagger. `pytest` est vert.

---

### Phase 4 — Docker (étape 4)
1. `Dockerfile` :
   - base `python:3.11-slim` ;
   - copie de `requirements.txt` puis `pip install --no-cache-dir` (pour profiter du cache) ;
   - copie de `src/` et `models/` ;
   - utilisateur non-root (Hugging Face l'apprécie, uid 1000) ;
   - dossiers `logs/` et `reports/` inscriptibles ;
   - `EXPOSE 7860` et `CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "7860"]`.
2. `.dockerignore` : `.venv`, `data/`, `mlruns/`, `.git`, `__pycache__`.
3. Build et test local : `docker build -t agri-ai .` puis `docker run -p 7860:7860 agri-ai`.

**Critère de validation** : `http://localhost:7860/docs` fonctionne depuis le conteneur.

---

### Phase 5 — Monitoring Evidently (étape 6)
1. `src/monitor.py` :
   - données de référence = `models/reference_data.csv` ;
   - données courantes = `logs/predictions.csv` (les entrées reçues par l'API) ;
   - générer un rapport **Data Drift** (et idéalement Data Summary) en HTML dans `reports/drift_report.html` ;
   - **épingler la version d'Evidently** et suivre sa documentation officielle pour cette version (l'API a changé entre versions).
2. Exposer le rapport via `GET /monitoring/report` (génération à la demande, message clair s'il y a trop peu de requêtes).
3. Monitoring **infra** : `/health` enrichi (uptime, nombre de requêtes, latence moyenne) ; optionnellement `/metrics` au format Prometheus.
4. Script `scripts/simulate_drift.py` : envoie des requêtes avec des valeurs décalées (par ex. pluviométrie très élevée) pour **démontrer un drift** pendant la soutenance.

**Critère de validation** : après l'envoi de quelques dizaines de requêtes, le rapport HTML s'ouvre et le drift apparaît avec les requêtes simulées.

---

### Phase 6 — CI/CD GitHub Actions (étape 3)
1. `.github/workflows/ci.yml`, déclenché sur `push` et `pull_request` vers `main` :
   - job **test** : checkout, setup Python 3.11, cache pip, `pip install -r requirements.txt`, `pytest` ;
   - job **build** (needs: test) : `docker build` pour vérifier que l'image se construit ;
   - job **deploy** (needs: build, uniquement sur `main`) : pousse le code vers le Space Hugging Face.
2. Secrets GitHub à créer : `HF_TOKEN` (token Hugging Face avec droits d'écriture) ; variables `HF_USERNAME` et `HF_SPACE`.
3. Déploiement : `git push --force https://$HF_USERNAME:$HF_TOKEN@huggingface.co/spaces/$HF_USERNAME/$HF_SPACE main` (le workflow doit faire un `fetch-depth: 0`).
4. Ajouter un badge du workflow dans le README.

**Critère de validation** : un push sur `main` fait passer les 3 jobs au vert et met à jour le Space.

---

### Phase 7 — Déploiement Hugging Face Spaces (étape 5)
1. Créer un Space : SDK **Docker**, visibilité publique.
2. Le `README.md` à la racine du repo doit commencer par cet en-tête YAML (Hugging Face le lit) :

```
---
title: Agri AI - Crop Recommendation
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---
```

3. Vérifier que `model.pkl` est bien dans le dépôt poussé (sinon utiliser Git LFS s'il dépasse 10 Mo).
4. Attendre le build du Space (onglet *Logs*), puis tester `https://<user>-<space>.hf.space/docs`.

**Critère de validation** : le lien du Space affiche Swagger et `/predict` répond correctement. **C'est le livrable 3.**

---

### Phase 8 — Capture du pipeline + README final (livrables 1 et 2)
1. Refaire le schéma du pipeline (draw.io ou Excalidraw) adapté au projet : DVC → scikit-learn/MLflow → `model.pkl` → FastAPI → GitHub Actions → Docker → **Hugging Face Spaces** → Evidently (boucle vers l'entraînement). Exporter en `docs/pipeline.png`. **C'est le livrable 1.**
2. `README.md` final : description du projet, schéma, stack, installation locale, commandes (`dvc repro`, `pytest`, `docker run`), exemple de requête `curl`, lien du Space, captures (Swagger, MLflow, rapport Evidently).
3. Vérifier que le repo contient tout : code IA + API. **C'est le livrable 2.**

---

### Checklist finale

- [ ] `docs/pipeline.png` : capture de l'architecture complète
- [ ] Repo GitHub public avec le code de l'IA (`train.py`) et de l'API (`src/api/`)
- [ ] Lien du Space HF fonctionnel, `/docs` (Swagger) accessible
- [ ] DVC, MLflow, Evidently, Docker, GitHub Actions tous utilisés et visibles dans le repo
- [ ] Tests au vert dans GitHub Actions
- [ ] README complet

---

## 4. Prompts pour l'agent

### 4.1 Prompt maître (à coller en premier)

```text
Tu es un ingénieur MLOps senior. Tu m'aides à réaliser un projet d'Intelligence Artificielle complet, dans un repository GitHub nommé "agri-ai".

CONTEXTE
- Thème : IA spécialisée en agriculture, recommandation de culture (classification multiclasse).
- Dataset : Crop Recommendation (Kaggle), fichier Crop_recommendation.csv, colonnes N, P, K, temperature, humidity, ph, rainfall, label (22 cultures).
- Modèle : scikit-learn (RandomForest, comparé à LogisticRegression et GradientBoosting).
- Le fichier PROJET_IA_AGRICULTURE.md à la racine du repo décrit le projet, le pipeline et le plan en 8 phases. Lis-le en entier avant de commencer : il fait foi.

PIPELINE IMPOSÉ (6 étapes)
1. Entraînement : DVC (versioning des données) + scikit-learn + MLflow
2. Code : FastAPI (endpoint /predict, documentation Swagger sur /docs) + Evidently AI
3. CI/CD : GitHub Actions
4. Build : Docker
5. Deploy : Hugging Face Spaces (SDK Docker, port 7860)
6. Monitor : modèle, data drift (Evidently), infra

LIVRABLES
1. Capture du pipeline (docs/pipeline.png)
2. Repository GitHub avec le code de l'IA et de l'API
3. Lien du Space Hugging Face avec Swagger fonctionnel

RÈGLES DE TRAVAIL
- Travaille phase par phase, dans l'ordre du document. À la fin de chaque phase : exécute les commandes de vérification, montre-moi le résultat, résume ce qui a été fait, puis ATTENDS ma validation avant de passer à la suivante.
- Un commit Git par phase, avec un message clair (convention : feat:, chore:, ci:, docs:, test:).
- Épingle toutes les versions dans requirements.txt. Pour Evidently, MLflow et FastAPI, consulte la documentation de la version installée au lieu de te fier à ta mémoire, car leurs API changent.
- Code propre : typage, docstrings courtes, pas de chemins en dur (utilise pathlib), pas de secrets dans le code.
- Ne fais rien de destructif (force push, suppression de fichiers, modification de dépôts distants) sans me demander. Le seul force push autorisé est celui, prévu dans le workflow CI, vers le Space Hugging Face.
- Si une information me manque (nom d'utilisateur GitHub/HF, token, remote DVC), demande-la-moi au lieu de l'inventer.
- Si une étape échoue, diagnostique la cause réelle et propose un correctif ; ne contourne pas un test qui échoue en le supprimant.

Confirme que tu as lu PROJET_IA_AGRICULTURE.md, résume le plan en 8 lignes, puis demande-moi mon feu vert pour démarrer la Phase 0.
```

### 4.2 Prompts par phase

**Phase 0**
```text
Exécute la Phase 0 : crée l'arborescence du projet décrite dans PROJET_IA_AGRICULTURE.md, l'environnement virtuel Python 3.11, requirements.txt avec versions épinglées, .gitignore (Python, .venv, mlruns, logs, reports) et un README minimal. Vérifie que l'installation passe, fais le commit initial, puis montre-moi l'arborescence et attends ma validation.
```

**Phase 1**
```text
Exécute la Phase 1 : place Crop_recommendation.csv dans data/raw/ (je te fournis le fichier ou son chemin), initialise DVC, versionne le CSV avec dvc add, configure un remote DVC local (dossier ../dvc-storage), fais le commit des fichiers .dvc. Fais une courte exploration du dataset (dimensions, classes, valeurs manquantes) et donne-moi les résultats. Vérifie avec dvc status et git status.
```

**Phase 2**
```text
Exécute la Phase 2 : écris src/train.py. Entraîne RandomForest, LogisticRegression (avec StandardScaler dans un Pipeline) et GradientBoosting, chacun dans un run MLflow distinct (params, accuracy, f1_macro, modèle). Split 80/20 stratifié, random_state=42. Exporte le meilleur modèle (selon f1_macro) dans models/model.pkl avec joblib, écris models/metrics.json et models/reference_data.csv. Garde model.pkl sous 10 Mo. Ajoute la stage dans dvc.yaml et tests/test_train.py. Lance l'entraînement, montre-moi les métriques de chaque modèle et vérifie dvc repro.
```

**Phase 3**
```text
Exécute la Phase 3 : crée l'API FastAPI dans src/api/ (schemas.py, predictor.py, main.py) avec les routes GET /, GET /health, GET /crops, POST /predict. Validation Pydantic avec bornes réalistes et exemples. Le modèle est chargé une seule fois au démarrage (lifespan). Chaque prédiction est ajoutée à logs/predictions.csv (horodatage, 7 entrées, culture prédite, confiance). Soigne la documentation Swagger : titre, description Markdown, tags, summary, response_model, exemples. Écris tests/test_api.py (health 200, predict 200, predict invalide 422), lance pytest, puis démarre le serveur et vérifie /docs.
```

**Phase 4**
```text
Exécute la Phase 4 : écris le Dockerfile (python:3.11-slim, installation des dépendances avant la copie du code, utilisateur non-root uid 1000, dossiers logs/ et reports/ inscriptibles, port 7860, lancement par uvicorn) et .dockerignore. Build l'image, lance le conteneur et vérifie que /docs et /predict fonctionnent depuis http://localhost:7860. Donne-moi la taille de l'image.
```

**Phase 5**
```text
Exécute la Phase 5 : écris src/monitor.py avec Evidently (version épinglée, consulte sa documentation officielle) pour générer un rapport de data drift entre models/reference_data.csv et logs/predictions.csv, sauvegardé en reports/drift_report.html. Ajoute la route GET /monitoring/report (gère proprement le cas où il y a trop peu de requêtes). Enrichis /health avec uptime, nombre de requêtes et latence moyenne. Crée scripts/simulate_drift.py qui envoie une centaine de requêtes avec des valeurs décalées (pluviométrie et température anormales). Lance la simulation et prouve que le drift est détecté dans le rapport.
```

**Phase 6**
```text
Exécute la Phase 6 : écris .github/workflows/ci.yml avec trois jobs : test (pytest), build (docker build, needs: test) et deploy (needs: build, uniquement sur main) qui pousse vers le Space Hugging Face via HF_TOKEN, HF_USERNAME et HF_SPACE (secrets/variables GitHub, fetch-depth: 0). Ajoute le badge au README. Donne-moi la liste exacte des secrets à créer dans GitHub et comment générer le token Hugging Face. Ne pousse rien vers le Space avant que j'aie configuré les secrets.
```

**Phase 7**
```text
Exécute la Phase 7 : ajoute l'en-tête YAML Hugging Face (sdk: docker, app_port: 7860) en haut du README.md, vérifie que model.pkl est bien suivi par Git (ou configure Git LFS s'il dépasse 10 Mo) et guide-moi pour créer le Space. Une fois les secrets configurés, déclenche le déploiement, surveille les logs de build et vérifie que https://<user>-<space>.hf.space/docs répond.
```

**Phase 8**
```text
Exécute la Phase 8 : génère le schéma du pipeline complet (DVC, scikit-learn/MLflow, model.pkl, FastAPI, GitHub Actions, Docker, Hugging Face Spaces, Evidently, boucle de monitoring vers l'entraînement) sous forme de fichier éditable (Mermaid ou SVG) et exporte docs/pipeline.png. Finalise le README (description, schéma, stack, installation, commandes, exemple curl, lien du Space, captures). Termine en vérifiant la checklist finale de PROJET_IA_AGRICULTURE.md point par point.
```

---

## 5. Exemple de requête de test

```bash
curl -X POST "https://<user>-<space>.hf.space/predict" \
  -H "Content-Type: application/json" \
  -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
```

Réponse attendue (indicative) : `{"recommended_crop": "rice", "confidence": 0.98, "top3": [...]}`

---

## 6. Points de vigilance

- **Taille du modèle** : un RandomForest trop grand dépasse vite 10 Mo ; limiter `n_estimators` et `max_depth`, sinon Git LFS.
- **Données dans la CI** : le CSV géré par DVC n'est pas dans GitHub ; la CI n'en a pas besoin si `model.pkl` est commité et que les tests utilisent un petit échantillon.
- **Versions Evidently** : l'API a beaucoup changé d'une version à l'autre ; épingler la version et suivre sa doc.
- **Fichiers en écriture sur HF** : les logs écrits dans le conteneur sont perdus à chaque redémarrage du Space ; c'est acceptable pour la démo.
- **Secrets** : ne jamais commiter `HF_TOKEN`, uniquement les secrets GitHub.
