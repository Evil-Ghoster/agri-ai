# Note de livraison — Agri AI

**Projet** : API d'IA de recommandation de culture (MLOps de bout en bout)
**Date** : 29 décembre 2026

## Livrables

| # | Livrable | Lien / fichier |
|---|----------|----------------|
| 1 | **Capture du pipeline** | `docs/pipeline.png` — architecture complète en 6 étapes |
| 2 | **Repository GitHub** | https://github.com/Evil-Ghoster/agri-ai |
| 3 | **API déployée** | https://agri-ai-vyu1.onrender.com (documentation : `/docs`) |

## Ce que fait le projet

L'utilisateur saisit sept caractéristiques du sol et du climat (azote, phosphore,
potassium, température, humidité, pH, pluie). L'API recommande la culture la plus
adaptée, avec un score de confiance et les trois meilleures cultures.

## Pipeline mis en place

1. **Données** — versionnées avec DVC (`dvc.yaml`, `Crop_recommendation.csv.dvc`).
2. **Entraînement** — scikit-learn (Random Forest, régression logistique, Gradient
   Boosting), suivi des runs et des métriques avec MLflow. Le meilleur modèle est
   exporté dans `models/model.pkl`.
3. **API** — FastAPI : `/predict`, `/predict/batch`, `/chat`, `/health`, `/docs`
   (Swagger), `/admin/train` (protégé par clé), `/monitoring/report`.
4. **Évaluation** — 45 tests pytest et rapport de dérive des données avec
   Evidently AI (`src/monitor.py`).
5. **CI/CD** — GitHub Actions : tests, puis construction de l'image Docker.
6. **Build** — image Docker (`python:3.11-slim`, utilisateur non root, port
   dynamique, `HEALTHCHECK` sur `/health`).
7. **Déploiement** — Render (Web Service Docker gratuit, HTTPS, redéploiement à
   chaque push sur `main` via le Deploy Hook).
8. **Monitoring** — modèle (métriques, confiance), données (data drift Evidently),
   infrastructure (`/health` : latence, nombre de requêtes, disponibilité).

## Déploiement

Le service tourne sur **Render** : https://agri-ai-vyu1.onrender.com

- Documentation interactive : https://agri-ai-vyu1.onrender.com/docs
- État du service : https://agri-ai-vyu1.onrender.com/health

Exemple d'appel :

```bash
curl -X POST https://agri-ai-vyu1.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":202.9}'
```

Réponse : `{"recommended_crop":"rice","confidence":1.0,...}`

## Points à connaître

- **Hugging Face Spaces** n'est pas utilisé : depuis décembre 2026, un Space
  Docker exige un plan payant (PRO). Render offre une solution gratuite
  équivalente, avec une URL HTTPS publique et Swagger.
- Le service gratuit **se met en veille** après 15 minutes sans trafic. La
  première requête suivante prend jusqu'à une minute (réveil). Pour une démo,
  ouvrir `/health` une minute avant.
- **Limite** : 512 Mo de RAM et 0,1 processeur (plan gratuit), suffisant pour ce
  modèle.
- Le jeu de données n'est pas inclus dans l'image Docker (choix DVC). Sur le
  service en ligne, `/predict` et `/chat` fonctionnent ; `POST /admin/train`
  répond `503` tant que `AGRI_ADMIN_API_KEY` n'est pas configurée, puis `404`
  sans fichier de données.
- Les journaux de prédiction (`logs/predictions.csv`) et le modèle vivent dans
  le conteneur : le plan gratuit ne garde pas de disque persistant.

## Vérifications effectuées

- Workflow GitHub Actions : jobs `test`, `build` et `deploy` verts.
- Service en ligne : `/health` 200, `/docs` 200, `/predict` 200, `/chat` 200.
