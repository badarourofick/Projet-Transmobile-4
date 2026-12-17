# Revues de sprint

## Livrables finalisés

- Préparation des données avec découpage temporel Janvier-Juillet / Août / Septembre.
- Modèles quantiles LightGBM et régression quantile, avec suppression des croisements.
- Calibration conforme Split/CQR et métriques de couverture, largeur et Winkler.
- API FastAPI `/health`, `/predict`, `/chat`, `/feedback` et `/coverage`.
- Agent à function calling avec résolution des arrêts, météo, prédiction et trace JSONL.
- Dashboard Streamlit relié à l’API pour le suivi et les prédictions.
- Replay ACI sur le jeu de validation.
- Conteneurisation API et dashboard avec Docker Compose.

## Validation finale

- 20 tests automatisés passent.
- Ruff passe sur le code Python.
- Mypy passe sur les modules de calibration et d’agent.
- Couverture CQR observée : 89,43 % pour une cible de 90 %.
