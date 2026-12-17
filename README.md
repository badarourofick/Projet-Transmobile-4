# TransMobil SA

Projet de prédiction fiable des durées de trajet sous forme d'intervalles à 90 %,
avec calibration conforme, agent LLM à function calling, API FastAPI et tableau de bord.

## Rôles

- Étudiant A — Modélisation et service : BADAROU ROFICK
- Étudiant B — Calibration et agent : FADILOU DIENG

## Données

Les fichiers sont présents dans `data/` après extraction de `transmobil_dataset.zip`.
Le découpage obligatoire est temporel :

- entraînement : janvier à juillet 2025
- calibration : août 2025
- validation : septembre 2025
- test caché : octobre à décembre 2025

## Installation

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[model,dev]"
```

## Commandes

```powershell
make data
make train
make calibrate
make evaluate
make serve
make replay
make test
make lint
```

## Règles importantes

- `arrival_ts` est une fuite de données et ne doit jamais être utilisée.
- Les prédictions doivent rester reproductibles sur les trois découpages temporels.
- Chaque valeur affichée par l'agent doit provenir d'un appel d'outil traçable.

