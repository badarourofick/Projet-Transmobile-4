# Jeu de données TransMobil SA — janvier à septembre 2025

Données **synthétiques** de trajets sur le réseau fictif TransMobil SA (Dakar et banlieue),
fournies pour le projet « Prévoir la durée des trajets avec un intervalle fiable ».

## Fichiers

| Fichier | Lignes | Contenu |
| --- | --- | --- |
| `transmobil_trips_2025_01_09.parquet` | 223 871 | Trajets de janvier à septembre 2025 (format recommandé) |
| `transmobil_trips_2025_01_09.csv` | 223 871 | Même contenu en CSV (séparateur `,`, UTF-8) |
| `stops.csv` | 120 | Arrêts : identifiant, nom, commune, latitude, longitude |
| `lines.csv` | 15 | Lignes : mode, nombre d'arrêts, longueur, séquence des arrêts |
| `calendar_2025_01_09.csv` | 273 | Météo et événement de chaque jour |

Les trajets d'octobre à décembre 2025 forment le **jeu de test caché** : l'enseignant publiera
leurs variables (sans la cible) le 18 décembre 2026 dans `test_cache.csv`.

## Dictionnaire des variables (`transmobil_trips_*`)

| Variable | Type | Description |
| --- | --- | --- |
| `trip_id` | str | Identifiant unique, croissant dans le temps |
| `line_id` | str | Ligne L01 à L15 |
| `mode` | str | `brt` (L01, L02), `minibus` (L13 à L15), `bus` (autres) |
| `origin_stop`, `dest_stop` | str | Arrêts de montée et de descente (clé vers `stops.csv`) |
| `n_stops` | int | Nombre d'inter-arrêts parcourus |
| `distance_km` | float | Distance sur le tracé de la ligne |
| `departure_ts` | datetime | Départ (heure locale, service 5h–23h) |
| `weather` | str | `sec`, `pluie_legere`, `forte_pluie` (hivernage juillet–octobre) |
| `event` | str | `aucun`, `marche` (dimanche), `match`, `fete_religieuse` |
| `traffic_index` | float [0,1] | Indice de congestion capteur ; **manquant** dans environ 6 % des cas |
| `driver_experience_y` | float | Ancienneté du chauffeur (années) |
| `vehicle_age_y` | float | Âge du véhicule (années) |
| `duration_min` | float | **Cible** : durée réelle du trajet en minutes |
| `arrival_ts` | datetime | Heure d'arrivée réelle |

## Avertissements

- `arrival_ts` est calculée à partir de la cible : c'est une **fuite de données**. Elle ne doit
  jamais servir de variable explicative.
- Les valeurs manquantes de `traffic_index` ne sont pas aléatoires : réfléchissez à leur cause
  avant de les imputer.
- La variance de la durée n'est pas constante : elle dépend du mode, de l'heure, de la météo et
  des événements. Une queue droite épaisse (pannes, déviations) est présente.
- Le réseau peut évoluer après septembre. Un modèle robuste doit le supposer.

## Découpage imposé (temporel)

| Rôle | Période |
| --- | --- |
| Entraînement | janvier à juillet 2025 |
| Calibration conforme | août 2025 |
| Validation | septembre 2025 |
| Test caché | octobre à décembre 2025 (fourni le 18 décembre, sans la cible) |

## Chargement

```python
import pandas as pd

trips = pd.read_parquet("transmobil_trips_2025_01_09.parquet")
m = trips["departure_ts"].dt.month
train, calib, valid = trips[m <= 7], trips[m == 8], trips[m == 9]
```
