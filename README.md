# SmartDelay

**Analyse et prédiction du risque de retard des vols** — collecte, compréhension et audit de qualité de
données de vols réelles (Tunisie et États-Unis), selon la méthodologie CRISP-DM.

Cible proposée : vol en retard si le retard à l'arrivée est **≥ 15 minutes** (définition du BTS),
prédiction **une heure avant le départ programmé**.

## Données

| Jeu | Lignes | Période | Licence | Dans ce dépôt |
|---|---|---|---|---|
| Tunisair — concours Zindi *Flight Delay Prediction Challenge* (Train + Test) | 117 166 | 2016-2018 | règles Zindi | **non** (redistribution interdite, voir `data/raw/tunisia/README.md`) |
| nycflights23 — vols au départ de New York, données BTS | 435 352 | 2023 | CC0 | oui |
| nycflights13 — vols au départ de New York, données BTS | 336 776 | 2013 | CC0 | oui |
| OurAirports — aéroports et pays | — | instantané | domaine public | oui |
| OpenFlights — compagnies aériennes | — | instantané | ODbL 1.0 | oui |

Les jeux nycflights13/23 incluent aussi les tables `airports`, `airlines`, `planes` et `weather` (météo horaire).
Chaque fichier est tracé dans `data/manifests/acquisition_manifest.csv` (URL, date, taille, SHA-256, licence).

## Structure
```
config/            sources.yaml (sources), project.yaml (paramètres)
data/raw/          fichiers originaux, jamais modifiés
data/consolidated/ Parquet consolidés (traçabilité source_file / source_row) + rapports de consolidation
data/manifests/    manifeste d'acquisition
src/               acquisition, consolidation, datasets, profiling, quality_audit, visualization, eda_figures, dictionary
scripts/           download_data, consolidate_data, build_notebooks, execute_notebooks, build_data_dictionary
notebooks/         01 contexte et sources · 02 compréhension des données · 03 audit de qualité (exécutés)
figures/           figures PNG (200 dpi) et SVG
tests/             tests unitaires pytest
```

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduire les résultats
```bash
# 1. Données Tunisair : télécharger Train.csv et Test.csv depuis Zindi (compte requis), puis
python scripts/download_data.py --zindi-train chemin/Train.csv --zindi-test chemin/Test.csv
#    (les autres sources sont déjà dans data/raw ; elles sont retéléchargées si absentes)
# 2. Consolidation (contrôle automatique : aucune ligne perdue)
python scripts/consolidate_data.py
# 3. Notebooks, exécutés dans l'ordre 01 → 02 → 03 (les tableaux sont écrits dans results/)
python scripts/build_notebooks.py && python scripts/execute_notebooks.py
# 4. Tests
python -m pytest -q
```

## Principaux constats
- Le `target` Tunisair est un retard en minutes dont la nature (départ ou arrivée) n'est pas documentée par
  Zindi ; les heures réelles (ATD/ATA) ne sont pas fournies.
- Les lignes Tunisair de statut SCH et DEL ont toutes `target = 0` (vols vraisemblablement non réalisés).
- 6 014 lignes Tunisair ont un aéroport de départ égal à l'aéroport d'arrivée (préfixes WKL, AOG, INT…).
- Dans les données BTS, les heures sont locales à chaque aéroport ; les vols annulés n'ont pas de `dep_time`.
- Part de vols en retard (≥ 15 min à l'arrivée) : 24,5 % (NYC 2013), 21,3 % (NYC 2023).

Le détail est dans les notebooks exécutés (`notebooks/`).
