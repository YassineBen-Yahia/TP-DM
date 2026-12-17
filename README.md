# SmartDelay

**Analyse et prédiction du risque de retard des vols** — collecte, compréhension, audit de qualité, nettoyage, analyse descriptive et clustering de données de vols réelles (Tunisie et États-Unis), selon la méthodologie **CRISP-DM**.

Cible proposée : vol en retard si le retard à l'arrivée est **≥ 15 minutes** (définition du BTS), prédiction **une heure avant le départ programmé (H−1)**.

## Données

| Jeu | Lignes brutes | Lignes nettoyées | Période | Licence | Source | Dans ce dépôt |
|---|---:|---:|---|---|---|---|
| **Tunisair** — concours Zindi *Flight Delay Prediction Challenge* (Train + Test) | 117 166 | 92 692 | 2016–2018 | Règles Zindi | [Zindi](https://zindi.world/competitions/flight-delay-prediction-challenge/data) | **non** (redistribution interdite, voir `data/raw/tunisia/README.md`) |
| **nycflights23** — vols au départ de New York (JFK, LGA, EWR), données BTS | 435 352 | 422 818 | 2023 | CC0 | [ModernDive](https://moderndive.github.io/nycflights23/) | oui |
| **nycflights13** — vols au départ de New York (JFK, LGA, EWR), données BTS | 336 776 | 327 346 | 2013 | CC0 | [tidyverse](https://nycflights13.tidyverse.org/) | oui |
| **OurAirports** — aéroports et pays (coordonnées géographiques) | — | — | instantané | Domaine public | [OurAirports](https://ourairports.com/data/) | oui |
| **OpenFlights** — compagnies aériennes | — | — | instantané | ODbL 1.0 | [OpenFlights](https://openflights.org/data.php) | oui |

Les jeux `nycflights13` et `nycflights23` incluent aussi les tables `airports`, `airlines`, `planes` et `weather` (observations météo horaires).
Chaque fichier est tracé dans `data/manifests/acquisition_manifest.csv` (URL, date, taille, empreinte SHA-256, licence).

## Structure du dépôt

```text
config/            sources.yaml (registre des sources), project.yaml (paramètres CRISP-DM)
data/raw/          fichiers originaux, jamais modifiés
data/consolidated/ Parquet consolidés (traçabilité source_file / source_row) + rapports de consolidation
data/processed/    tables nettoyées et tables de rejets (*_clean.parquet, *_rejected.parquet)
data/manifests/    manifeste d'acquisition (SHA-256) et registre des sources
documentation/     sections de documentation et synthèse du rapport (nettoyage, analyse & clustering)
src/               acquisition, consolidation, datasets, profiling, quality_audit, visualization,
                   eda_figures, dictionary, cleaning*, descriptive_analysis, analysis_figures,
                   clustering, clustering_figures
scripts/           download_data, consolidate_data, clean_data, run_analysis,
                   build_notebooks, build_analysis_notebook, execute_notebooks, build_data_dictionary
notebooks/         01 contexte et sources · 02 compréhension des données · 03 audit de qualité ·
                   04 nettoyage et harmonisation · 05 analyse descriptive et clustering
figures/           figures PNG (200 dpi) et SVG (F01–F17 EDA/qualité, A01–A14 analyse/clustering)
tests/             tests unitaires pytest (acquisition, consolidation, nettoyage, analyse & clustering)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduire les résultats

```bash
# 1. Données Tunisair : télécharger Train.csv et Test.csv depuis Zindi (compte requis), puis :
python scripts/download_data.py --zindi-train chemin/Train.csv --zindi-test chemin/Test.csv
#    (les autres sources sont déjà dans data/raw ; elles sont retéléchargées si absentes)

# 2. Consolidation (contrôle automatique : aucune ligne perdue)
python scripts/consolidate_data.py

# 3. Nettoyage et harmonisation (écrit data/processed/ et results/cleaning_summary.csv)
python scripts/clean_data.py

# 4. Analyse descriptive, tests statistiques, visualisations (A01–A14) et clustering des routes
python scripts/run_analysis.py

# 5. Notebooks, exécutés dans l'ordre 01 → 05 (les tableaux sont écrits dans results/)
python scripts/build_notebooks.py
python scripts/build_analysis_notebook.py
python scripts/execute_notebooks.py

# 6. Tests unitaires
python -m pytest -q
```

## Principaux constats (Livrable 1)

### Qualité et nettoyage des données
- Le `target` Tunisair est un retard en minutes dont la nature (départ ou arrivée) n'est pas documentée par Zindi, et les avances (valeurs négatives) sont tronquées à 0 ; les heures réelles (ATD/ATA) ne sont pas fournies.
- Les lignes Tunisair de statut `SCH` et `DEL` ont toutes `target = 0` (vols vraisemblablement non réalisés), et 6 014 lignes ont un aéroport de départ égal à l'aéroport d'arrivée (préfixes `WKL`, `AOG`, `INT`…) ; toutes sont filtrées selon des règles explicites avec mise en quarantaine des conflits de clé (92 692 vols retenus sur 117 166).
- Dans les données BTS (`nycflights13` / `nycflights23`), les heures `hhmm` sont locales à chaque aéroport (avec gestion du cas `2400`) ; les vols annulés ou déroutés sans `arr_delay` sont séparés dans les tables de rejets (327 346 vols propres en 2013 et 422 818 en 2023).
- Conservation comptable vérifiée sur chaque jeu : `lignes d'entrée = lignes conservées + lignes rejetées`.

### Analyse descriptive, météo et clustering (842 856 vols nettoyés)
- **Taux de retard (≥ 15 min) :** 56,34 % sur Tunisair (*cible non précisée*), 24,47 % sur NYC 2013 et 21,27 % sur NYC 2023 (avec ~8,5 % de retards sévères ≥ 60 min à New York).
- **Effet « boule de neige » horaire :** premier facteur temporel ($V$ de Cramér = 0,246 sur Tunisair, 0,198 sur NYC 2013, 0,166 sur NYC 2023) ; le risque de retard double à triple entre 6h–8h et 18h–21h.
- **Saisonnalité :** pics en été (juin–août) et décembre, meilleure ponctualité en automne (septembre–novembre).
- **Météo (NYC 2023, appariement 99,80 % sur 405 045 vols) :** le taux de retard passe de 19,3 % par visibilité optimale (10 mi) à 37,9 % sous 2 mi, de 19,4 % sans pluie à 42,7 % sous précipitations modérées/fortes, et de 19,2 % par vent calme (< 10 mph) à 32,3 % au-delà de 20 mph (`A08`, `A09`).
- **Clustering des routes (K-Means validé par CAH de Ward) :** segmentation en 4 clusters pour Tunisair (ARI = 0,76), 6 pour NYC 2013 (ARI = 0,66) et 5 pour NYC 2023 (ARI = 0,67). Sur les deux continents, les routes les plus à risque combinent longue distance et/ou départs en soirée ; la comparaison 2013 vs 2023 montre cependant une faible stabilité temporelle des profils de retard (ARI = 0,14), imposant une validation chronologique en modélisation.

Le détail complet est disponible dans les notebooks exécutés (`notebooks/`) et dans `documentation/`.
