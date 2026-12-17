# Analyse descriptive des données, visualisations et clustering

Cette section synthétise les enseignements clés issus de l'analyse descriptive, des tests statistiques, des visualisations (`figures/analysis/A01` à `A12`) et des analyses de clustering menées sur les trois jeux nettoyés (`data/processed/{tunisair,nyc13,nyc23}_clean.parquet`, totalisant **842 856 vols**). L'ensemble des calculs est reproductible via `python scripts/run_analysis.py` et détaillé dans le Notebook 05 (`notebooks/05_descriptive_analysis_and_clustering.ipynb`).

---

## 1. Synthèse statistique globale des retards

| Jeu de données | Vols propres | Retard ≥ 15 min | Retard sévère ≥ 60 min | Moyenne (min) | Médiane (min) | P90 (min) | Asymétrie (skew) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tunisair (2016–2018)**\* | 92 692 | **56,34 %** | 20,98 % | 55,92 | 19,0 | 145,0 | 8,00 |
| **NYC 2013 (BTS)** | 327 346 | **24,47 %** | 8,65 % | 6,90 | −5,0 | 52,0 | 3,72 |
| **NYC 2023 (BTS)** | 422 818 | **21,27 %** | 8,47 % | 4,34 | −10,0 | 50,0 | 6,90 |

\* *Rappel méthodologique : la documentation Zindi ne précise pas si le retard Tunisair correspond au départ ou à l'arrivée, et les valeurs négatives (avances) sont tronquées à 0 dans la source. Les taux Tunisair et BTS ne doivent donc pas être comparés en niveau absolu, mais analysés sur leurs dynamiques internes.*

**Constats majeurs (`A01`) :**
- Les trois distributions sont **fortement asymétriques à droite** (queues extrêmes jusqu'à > 1 200 min) : la moyenne est nettement tirée vers le haut par les retards sévères (≥ 60 min).
- Sur les vols NYC (BTS), la majorité des vols arrivent à l'heure ou en avance (59,4 % en 2013 ; 66,5 % en 2023), mais la part de retards sévères reste stable autour de 8,5 %.

---

## 2. Dynamiques temporelles et opérationnelles

- **Saisonnalité mensuelle (`A02`) :** Les pics de retard coïncident avec la haute saison estivale (juin–août) ainsi qu'en décembre, tandis que l'automne (septembre–novembre) affiche les meilleurs taux de ponctualité sur les deux continents. Le test du Chi-2 confirme un effet hautement significatif ($p < 10^{-300}$, $V$ de Cramér = 0,163 sur NYC 2023 ; 0,138 sur NYC 2013 ; 0,128 sur Tunisair).
- **Effet « boule de neige » horaire (`A03`, `A04`) :** L'heure de départ programmée est le **premier déterminant temporel** ($V$ de Cramér = 0,246 sur Tunisair, 0,198 sur NYC 2013, 0,166 sur NYC 2023 ; corrélation de Spearman $\rho = +0,14$ à $+0,20$). Les retards s'accumulent au fil des rotations d'appareils : le risque de retard double à triple entre les départs matinaux (6h–8h) et la tranche 18h–21h.
- **Disparités entre compagnies et routes (`A05`, `A06`) :** À New York (2023), l'écart entre compagnies atteint plus de 25 points entre les opérateurs les plus ponctuels et les moins ponctuels ($V$ de Cramér = 0,145). Sur Tunisair, l'aéroport d'origine est le facteur le plus discriminant ($V$ de Cramér = 0,271).
- **Propagation départ → arrivée (`A07`) :** Sur NYC 2023, la corrélation entre retard au départ et retard à l'arrivée atteint $r = 0,92+$ (Spearman $\rho = 0,636$), montrant qu'un retard au décollage est rarement rattrapé en vol. Toutefois, cette variable est *a posteriori* et exclue de la prédiction H−1.

---

## 3. Impact météorologique (NYC 2023)

L'appariement horaire entre `nyc23_clean.parquet` et `weather.csv` couvre **99,80 %** des vols (405 045 vols complets sur les variables météo) (`A08`, `A09`) :

- **Visibilité :** le taux de retard passe de **19,3 %** par visibilité optimale (10 miles) à **37,9 %** lorsque la visibilité chute sous 2 miles (retard moyen : +23,1 min contre +2,2 min).
- **Précipitations :** de **19,4 %** sans pluie à **32,6 %** sous pluie légère et **42,7 %** sous précipitations modérées à fortes (P90 = 128 min).
- **Vent :** de **19,2 %** par vent calme (< 10 mph) à **32,3 %** au-delà de 20 mph.
---

## 5. Implications directes pour la modélisation (Phase 4)

1. **Variables prioritaires (H−1)** : heure de départ programmée (et encodage cyclique / interaction Jour × Heure), saisonnalité mensuelle, conditions météo au départ (visibilité, précipitations, vent, pression), identité de la compagnie et profil historique de la route (cluster de route calculé sur le jeu d'entraînement uniquement pour éviter toute fuite).
2. **Gestion du déséquilibre et de l'asymétrie** : privilégier PR-AUC, F1 et score de Brier en classification binaire, et MAE / quantiles (ou perte de Huber) en régression.
3. **Validation temporelle** : compte tenu de la forte saisonnalité et de la dérive entre 2013 et 2023, utiliser un découpage chronologique ou stratifié par mois/année plutôt qu'un tirage aléatoire naïf.
