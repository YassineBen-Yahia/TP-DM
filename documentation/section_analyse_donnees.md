# Analyse descriptive des données, visualisations et clustering

Cette section synthétise les enseignements clés issus de l'analyse descriptive, des tests statistiques, des visualisations (`figures/analysis/A01` à `A14`) et des analyses de clustering menées sur les trois jeux nettoyés (`data/processed/{tunisair,nyc13,nyc23}_clean.parquet`, totalisant **842 856 vols**). L'ensemble des calculs est reproductible via `python scripts/run_analysis.py` et détaillé dans le Notebook 05 (`notebooks/05_descriptive_analysis_and_clustering.ipynb`).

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

## 4. Clustering des routes (segmentation non supervisée)

**Objectif :** identifier des familles de routes (aéroport de départ → aéroport d'arrivée) au comportement de retard similaire. Le clustering porte sur les routes plutôt que sur les vols : un vol est décrit surtout par des variables catégorielles, alors qu'une route agrège des centaines de vols en indicateurs numériques robustes, ce qui donne des groupes lisibles et directement interprétables. Chaque jeu est segmenté **séparément**, les définitions du retard (arrivée BTS vs « non précisée » Zindi) n'étant pas comparables. Code : `src/clustering.py` et `src/clustering_figures.py`.

**Données et variables.** Routes d'au moins 50 vols : 214 routes Tunisair (96,4 % des vols), 200 routes NYC 2013 et 231 routes NYC 2023 (≈ 99,8 % des vols). Cinq variables, une par comportement, ont été retenues après une matrice de corrélation de Spearman (les variables redondantes — médiane du retard, part ≥ 60 min, heure moyenne de départ — sont corrélées à ρ = 0,61 à 0,98 avec une variable retenue) :

| Variable | Comportement mesuré |
|---|---|
| Taux de retard ≥ 15 min | fréquence des retards |
| P90 du retard (min) | sévérité des pires vols |
| Distance (km) | longueur de la route (BTS pour NYC ; distance orthodromique calculée depuis OurAirports pour Tunisair) |
| Part des départs ≥ 18 h | exposition à l'effet « boule de neige » |
| Trafic (log vols/an) | congestion / importance de la route |

**Méthode.** Standardisation (z-score) puis K-Means (20 initialisations, graine 42). Le nombre de clusters est choisi par la méthode du coude et la silhouette pour k = 2 à 8, en retenant la meilleure silhouette dans la plage interprétable k = 3 à 6 (`A10`) : k = 2 ne ferait que séparer routes ponctuelles et retardées, k > 6 produirait des clusters de quelques routes. Les clusters sont validés par une classification ascendante hiérarchique (CAH, critère de Ward) coupée au même k (`A13`) et visualisés par ACP (`A11`).

| Jeu | Routes | k | Silhouette | ARI K-Means / CAH | Variance ACP (2 axes) |
|---|---:|---:|---:|---:|---:|
| Tunisair | 214 | 4 | 0,310 | 0,76 | 64,6 % |
| NYC 2013 | 200 | 6 | 0,302 | 0,66 | 68,9 % |
| NYC 2023 | 231 | 5 | 0,320 | 0,67 | 70,1 % |

Les silhouettes (≈ 0,30) traduisent une structure **réelle mais modérée** : les routes forment un continuum plutôt que des groupes très séparés. L'accord élevé entre deux algorithmes indépendants (ARI 0,66 à 0,76) montre toutefois que les groupes ne sont pas un artefact de K-Means. Sur l'ACP, l'axe 1 est porté par le taux de retard et le P90 (axe « risque de retard »), l'axe 2 par le trafic, la distance et la part de départs du soir.

**Profils obtenus (`A12`)** — clusters numérotés par taux de retard croissant ; les noms sont relatifs à chaque jeu :

- **Tunisair :** C1 *risque faible, faible trafic* (80 routes, 33 % de retards, ex. MIR-ORY, DJE-MIR) ; C2 *risque modéré, fort trafic* (79 routes, **71 % des vols**, 60 % de retards — les lignes principales TUN-ORY, TUN-MRS) ; C3 *risque élevé, départs du soir* (34 routes, 64 % de retards, 75 % de départs ≥ 18 h, P90 = 194 min) ; C4 *risque élevé, longue distance* (21 routes, **80 % de retards**, ≈ 3 560 km — Afrique subsaharienne et Golfe : JED-TUN, TUN-ABJ, BKO-TUN).
- **NYC 2023 :** C1 *risque faible, courte distance* (89 routes, 16 %, ex. LGA-DCA) ; C2 *risque faible, départs de journée, faible trafic* (31 routes, 16 %) ; C3 *risque modéré, fort trafic* (91 routes, **65 % des vols**, 24 %, ex. JFK-LAX, LGA-ORD) ; C4 *risque élevé, longue distance* (11 routes, 31 %, ex. JFK-HNL) ; C5 *risque élevé, départs du soir* (9 routes, **43 %**, 87 % de départs ≥ 18 h).
- **NYC 2013 :** même logique en 6 clusters ; le cluster le plus à risque (5 routes, 50 % de retards) regroupe des départs du soir vers des aéroports régionaux (EWR-DSM, EWR-OKC). Fait notable : les routes transcontinentales (JFK-LAX, JFK-SFO) étaient alors *peu* retardées (22 %).

**Constat transversal :** sur les deux continents, les routes les plus à risque combinent **longue distance** et/ou **départs du soir**, ce qui confirme à l'échelle des routes l'effet boule de neige observé à l'échelle des vols (section 2). Les grandes lignes à fort trafic, qui portent l'essentiel du volume, se situent dans un risque intermédiaire.

**Stabilité temporelle (`A14`).** Sur les 183 routes NYC présentes en 2013 et en 2023, l'accord entre les deux segmentations est faible (ARI = 0,14, et 0,11 à 0,20 même à k identique). La distance d'une route est parfaitement stable (ρ = +1,00) et son trafic l'est largement (ρ = +0,78), mais son taux de retard en 2013 ne prédit pas celui de 2023 (ρ = −0,12). **Le profil de retard d'une route n'est donc pas une propriété permanente** : il dépend du contexte d'exploitation de l'année (compagnies, congestion, horaires).

**Limites.** Les noms de clusters sont relatifs à chaque jeu (un « risque modéré » Tunisair à 60 % dépasse tout « risque élevé » NYC) ; les variables de retard sont dérivées de la cible, ce qui est légitime en analyse exploratoire mais impose des précautions en modélisation (voir section 5).

---

## 5. Implications directes pour la modélisation (Phase 4)

1. **Variables prioritaires (H−1)** : heure de départ programmée (et encodage cyclique / interaction Jour × Heure), saisonnalité mensuelle, conditions météo au départ (visibilité, précipitations, vent, pression), identité de la compagnie et profil historique de la route (cluster de route de la section 4, **recalculé sur le jeu d'entraînement uniquement** pour éviter toute fuite, et sur des années récentes puisque ces profils ne sont pas stables dans le temps).
2. **Gestion du déséquilibre et de l'asymétrie** : privilégier PR-AUC, F1 et score de Brier en classification binaire, et MAE / quantiles (ou perte de Huber) en régression.
3. **Validation temporelle** : compte tenu de la forte saisonnalité et de la dérive entre 2013 et 2023, utiliser un découpage chronologique ou stratifié par mois/année plutôt qu'un tirage aléatoire naïf.
