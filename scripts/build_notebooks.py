#!/usr/bin/env python3
"""Construit les 3 notebooks pédagogiques à partir de ce script.

Les notebooks sont générés (puis exécutés par scripts/execute_notebooks.py) afin
de garantir qu'ils sont reproductibles et identiques d'une exécution à l'autre.
Toutes les valeurs chiffrées des interprétations sont calculées dans les cellules
de code (Markdown dynamique) : aucun résultat n'est écrit à la main.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''import sys, warnings
from pathlib import Path
ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
import pandas as pd, numpy as np
from IPython.display import display, Markdown, Image
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
def md(text): display(Markdown(text))
def show_fig(row, width=950):
    display(Image(filename=str(ROOT / row["file_png"]), width=width))
    md(f"**{row['figure_id']} — {row['title_fr']}** (source : `{row['dataset']}`, n = {fmt(int(row['n']))})"
       + f"\\n\\n*Interprétation.* {row['interpretation_fr']}\\n\\n*Limites.* {row['limitations_fr']}")
def fmt(x):
    return format(int(round(x)), ",").replace(",", "\\u202f")
print("Racine du projet :", ROOT.name)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


# =============================================================== NOTEBOOK 1
NB1 = [
("md", """# SmartDelay — Notebook 1 : compréhension du métier et sources de données

**Analyse et prédiction du risque de retard des vols par les techniques de Data Mining et de Machine Learning**

Phases CRISP-DM couvertes : *Business Understanding*, collecte et compréhension des données.

| Notebook | Contenu |
|---|---|
| **01** (ce notebook) | Contexte métier, CRISP-DM, inventaire et acquisition des sources, premier chargement |
| 02 | Compréhension des données : dimensions, schémas, statistiques, visualisations |
| 03 | Audit de qualité, adéquation de la cible, risques de fuite, recommandations de nettoyage |

> **Règle du projet :** toutes les valeurs affichées proviennent de l'exécution du code sur des données
> réelles téléchargées ou importées. Aucune donnée synthétique n'est utilisée."""),
("code", SETUP),
("md", """## 1. Compréhension du métier (*Business Understanding*)

### 1.1 Contexte
Un vol est conventionnellement considéré **à l'heure** s'il arrive moins de 15 minutes après l'horaire
prévu : c'est la définition utilisée par le *Bureau of Transportation Statistics* américain (BTS), qui compte
en outre les vols annulés et déroutés comme non ponctuels [BTS]. Le seuil de 15 minutes est un usage
du secteur plutôt qu'une norme formelle de l'OACI [OAG].

Les retards ont un coût économique important : la FAA et le consortium NEXTOR ont estimé le coût annuel
des retards aux États-Unis à environ 33 milliards de dollars en 2019 (coûts directs pour les compagnies et
les passagers, demande perdue et coûts indirects) [A4A]. En Europe, EUROCONTROL rapporte un retard moyen
toutes causes de 17,5 minutes par vol en 2024 [CODA]. En Tunisie, la ponctualité de Tunisair fait l'objet
d'un suivi public régulier ; en 2016, le ministère du Transport a créé une commission de suivi quotidien des
retards de la compagnie [Webdo].

### 1.2 Problème métier
Les passagers, compagnies et aéroports subissent les retards **sans pouvoir les anticiper** de manière
quantifiée. SmartDelay vise à estimer, **une heure avant le départ programmé**, le risque qu'un vol arrive
avec au moins 15 minutes de retard.

### 1.3 Conséquences et utilisateurs
| Acteur | Conséquences d'un retard | Usage d'une prédiction |
|---|---|---|
| Passagers | correspondances manquées, temps perdu, frais | anticiper, prévenir, réorganiser |
| Compagnies | coûts d'équipage, carburant, indemnisation (ex. règlement UE 261/2004), réputation | allocation des avions et équipages, communication |
| Aéroports | congestion des portes et des pistes | planification des ressources au sol |

### 1.4 Pourquoi l'aviation ?
Le transport aérien offre : (i) des données réelles **au niveau
de l'événement** en grand volume, publiées par des autorités (BTS) ; (ii) une **cible binaire naturelle** et
normalisée (seuil de 15 minutes) ; (iii) une dimension **tunisienne** documentée (données Tunisair). Le sujet
« films » repose sur des données de popularité plus subjectives, et le sujet « appartements du Grand Tunis »
manque de jeux de données ouverts volumineux et traçables.

### 1.5 Intérêt d'étudier la Tunisie **et** l'international
Les données tunisiennes donnent la pertinence locale ; les données internationales (BTS, via New York)
fournissent une référence officielle, mieux documentée, où le **retard à l'arrivée est mesuré explicitement**.
Comparer les deux permet de vérifier si les conclusions sont propres au réseau Tunisair.

### 1.6 Questions de recherche
1. Quelles informations disponibles **avant le départ** (date, heure, route, compagnie, avion, météo prévue)
   sont associées au risque de retard ?
2. La part de vols en retard varie-t-elle selon la saison, l'heure, l'aéroport et la route ?
3. Les profils de retard de Tunisair sont-ils comparables à ceux d'un grand système international ?
4. Les données disponibles permettent-elles de construire une cible « retard à l'arrivée ≥ 15 min » fiable ?

### 1.7 Cible proposée et moment de prédiction
* **Classe 0 :** retard à l'arrivée < 15 minutes (avances incluses). **Classe 1 :** retard à l'arrivée ≥ 15 minutes.
* **Moment de prédiction :** H-1 (une heure avant le départ programmé). Toute variable connue seulement après
  ce moment (heure réelle de départ, retard au départ, temps de vol...) est **interdite comme prédicteur**.
* Les notebooks 02 et 03 vérifient, jeu par jeu, si cette cible est réellement disponible.

### 1.8 Périmètre et limites
Ce dépôt couvre la collecte, la compréhension et l'audit des données **sans nettoyage**, sans
ingénierie de variables finale et sans modèle : les données brutes restent intactes."""),
("md", """## 2. La méthodologie CRISP-DM appliquée à SmartDelay

CRISP-DM (*Cross-Industry Standard Process for Data Mining*) découpe un projet en six phases itératives
[Chapman 2000 ; Wirth & Hipp 2000].

| Phase CRISP-DM | Contenu dans SmartDelay | Statut |
|---|---|---|
| 1. Business Understanding | problème, objectifs, cible, moment de prédiction | ce dépôt |
| 2. Data Understanding | collecte, description, exploration initiale, audit qualité | ce dépôt |
| 3. Data Preparation | nettoyage, intégration (météo, aéroports), ingénierie de variables | étape suivante |
| 4. Modeling / 5. Evaluation | modèles de prédiction de la classe, choix justifié | étape suivante |
| 6. Deployment | application de prédiction | étape suivante |"""),
("md", """## 3. Inventaire des sources

**Ce que nous faisons.** Le script `scripts/download_data.py` acquiert chaque source déclarée dans
`config/sources.yaml` et écrit le **manifeste d'acquisition** (une ligne par fichier, avec URL, horodatage,
taille, SHA-256, licence et droit de redistribution).

**Pourquoi.** Chaque chiffre doit pouvoir être relié à un fichier dont on connaît l'origine exacte."""),
("code", """import yaml
sources = pd.DataFrame(yaml.safe_load(open(ROOT / "config/sources.yaml", encoding="utf-8"))["sources"])
display(sources[["id", "group", "provider", "method", "licence", "redistribution", "coverage"]])"""),
("md", """## 4. Processus d'acquisition et vérification de l'intégrité

**Comment fonctionne le code.** `src/acquisition.py` fournit :
* `download_file` : téléchargement en flux par blocs de 1 Mo, écriture dans un fichier `.part` puis
  renommage atomique, retries bornés avec back-off exponentiel, **aucun nouvel essai** sur un refus définitif
  (403, 404…), contrôle de complétude via `Content-Length` (sauf contenu compressé) ;
* `validate_file` / `detect_format` : détection du format réel par les octets (une page HTML d'erreur
  enregistrée en `.csv` est rejetée) ;
* `safe_extract_zip` : extraction refusant les chemins absolus, `..` et les liens symboliques ;
* `sha256_file`, `write_manifest`, `verify_manifest`.

Nous recalculons ci-dessous toutes les empreintes SHA-256 du manifeste pour vérifier qu'aucun fichier brut n'a
été modifié depuis l'acquisition."""),
("code", """from src.acquisition import verify_manifest
manifest = pd.read_csv(ROOT / "data/manifests/acquisition_manifest.csv")
display(manifest["status"].value_counts().rename("fichiers").to_frame())
ok = manifest[manifest["status"].isin(["downloaded", "cached", "imported", "derived"])]
display(ok[["dataset_id", "file_path", "file_size_bytes", "sha256", "original_or_transformed", "redistribution_permitted"]]
        .assign(sha256=lambda d: d["sha256"].str[:16] + "…"))
problems = verify_manifest(ROOT / "data/manifests/acquisition_manifest.csv")
md(f"**Contrôle d'intégrité :** {len(ok)} fichiers vérifiés, {len(problems)} anomalie(s)." +
   (" Tous les fichiers bruts sont identiques à leur état d'acquisition." if not problems else f" {problems}"))"""),
("md", """## 5. Sélection des sources et justification

| Rôle | Source retenue | Justification |
|---|---|---|
| Jeu tunisien principal | **Tunisair — Zindi** (Train + Test) | source tunisienne au niveau vol ; provenance vérifiée par SHA-256 |
| Jeu international principal | **nycflights23** (BTS 2023) | données officielles BTS, récentes, retard à l'arrivée explicite, licence CC0 |
| Jeu international secondaire | **nycflights13** (BTS 2013) | référence pédagogique, recoupée avec le paquet PyPI ; même schéma que 2023 |
| Complémentaires | OurAirports, OpenFlights, météo horaire NYC (incluse dans nycflights13/23) | jointures géographiques et météo ultérieures |
| Exclues | EUROCONTROL / OpenSky | agrégats ou trajectoires sans horaires programmés : pas de retard calculable |

Les jeux tunisiens et internationaux sont **traités séparément** : définitions, périodes et réseaux diffèrent."""),
("md", """## 6. Chargement et inspection initiale

**Ce que nous faisons.** Nous chargeons les fichiers consolidés (`data/consolidated/*.parquet`) produits par
`scripts/consolidate_data.py`, puis nous vérifions que chaque jeu consolidé contient exactement la somme des
lignes de ses fichiers sources. Les données Tunisair sont conservées **en texte brut** (aucune conversion de
type) afin de préserver les valeurs telles que livrées (par exemple les espaces finaux de `FLTID`)."""),
("code", """report = pd.read_csv(ROOT / "data/consolidated/consolidation_report.csv")
contrib = pd.read_csv(ROOT / "data/consolidated/consolidation_contributions.csv")
display(report); display(contrib[["dataset", "source_file", "rows", "columns", "schema_hash"]])"""),
("code", """from src.datasets import load
raw = {k: load(k, add_exploratory=False) for k in ["tunisair", "nyc13", "nyc23"]}
for k, d in raw.items():
    md(f"### `{k}` — {fmt(d.shape[0])} lignes × {d.shape[1]} colonnes (dont 2 colonnes de traçabilité)")
    display(d.head(3))"""),
("code", """import hashlib
from src.acquisition import sha256_file
inv_rows = []
for r in ok.itertuples():
    p = ROOT / r.file_path
    n_rows = n_cols = None
    if p.suffix == ".csv":
        head = pd.read_csv(p, nrows=0)
        n_cols = head.shape[1]
        n_rows = sum(len(c) for c in pd.read_csv(p, usecols=[0], chunksize=500_000, dtype=str))
    inv_rows.append({"dataset_id": r.dataset_id, "file": r.file_path, "status": r.status, "rows": n_rows,
                     "columns": n_cols, "size_mb": round(r.file_size_bytes / 1e6, 3), "sha256": r.sha256,
                     "original_or_transformed": r.original_or_transformed,
                     "redistribution": r.redistribution_permitted})
inventory = pd.DataFrame(inv_rows)
inventory.to_csv(RES / "dataset_inventory.csv", index=False)
display(inventory.drop(columns="sha256"))
md(f"Inventaire écrit dans `results/dataset_inventory.csv` ({len(inventory)} fichiers).")"""),
("md", """## 7. Conclusions du notebook 1 et apport pour la suite

* Les sources ont été acquises avec provenance, empreinte SHA-256 et licence.
* La **redistribution** des données Zindi est interdite par les règles du concours : elles ne sont pas
  versionnées dans ce dépôt (voir `data/raw/tunisia/README.md`).
* La consolidation conserve **toutes** les lignes (contrôle automatique somme des entrées = sortie).

**Pour la suite :** utiliser exclusivement les fichiers de `data/consolidated/` (colonnes `source_file`
et `source_row` pour remonter à la ligne d'origine) ; ne jamais modifier `data/raw/`.

**Références :** [BTS] bts.gov, *Flight Operations Arriving On Time* ; [OAG] OAG, *Defining Late* ;
[A4A] Airlines for America, *U.S. Passenger Carrier Delay Costs* (estimation FAA/NEXTOR 2019) ;
[CODA] EUROCONTROL, *CODA Digest Annual 2024* ; [Webdo] webdo.tn, 20/09/2016 ; Chapman et al. (2000),
*CRISP-DM 1.0* ; Wirth & Hipp (2000). Liste complète dans le rapport PDF."""),
]

# =============================================================== NOTEBOOK 2
NB2 = [
("md", """# SmartDelay — Notebook 2 : compréhension des données (*Data Understanding*)

**Objectif.** Décrire précisément chaque jeu de vols acquis : dimensions, schéma, granularité, couverture
temporelle et géographique, statistiques descriptives, premières visualisations et comparaison
Tunisie / international.

**Remarque méthodologique.** Les colonnes préfixées `x_` sont des **variables exploratoires temporaires**
calculées en mémoire (dates parsées, durée programmée, route…) par `src/datasets.py`. Elles ne sont jamais
écrites dans les données ; elles servent uniquement à comprendre les données."""),
("code", SETUP),
("code", """from src.datasets import load, SPECS, TN_AIRPORTS
from src import profiling as P, eda_figures as F
dfs = {k: load(k) for k in ["tunisair", "nyc13", "nyc23"]}
md("Jeux chargés : " + ", ".join(f"`{k}` ({fmt(len(d))} lignes)" for k, d in dfs.items()))"""),
("md", """## 1. Dimensions et vue d'ensemble

**Comment.** `profiling.overview` calcule pour chaque jeu le nombre de lignes et de colonnes d'origine, les
dates extrêmes, et les nombres distincts de vols, aéroports, compagnies, routes et avions."""),
("code", """orig = {"tunisair": [ROOT/"data/raw/tunisia/zindi/Train.csv", ROOT/"data/raw/tunisia/zindi/Test.csv"],
        "nyc13": [ROOT/"data/raw/international/nycflights13/flights.csv"],
        "nyc23": [ROOT/"data/raw/international/nycflights23/flights.rda"]}
overview = pd.DataFrame([P.overview(dfs[k], SPECS[k], orig[k]) for k in dfs])
overview.to_csv(RES / "dataset_overview.csv", index=False)
display(overview.set_index("dataset").T)"""),
("code", """o = overview.set_index("dataset")
md(f'''**Interprétation.** Tunisair compte {fmt(o.loc['tunisair','rows'])} lignes sur {o.loc['tunisair','distinct_days']} jours
({o.loc['tunisair','first_date']} → {o.loc['tunisair','last_date']}), {o.loc['tunisair','distinct_origins']} aéroports de départ,
{o.loc['tunisair','distinct_routes']} routes et {o.loc['tunisair','distinct_aircraft']} codes avion. Les jeux NYC sont plus volumineux
({fmt(o.loc['nyc13','rows'])} et {fmt(o.loc['nyc23','rows'])} lignes) mais ne comptent que {o.loc['nyc23','distinct_origins']} aéroports
de départ (New York), par construction. Le fichier Tunisair ne contient que **{o.loc['tunisair','original_columns']} colonnes**
d'origine (hors colonne technique `split`) : les colonnes ATD, ATA, ETD, ETA, DELAY1-4 et DUR1-4 décrites sur la page Zindi
**ne sont pas présentes** dans les fichiers distribués.''')"""),
("md", """## 2. Exploration du schéma"""),
("code", """schema = pd.concat([P.schema_table(dfs[k], SPECS[k]) for k in dfs], ignore_index=True)
schema.to_csv(RES / "schema.csv", index=False)
display(schema)
zindi_doc = ["DATOP","FLTID","DEPSTN","ARRSTN","STD","STA","STATUS","ETD","ETA","ATD","ATA",
             "DELAY1","DELAY2","DELAY3","DELAY4","DUR1","DUR2","DUR3","DUR4","AC"]
present = [c for c in zindi_doc if c in dfs["tunisair"].columns]
absent = [c for c in zindi_doc if c not in dfs["tunisair"].columns]
md(f"**Variables documentées par Zindi présentes :** {', '.join(present)}.  \\n**Absentes des fichiers :** {', '.join(absent)}. "
   "La colonne `target` est présente mais n'est **pas** décrite dans la liste des variables Zindi.")"""),
("md", """## 3. Granularité : que représente une ligne ?

**Pourquoi.** Avant toute statistique, il faut savoir si une ligne est un vol, un segment, un événement de
retard ou un agrégat. Nous **vérifions** au lieu de supposer : (i) une seule valeur de retard par ligne,
(ii) unicité d'une clé naturelle de vol (date + numéro de vol + origine + destination + heure programmée),
(iii) absence de colonnes d'agrégation (comptes, moyennes)."""),
("code", """gran = []
keys = {"tunisair": ["DATOP","FLTID","DEPSTN","ARRSTN","STD"],
        "nyc13": ["year","month","day","carrier","flight","origin","sched_dep_time"],
        "nyc23": ["year","month","day","carrier","flight","origin","sched_dep_time"]}
for k, d in dfs.items():
    dup = d.duplicated(keys[k], keep=False)
    legs = d.groupby(keys[k][:2] if k == "tunisair" else ["year","month","day","carrier","flight"]).size()
    gran.append({"dataset": k, "natural_key": "+".join(keys[k]), "rows": len(d),
                 "rows_sharing_key": int(dup.sum()), "pct_unique_key": round(100*(1-dup.mean()), 3),
                 "multi_leg_flight_numbers_same_day_pct": round(100*(legs > 1).mean(), 2)})
gran = pd.DataFrame(gran); gran.to_csv(RES / "granularity.csv", index=False); display(gran)
g = gran.set_index("dataset")
md(f'''**Conclusion vérifiée.** Dans les jeux NYC, {g.loc['nyc23','pct_unique_key']} % des lignes ont une clé unique :
**une ligne = un segment de vol programmé** (départ de New York), y compris les vols annulés. Pour Tunisair,
{g.loc['tunisair','pct_unique_key']} % des lignes sont uniques sur la clé naturelle : une ligne correspond
également à **un segment de vol programmé** (une seule date, un trajet, un retard). Les
{fmt(g.loc['tunisair','rows_sharing_key'])} lignes qui partagent une clé sont analysées dans le notebook 03. Un même numéro de vol peut
couvrir plusieurs segments le même jour ({g.loc['tunisair','multi_leg_flight_numbers_same_day_pct']} % des couples date-numéro Tunisair).
Ce ne sont **ni des événements de retard** (une ligne par cause), **ni des agrégats**.''')"""),
("md", """## 4. Statistiques numériques et catégorielles"""),
("code", """num = pd.concat([P.numeric_summary(dfs[k], SPECS[k]) for k in dfs], ignore_index=True)
cat = pd.concat([P.categorical_summary(dfs[k], SPECS[k]) for k in dfs], ignore_index=True)
desc = pd.concat([num.assign(kind="numerique"), cat.assign(kind="categorielle")], ignore_index=True)
desc.to_csv(RES / "descriptive_statistics.csv", index=False)
cat.to_csv(RES / "categorical_summary.csv", index=False)
display(num.round(2)); display(cat)"""),
("code", """t = num.set_index(["dataset","variable"])
md(f'''**Interprétation.** Le `target` Tunisair a une médiane de {t.loc[('tunisair','x_target_min'),'median']:.0f} min et une moyenne de
{t.loc[('tunisair','x_target_min'),'mean']:.1f} min (asymétrie {t.loc[('tunisair','x_target_min'),'skewness']:.1f}), avec un minimum de
{t.loc[('tunisair','x_target_min'),'min']:.0f} : aucune avance n'est enregistrée. Le retard à l'arrivée NYC 2023 a une médiane de
{t.loc[('nyc23','arr_delay'),'median']:.0f} min (la majorité des vols arrivent en avance) et un 99ᵉ centile de
{t.loc[('nyc23','arr_delay'),'p99']:.0f} min. La durée programmée Tunisair atteint {fmt(t.loc[('tunisair','x_sched_duration_min'),'max'])} min :
valeur impossible, traitée dans l'audit.''')"""),
("md", """## 5. Couverture temporelle et géographique"""),
("code", """cov = pd.DataFrame([{"dataset": k, **P.date_coverage(d["x_date"])} for k, d in dfs.items()])
cov.to_csv(RES / "temporal_coverage.csv", index=False); display(cov)
tn = dfs["tunisair"]
miss_days = cov.set_index('dataset')['missing_days']
cov_txt = ("Aucun jour sans vol dans l'intervalle couvert par chacun des trois jeux (Tunisair : Train + Test réunis)."
           if miss_days.sum() == 0 else "Jours sans vol dans l'intervalle : " + ", ".join(f"{k} = {v}" for k, v in miss_days.items()) + ".")
md(f'''{cov_txt} Côté géographie, {fmt(int(tn['x_domestic'].sum()))} lignes Tunisair
({100*tn['x_domestic'].mean():.1f} %) relient deux aéroports tunisiens ({', '.join(sorted(TN_AIRPORTS))} selon OurAirports) ; les autres
concernent des liaisons internationales (Europe, Afrique, Moyen-Orient).''')"""),
("md", """## 6. Visualisations initiales

Chaque figure est produite par une fonction de `src/eda_figures.py`, exportée en PNG (200 dpi) et SVG, et
enregistrée dans `results/figure_registry.csv`. Les couleurs identifient **le jeu de données** et restent
identiques dans toutes les figures (bleu : Tunisair ; orange : NYC 2013 ; vert : NYC 2023). Le texte
d'interprétation est calculé à partir des données."""),
("code", "show_fig(F.fig_dataset_sizes(dfs))"),
("code", "show_fig(F.fig_flights_per_year(dfs))"),
("code", "show_fig(F.fig_flights_per_month(dfs))"),
("code", "show_fig(F.fig_airlines(dfs))"),
("code", "show_fig(F.fig_origins(dfs))"),
("code", "show_fig(F.fig_destinations(dfs))"),
("code", "show_fig(F.fig_routes(dfs))"),
("md", """### Distributions des retards
Les jeux NYC fournissent `arr_delay` (retard à l'arrivée) et `dep_delay` (retard au départ). Tunisair fournit
`target`, dont la nature n'est **pas documentée** : il est présenté séparément pour ne pas suggérer une
équivalence."""),
("code", "show_fig(F.fig_arrival_delay(dfs))"),
("code", "show_fig(F.fig_tunisair_target(dfs['tunisair']))"),
("code", "show_fig(F.fig_departure_delay(dfs))"),
("code", "show_fig(F.fig_status(dfs))"),
("code", "show_fig(F.fig_cancel_divert(dfs))"),
("code", "show_fig(F.fig_geography(dfs))"),
("md", """## 7. Comparaison Tunisie / international"""),
("code", """row, comp = F.fig_comparison(dfs)
comp.to_csv(RES / "tunisia_vs_international.csv", index=False)
display(comp); show_fig(row)"""),
("md", """## 8. Rôle des variables : avant / après la prédiction, cible, sens incertain

**Pourquoi.** Un modèle évalué avec des variables connues seulement après le vol paraît excellent mais est
inutilisable. Le tableau ci-dessous (tiré du dictionnaire de données) classe chaque variable d'origine."""),
("code", """from src.dictionary import build_dictionary
dico = build_dictionary(dfs)
roles = dico[["source_dataset","original_column","available_before_prediction","potential_feature","is_target",
              "leakage_risk","definition_verified"]]
roles.to_csv(RES / "variable_roles.csv", index=False)
display(roles)
post = roles[roles["available_before_prediction"] == "non"]
md(f"**Variables connues seulement après le moment H-1 ({len(post)}) :** " +
   ", ".join(f"`{r.source_dataset}.{r.original_column}`" for r in post.itertuples()) +
   ".  \\n**Définitions non vérifiées :** " +
   ", ".join(f"`{r.source_dataset}.{r.original_column}`" for r in roles[roles['definition_verified'] != 'oui'].itertuples()) + ".")"""),
("md", """## 9. Conclusions du notebook 2

* **Granularité vérifiée :** une ligne = un segment de vol programmé dans les trois jeux.
* **Tunisair :** 10 colonnes seulement ; ni heure réelle, ni retard au départ distinct, ni cause de retard.
  Le `target` est un retard en minutes **non négatif** et de nature non précisée.
* **NYC (BTS) :** schéma riche, retard à l'arrivée explicite ; annulations et déroutements identifiables.
* **Comparaison :** utile à titre indicatif seulement (périodes, réseaux et définitions différents).

**Pour la suite :** les statistiques de référence sont dans `results/` ; toute transformation devra
pouvoir être comparée à ces valeurs (nombre de lignes, manquants, distributions)."""),
]

# =============================================================== NOTEBOOK 3
NB3 = [
("md", """# SmartDelay — Notebook 3 : audit de qualité des données

**Objectif.** Mesurer les problèmes de qualité **sans rien corriger** : valeurs manquantes, doublons, valeurs
invalides ou suspectes, incohérences, adéquation de la cible, risques de fuite. Chaque problème est
quantifié et accompagné d'une recommandation argumentée pour la phase de nettoyage.

**Principe.** Les fonctions de `src/quality_audit.py` reçoivent les données en lecture seule. À la fin du
notebook, nous recalculons les empreintes SHA-256 des fichiers bruts pour **prouver** qu'ils n'ont pas été
modifiés."""),
("code", SETUP),
("code", """from src.datasets import load, SPECS
from src import quality_audit as Q, eda_figures as F
dfs = {k: load(k) for k in ["tunisair", "nyc13", "nyc23"]}
EXCL = ["source_file", "source_row", "rownames"]"""),
("md", """## 1. Valeurs manquantes

**Comment.** Pour chaque colonne, nous comptons séparément : valeurs nulles, chaînes vides, chaînes
composées uniquement d'espaces et marqueurs de remplacement (`NA`, `NULL`, `?`, `-`, `nan`…). Les données
Tunisair étant conservées en texte brut, une valeur vide y serait visible comme chaîne vide."""),
("code", """missing = pd.concat([Q.missing_table(dfs[k], k, EXCL) for k in dfs], ignore_index=True)
missing.to_csv(RES / "missing_values.csv", index=False)
display(missing[missing["missing_total"] > 0])
md(f"Colonnes sans aucune valeur manquante : {(missing['missing_total'] == 0).sum()} sur {len(missing)}.")"""),
("code", "show_fig(F.fig_missing_pct(missing))"),
("md", """### Manquants par mois et lien avec les annulations
**Pourquoi.** Un manquant *structurel* (le vol n'a pas eu lieu) ne se traite pas comme un manquant
*inattendu* (erreur de saisie). Nous croisons les manquants avec le statut déduit."""),
("code", """mm = pd.concat([Q.missing_by_month(dfs[k], k, "x_date", ["dep_time","dep_delay","arr_time","arr_delay","air_time","tailnum"])
                for k in ["nyc13","nyc23"]] +
               [Q.missing_by_month(dfs["tunisair"].assign(target=dfs["tunisair"]["x_target_min"]), "tunisair", "x_date", ["target"])],
               ignore_index=True)
tm = mm[(mm["dataset"] == "tunisair") & (mm["missing_pct"] > 0)]
md("**Tunisair — `target` manquant par mois :** " + ", ".join(f"{r.month} ({r.missing_pct:.0f} %)" for r in tm.itertuples()) +
   " ; 0 % pour tous les autres mois. Les manquants se concentrent sur les trois mois retirés pour le fichier Test "
   "(les quelques jours restants de ces mois figurent dans Train) : manquant **structurel**.")
mm.to_csv(RES / "missing_by_month.csv", index=False)
for k in ["nyc13","nyc23"]:
    d = dfs[k]
    ct = d[["dep_time","arr_time","arr_delay","air_time","tailnum"]].isna().groupby(d["x_status"]).sum()
    md(f"**{k} — valeurs manquantes par statut déduit**"); display(ct)
d = dfs["nyc23"]; canc = d["x_status"].str.startswith("annulé")
md(f"Dans NYC 2023, {100*d.loc[canc,'arr_delay'].isna().mean():.0f} % des vols annulés n'ont pas d'arr_delay (attendu) et "
   f"{100*d.loc[canc,'tailnum'].isna().mean():.1f} % n'ont pas d'immatriculation, contre {100*d.loc[~canc,'tailnum'].isna().mean():.2f} % "
   "des vols non annulés : les manquants sont **majoritairement structurels**.")"""),
("code", "show_fig(F.fig_missing_pattern(dfs))"),
("md", """## 2. Doublons

**Comment.** (i) doublons exacts sur toutes les colonnes de contenu (hors identifiants techniques `ID`,
`rownames`, `source_*`) ; (ii) clés candidates de vol ; (iii) pour chaque groupe partageant une clé, nous
vérifions si les autres colonnes (statut, avion, retard) **diffèrent** — ce qui signale un conflit plutôt
qu'une simple répétition. Un numéro de vol répété n'est **pas** automatiquement un doublon."""),
("code", """t_cmp = ["STATUS","AC","target","STA","split"]
dups = pd.concat([
    Q.duplicate_summary(dfs["tunisair"], "tunisair", ["ID","source_file","source_row","split"],
        {"date+vol+route+STD": ["DATOP","FLTID","DEPSTN","ARRSTN","STD"], "date+vol": ["DATOP","FLTID"]}, t_cmp),
    *[Q.duplicate_summary(dfs[k], k, EXCL, {"date+compagnie+vol+origine+heure": ["year","month","day","carrier","flight","origin","sched_dep_time"],
                                            "date+compagnie+vol": ["year","month","day","carrier","flight"]},
                          ["dest","dep_time","arr_delay","tailnum"]) for k in ["nyc13","nyc23"]]], ignore_index=True)
dups.to_csv(RES / "duplicates.csv", index=False); display(dups)"""),
("code", """t = dfs["tunisair"]; k = ["DATOP","FLTID","DEPSTN","ARRSTN","STD"]
grp = t[t.duplicated(k, keep=False)].sort_values(k)
diff_cols = grp.groupby(k)[["STATUS","AC","target","STA"]].nunique(dropna=False).gt(1).sum()
md("**Exemples réels de groupes Tunisair partageant la clé date+vol+route+STD :**")
display(grp[["ID","DATOP","FLTID","DEPSTN","ARRSTN","STD","STA","STATUS","AC","target","split"]].head(8))
md("Nombre de groupes où chaque colonne diffère : " + ", ".join(f"{c} = {v}" for c, v in diff_cols.items()) +
   ". Ces lignes ne sont donc pas des copies : il s'agit le plus souvent d'**enregistrements multiples d'un même vol** "
   "(changement d'avion, re-programmation) qu'il faut arbitrer, pas supprimer aveuglément.")"""),
("md", """**Doublons entre sources.** (a) Une seule copie des fichiers Zindi est utilisée. (b) nycflights13 et nycflights23 couvrent des années différentes :
aucun recouvrement possible. (c) nycflights13/23 sont des **sous-ensembles** des données BTS : s'ils étaient
combinés plus tard avec des fichiers BTS complets de 2013 ou 2023, les vols au départ de New York seraient en
double — à ne jamais additionner comme observations indépendantes."""),
("md", """## 3. Valeurs invalides, suspectes et incohérences

**Comment.** `audit_tunisair` et `audit_nyc` appliquent des règles explicites (durées impossibles, départ =
arrivée, codes aéroport, statuts, retards extrêmes, conventions horaires, cohérence des retards…). Chaque
règle produit le nombre et le pourcentage d'enregistrements touchés, une sévérité, des exemples réels et une
recommandation. Les valeurs extrêmes ne sont **pas** considérées comme des erreurs par défaut."""),
("code", """issues = Q.issues_frame(Q.audit_tunisair(dfs["tunisair"]) + Q.audit_nyc(dfs["nyc13"], "nyc13") + Q.audit_nyc(dfs["nyc23"], "nyc23"))
issues.to_csv(RES / "anomalies.csv", index=False)
display(issues[["issue_id","dataset","column","category","n_affected","pct_affected","severity"]])
md(f"**{len(issues)} constats mesurés** : " + ", ".join(f"{v} {k}" for k, v in issues['severity'].value_counts(sort=False).items() if v) + ".")"""),
("code", """for r in issues[issues["severity"].isin(["Critique","Élevée"])].itertuples():
    md(f"**{r.issue_id} [{r.severity}] {r.dataset}.{r.column} — {r.category}** : {r.description} "
       f"({fmt(r.n_affected)} lignes, {r.pct_affected:.2f} %).  \\n*Exemples :* `{r.examples[:300]}`  \\n"
       f"*Recommandation :* {r.recommendation} — *Justification :* {r.rationale}")"""),
("md", """### 3.1 Contrôles de cohérence détaillés"""),
("code", """t = dfs["tunisair"]
md(f"- DATOP = date de STD pour {100*(t['DATOP'] == t['STD'].str[:10]).mean():.2f} % des lignes Tunisair.")
md(f"- Statut × présence d'un retard > 0 (Train) :")
tr = t[t["split"] == "train"]
display(pd.crosstab(tr["STATUS"], np.where(tr["x_target_min"] > 0, "target > 0", "target = 0"), margins=True))
long = t[t["x_sched_duration_min"] > 1440]
md(f"- Exemples de durées programmées > 24 h ({len(long)} lignes) : l'écart provient de la date de STA, pas de l'heure.")
display(long[["ID","DATOP","FLTID","DEPSTN","ARRSTN","STD","STA","x_sched_duration_min"]].head(5))
same = t[t["DEPSTN"] == t["ARRSTN"]]
md("- Préfixes FLTID des lignes départ = arrivée : " + ", ".join(f"{k} ({v})" for k, v in same["x_airline_prefix"].value_counts().head(8).items()))"""),
("code", """from src.datasets import hhmm_to_minutes
rows = []
for k in ["nyc13","nyc23"]:
    d = dfs[k]
    dc = (hhmm_to_minutes(d["dep_time"]) - hhmm_to_minutes(d["sched_dep_time"]) - d["dep_delay"]) % 1440 == 0
    ac = (hhmm_to_minutes(d["arr_time"]) - hhmm_to_minutes(d["sched_arr_time"]) - d["arr_delay"]) % 1440 == 0
    rows.append({"dataset": k, "dep_delay_coherent_pct": round(100*dc[d["dep_delay"].notna()].mean(), 4),
                 "arr_delay_coherent_pct": round(100*ac[d["arr_delay"].notna() & d["arr_time"].notna()].mean(), 4),
                 "time_hour_example": d["time_hour"].iloc[0], "sched_dep_time_example": d["sched_dep_time"].iloc[0]})
consistency = pd.DataFrame(rows); consistency.to_csv(RES / "consistency_checks.csv", index=False); display(consistency)
md("**Conventions horaires.** Les retards BTS sont cohérents avec les heures locales (modulo 24 h) : `dep_time`, `arr_time` "
   "et les heures programmées sont donc des **heures locales** de chaque aéroport (la documentation de nycflights23 évoque UTC ; "
   "la mesure montre le contraire). `time_hour` est représenté en UTC (suffixe Z) dans la copie 2013 et en heure locale naïve dans "
   "la conversion 2023 : il faut le reconstruire. Pour Tunisair, le fuseau de STD/STA n'est pas documenté. **Ne jamais soustraire "
   "directement des heures locales de deux aéroports de fuseaux différents.** Les distances BTS sont en miles.")"""),
("code", "show_fig(F.fig_delay_boxplots(dfs))"),
("md", """## 4. Adéquation de la cible et distribution des classes"""),
("code", """row, classes = F.fig_class_distribution(dfs)
classes.to_csv(RES / "class_distribution.csv", index=False); display(classes); show_fig(row)"""),
("code", """c = classes.set_index("definition")
suit = pd.DataFrame([
  {"dataset": "tunisair", "cible_retard_arrivee_disponible": "non vérifiable (target de nature non documentée)",
   "cible_derivable": "oui, sous hypothèse (target >= 15 sur STATUS = ATA)", "taille_suffisante": "oui",
   "variables_avant_depart": "date, heure programmée, route, numéro de vol, code avion",
   "desequilibre_classe_1_pct": c.iloc[1]["class_1_pct"],
   "biais_selection": "Test = 3 mois retirés ; activités non commerciales mêlées ; zéros structurels SCH/DEL",
   "risque_fuite": "STATUS (connu après le vol)"},
  {"dataset": "nyc13", "cible_retard_arrivee_disponible": "oui (arr_delay, BTS)", "cible_derivable": "oui (arr_delay >= 15)",
   "taille_suffisante": "oui", "variables_avant_depart": "date, heure programmée, compagnie, vol, origine, destination, distance, avion",
   "desequilibre_classe_1_pct": c.iloc[3]["class_1_pct"], "biais_selection": "départs de New York uniquement, 2013",
   "risque_fuite": "dep_time, dep_delay, arr_time, air_time"},
  {"dataset": "nyc23", "cible_retard_arrivee_disponible": "oui (arr_delay, BTS)", "cible_derivable": "oui (arr_delay >= 15)",
   "taille_suffisante": "oui", "variables_avant_depart": "idem nyc13",
   "desequilibre_classe_1_pct": c.iloc[4]["class_1_pct"], "biais_selection": "départs de New York uniquement, 2023",
   "risque_fuite": "dep_time, dep_delay, arr_time, air_time"}])
suit.to_csv(RES / "target_suitability.csv", index=False); display(suit)"""),
("md", """**Analyse.** Le BTS définit le retard à l'arrivée et la ponctualité (< 15 min) de façon officielle :
les jeux NYC supportent directement la cible proposée. Pour Tunisair, la cible ne peut être construite que
sous une **hypothèse explicite** (le `target` mesure un retard opérationnel en minutes, tronqué à 0) ; la
proportion de classe 1 passe de près de la moitié à plus de la moitié selon que les lignes SCH/DEL sont
conservées ou non : **le choix du filtre change la cible**. Nous recommandons de nommer la cible tunisienne
`is_delayed_15_unspecified` tant que sa nature n'est pas confirmée."""),
("md", """## 5. Risques de fuite de données (moment de prédiction H-1)"""),
("code", """leak = pd.DataFrame([
 ("tunisair","STATUS","statut final du vol, connu après l'opération","exclure des prédicteurs"),
 ("tunisair","target","cible elle-même","jamais en entrée"),
 ("tunisair","AC","l'avion affecté peut changer le jour même","utiliser l'avion programmé si disponible ; sinon tester avec/sans"),
 ("nyc13/23","dep_time, dep_delay","connus au départ réel (après H-1)","exclure"),
 ("nyc13/23","arr_time, arr_delay, air_time","connus à l'arrivée","exclure (arr_delay = cible)"),
 ("nyc13/23","tailnum","affectation pouvant changer","prudence"),
 ("tous","statistiques agrégées calculées sur toute la période","incluent le futur","calculer uniquement sur le passé (fenêtres glissantes)"),
], columns=["dataset","variables","raison","traitement"])
leak.to_csv(RES / "leakage_risks.csv", index=False); display(leak)"""),
("md", """## 6. Comparaison détaillée des sources"""),
("code", """ov = pd.read_csv(RES / "dataset_overview.csv").set_index("dataset")
import yaml
reg = pd.DataFrame(yaml.safe_load(open(ROOT / "config/sources.yaml", encoding="utf-8"))["sources"]).set_index("id")
def miss_rate(k): m = missing[missing["dataset"] == k]; return round(100 * m["missing_total"].sum() / (m["rows"].iloc[0] * len(m)), 3)
def dup_rate(k): d = dups[(dups["dataset"] == k) & dups["check"].str.startswith("clé")].iloc[0]; return d["pct_rows"]
comparison = pd.DataFrame({
 "tunisair_zindi": {"fournisseur": "Zindi / Tunisair", "credibilite": "moyenne (concours ; documentation partielle)",
   "lignes": ov.loc["tunisair","rows"], "periode": f"{ov.loc['tunisair','first_date']} → {ov.loc['tunisair','last_date']}",
   "geographie": "réseau Tunisair (Tunisie, Europe, Afrique, Moyen-Orient)", "granularite": "segment de vol programmé",
   "variables": ov.loc["tunisair","original_columns"], "horaires_programmes": "oui", "horaires_reels": "non",
   "retard_arrivee": "non vérifié", "retard_depart": "non", "annulation": "partielle (STATUS non documenté)",
   "causes_retard": "non (DELAY/DUR absents)", "taux_manquant_pct": miss_rate("tunisair"), "taux_doublons_cle_pct": dup_rate("tunisair"),
   "classification": "possible sous hypothèse", "regression": "possible (target en minutes) sous hypothèse",
   "meteo": "possible (coordonnées OurAirports)", "licence": reg.loc["tunisair_zindi","licence"],
   "redistribution": "interdite", "limite_principale": "nature de target inconnue"},
 "nycflights23": {"fournisseur": "BTS via ModernDive (CC0)", "credibilite": "élevée (source officielle BTS)",
   "lignes": ov.loc["nyc23","rows"], "periode": f"{ov.loc['nyc23','first_date']} → {ov.loc['nyc23','last_date']}",
   "geographie": "départs EWR/JFK/LGA vers les États-Unis", "granularite": "segment de vol programmé",
   "variables": ov.loc["nyc23","original_columns"], "horaires_programmes": "oui", "horaires_reels": "oui",
   "retard_arrivee": "oui", "retard_depart": "oui", "annulation": "déduite (dep_time manquant)",
   "causes_retard": "non (colonnes BTS non incluses)", "taux_manquant_pct": miss_rate("nyc23"), "taux_doublons_cle_pct": dup_rate("nyc23"),
   "classification": "oui", "regression": "oui", "meteo": "oui (table weather horaire incluse)",
   "licence": reg.loc["nycflights23","licence"], "redistribution": "autorisée", "limite_principale": "un seul hub (New York), une année"},
 "nycflights13": {"fournisseur": "BTS via tidyverse (CC0)", "credibilite": "élevée (source officielle BTS)",
   "lignes": ov.loc["nyc13","rows"], "periode": f"{ov.loc['nyc13','first_date']} → {ov.loc['nyc13','last_date']}",
   "geographie": "départs EWR/JFK/LGA", "granularite": "segment de vol programmé",
   "variables": ov.loc["nyc13","original_columns"], "horaires_programmes": "oui", "horaires_reels": "oui",
   "retard_arrivee": "oui", "retard_depart": "oui", "annulation": "déduite", "causes_retard": "non",
   "taux_manquant_pct": miss_rate("nyc13"), "taux_doublons_cle_pct": dup_rate("nyc13"), "classification": "oui",
   "regression": "oui", "meteo": "oui (table weather incluse)", "licence": reg.loc["nycflights13","licence"],
   "redistribution": "autorisée", "limite_principale": "ancienne (2013) ; même périmètre que 2023"},
})
comparison.to_csv(RES / "source_comparison.csv"); display(comparison)"""),
("md", """**Recommandations de sélection.**
* **Jeu tunisien principal : Tunisair (Zindi)** — seule source tunisienne au niveau vol, volume suffisant,
  mais cible à documenter comme hypothèse.
* **Jeu international principal : nycflights23** — officiel, récent, cible exacte, licence libre.
* **Secondaire : nycflights13** — validation de stabilité dans le temps (2013 vs 2023, même schéma) ;
  **harmonisable sans risque avec nycflights23** (mêmes définitions BTS), à condition de garder l'année.
* **À traiter séparément :** Tunisair vs NYC (définitions, fuseaux, période, réseau, réglementation différents).
* **Exclus :** EUROCONTROL/OpenSky (pas de retard au niveau vol avec horaires).

Comparer 2016-2018 (Tunisie) à 2013/2023 (États-Unis) mélange des effets de période (crise post-2011 et
difficultés financières de Tunisair, reprise post-Covid aux États-Unis), de réseau (hub unique très chargé vs
réseau en étoile centré sur Tunis) et de réglementation (obligations de déclaration BTS vs absence de
publication officielle équivalente en Tunisie)."""),
("md", """## 7. Synthèse de qualité et intégrité des données brutes"""),
("code", """summary = (issues.groupby(["dataset","severity"], observed=False).size().unstack(fill_value=0)
           .join(pd.Series({k: miss_rate(k) for k in dfs}, name="taux_manquant_pct"))
           .join(pd.Series({k: dup_rate(k) for k in dfs}, name="taux_doublons_cle_pct"))
           .join(pd.Series({k: len(dfs[k]) for k in dfs}, name="lignes")))
summary.to_csv(RES / "quality_summary.csv"); display(summary)
from src.acquisition import verify_manifest
problems = verify_manifest(ROOT / "data/manifests/acquisition_manifest.csv")
md(f"**Intégrité des données brutes après l'audit :** {len(problems)} fichier(s) modifié(s) ou manquant(s). "
   + ("Aucune donnée brute n'a été modifiée." if not problems else str(problems)))"""),
("md", """## 8. Stratégie de nettoyage recommandée

| Problème | Règle proposée | Pourquoi |
|---|---|---|
| Tunisair SCH / DEL (target = 0 systématique) | exclure de la classification, compter les exclusions | zéros non mesurés |
| Départ = arrivée, préfixes WKL/AOG/INT… | exclure des vols commerciaux après vérification | activités non commerciales probables |
| Clés Tunisair partagées | arbitrer (préférer ATA, dernier enregistrement cohérent) ; journaliser | enregistrements multiples d'un même vol |
| STA > 24 h après STD | marquer `sta_suspect` ; ne pas calculer de durée | erreur de date |
| FLTID avec espaces | `strip()` | normalisation d'identifiant |
| NYC annulés / déviés | exclure de la cible binaire ; garder un indicateur | retard non mesurable |
| Valeurs 2400 | convertir en 00:00 du jour suivant | convention BTS |
| Retards extrêmes | conserver | événements réels |
| Codes aéroport historiques (SXF, PBI) | table de correspondance avant jointure | OurAirports = état actuel |
| Variables post-départ | supprimer des prédicteurs | fuite de données |"""),
]


def main():
    NB.mkdir(exist_ok=True)
    for name, cells in [("01_business_and_data_sources.ipynb", NB1), ("02_data_understanding.ipynb", NB2),
                        ("03_data_quality_audit.ipynb", NB3)]:
        nbf.write(nb(cells), NB / name)
        print("écrit", name, len(cells), "cellules")


if __name__ == "__main__":
    main()
