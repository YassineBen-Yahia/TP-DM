#!/usr/bin/env python3
"""Construit et exécute le notebook 05_descriptive_analysis_and_clustering.ipynb.

Le notebook présente l'ensemble de la Phase 3 (analyse descriptive, tests
statistiques, visualisations et clustering des routes) à partir des jeux nettoyés dans
data/processed/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "05_descriptive_analysis_and_clustering.ipynb"
HTML_PATH = ROOT / "exports" / "notebooks_html" / "05_descriptive_analysis_and_clustering.html"


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbformat.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}

    nb.cells = [
        md("""
# 05 — Analyse descriptive, visualisations et clustering (Phase 3)

**Projet SmartDelay** — Analyse approfondie des jeux de données nettoyés (`data/processed/`) :
- **Tunisair (2016–2018)** : vols commerciaux nettoyés (`tunisair_clean.parquet`, cible `is_delayed_15_unspecified` — nature départ/arrivée non documentée par Zindi) ;
- **NYC 2013 & NYC 2023 (BTS)** : vols achevés au départ de New York (`nyc13_clean.parquet`, `nyc23_clean.parquet`, cible `class` = retard à l'arrivée ≥ 15 min), enrichis avec les observations météo horaires (`weather.csv`) et les noms de compagnies (`airlines.csv`).

### Objectifs de cette phase
1. **Statistiques descriptives univariées** : tendance centrale, dispersion, asymétrie, quantiles extrêmes et taux de retard (≥ 15 min et ≥ 60 min).
2. **Analyse temporelle** : saisonnalité mensuelle, effet jour de la semaine et propagation horaire (*effet boule de neige*).
3. **Analyse opérationnelle** : disparités entre compagnies NYC, évolution annuelle de Tunisair (2016–2018), aéroports, routes critiques et distance/durée.
4. **Tests statistiques** : indépendance (Chi-2 et V de Cramér), comparaisons non paramétriques (Kruskal-Wallis) et corrélations de rang (Spearman).
5. **Clustering des routes** : segmentation non supervisée des routes (K-Means validé par CAH de Ward) en profils de retard interprétables.
"""),
        code("""
import sys
from pathlib import Path
import pandas as pd
from IPython.display import display, Image, Markdown

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.descriptive_analysis import run_descriptive_pipeline
from src.analysis_figures import generate_all_analysis_figures
from src.clustering import run_clustering_pipeline, FEATURES, FEATURE_LABELS_FR
from src.clustering_figures import generate_all_clustering_figures

desc = run_descriptive_pipeline(ROOT)
fig_rows = generate_all_analysis_figures(desc)
fig_map = {r["figure_id"]: r for r in fig_rows}

print(f"Jeux chargés : {', '.join(desc['dfs'].keys())}")
print(f"Figures générées : {len(fig_rows)}")
"""),
        md("## 1. Synthèse statistique globale des jeux nettoyés"),
        code("""
gs = desc["global_summary"]
display(gs[[
    "label_fr", "n_flights", "delay_rate_15_pct", "severe_rate_60_pct",
    "on_time_or_early_pct", "mean_delay_min", "median_min", "p75_min", "p90_min",
    "p95_min", "skewness", "n_airlines", "n_routes",
]])
"""),
        code("""
r = fig_map["A01_distributions_retards_propres"]
display(Image(filename=str(ROOT / r["file_png"])))
display(Markdown(f"**Interprétation :** {r['interpretation_fr']}  \\n*Limite : {r['limitations_fr']}*"))
"""),
        md("""
## 2. Dynamiques temporelles : saisonnalité et effet « boule de neige »

Nous examinons la variabilité des retards selon le **mois**, l'**heure de départ programmée** et le croisement **Jour × Heure**.
"""),
        code("""
for fid in ["A02_saisonnalite_mensuelle_retards", "A03_effet_boule_de_neige_horaire", "A04_heatmaps_jour_heure"]:
    r = fig_map[fid]
    display(Image(filename=str(ROOT / r["file_png"])))
    display(Markdown(f"**{r['title_fr']} — Interprétation :** {r['interpretation_fr']}"))
"""),
        code("""
# Tableau synthétique par tranche horaire
display(desc["temporal"]["time_slot"].pivot_table(
    index="time_slot", columns="dataset", values="delay_rate_pct", observed=False
).round(1))
"""),
        md("""
## 3. Profils opérationnels : compagnies, évolution Tunisair, aéroports, routes et distance/durée
"""),
        code("""
for fid in ["A05_compagnies_nyc_evolution", "A06_routes_critiques", "A07_distance_duree_propagation"]:
    r = fig_map[fid]
    display(Image(filename=str(ROOT / r["file_png"])))
    display(Markdown(f"**{r['title_fr']} — Interprétation :** {r['interpretation_fr']}"))
"""),
        code("""
# Évolution annuelle Tunisair (2016-2018), aéroports d'origine NYC et Top 8 origines Tunisair
print("=== Évolution annuelle Tunisair (2016–2018) ===")
tu_yr = desc["dfs"]["tunisair"].groupby("year").agg(
    n_flights=("is_late", "size"),
    delay_rate_pct=("is_late", lambda s: round(float(s.mean() * 100), 2)),
    mean_delay_min=("delay_min", lambda s: round(float(s.mean()), 2)),
    median_delay_min=("delay_min", "median"),
).reset_index()
display(tu_yr)

orig = desc["operational"]["origins"]
print("=== Aéroports d'origine NYC ===")
display(orig[orig["dataset"].isin(["nyc13", "nyc23"])][[
    "dataset", "origin_airport", "n_flights", "delay_rate_pct", "mean_delay_min", "median_delay_min", "p90_delay_min"
]])
print("=== Top 8 aéroports d'origine Tunisair ===")
display(orig[orig["dataset"] == "tunisair"].head(8)[[
    "origin_airport", "n_flights", "delay_rate_pct", "mean_delay_min", "median_delay_min", "p90_delay_min"
]])
"""),
        md("""
## 4. Tests statistiques et hiérarchie des facteurs

Les tests statistiques (Chi-2 + V de Cramér, Kruskal-Wallis, corrélations de rang de Spearman) permettent de hiérarchiser l'influence des facteurs explicatifs sur les retards.
"""),
        code("""
for fid in ["A08_impact_meteo_nyc23", "A09_correlations_taille_effet"]:
    r = fig_map[fid]
    display(Image(filename=str(ROOT / r["file_png"])))
    display(Markdown(f"**{r['title_fr']} — Interprétation :** {r['interpretation_fr']}"))
"""),
        code("""
st = desc["stat_tests"].copy()
st["p_value"] = st["p_value"].map(lambda x: f"{x:.2e}")
display(st.sort_values(["test", "dataset", "effect_size"], ascending=[True, True, False]).head(25))
"""),
        md("""
## 5. Clustering des routes (segmentation non supervisée)

**Question :** existe-t-il des familles de routes au comportement de retard similaire ?

**Démarche** (appliquée séparément à chaque jeu, les définitions du retard n'étant pas comparables) :
1. **Table des routes** : une ligne par route (aéroport de départ → arrivée) ayant au moins 50 vols, décrite par 5 variables choisies pour mesurer chacune un comportement distinct (les variables redondantes — médiane, part ≥ 60 min, heure moyenne — ont été écartées car corrélées à ρ ≥ 0,6-0,98 avec une variable retenue) :
   - *taux de retard ≥ 15 min* (fréquence), *P90 du retard* (sévérité des pires vols),
   - *distance* (BTS pour NYC ; distance orthodromique calculée depuis OurAirports pour Tunisair),
   - *part des départs ≥ 18 h* (effet boule de neige), *trafic* (log du nombre de vols par an).
2. **Standardisation** (z-score) : K-Means mesure des distances euclidiennes ; sans standardisation, la distance en km écraserait le taux de retard.
3. **Choix de k** : méthode du coude (inertie) et silhouette pour k = 2…8 ; k retenu = meilleure silhouette dans la plage interprétable 3-6.
4. **K-Means** (20 initialisations, graine 42), clusters renumérotés C1…Ck par taux de retard croissant.
5. **Validation** : classification ascendante hiérarchique (Ward) coupée au même k et comparée par l'indice de Rand ajusté (ARI).
6. **Visualisation** : projection ACP 2D ; **profils** et noms métier des clusters ; **stabilité** NYC 2013 → 2023.
"""),
        code("""
clu = run_clustering_pipeline(ROOT, dfs=desc["dfs"])
clu_figs = {r["figure_id"]: r for r in generate_all_clustering_figures(clu)}
display(clu["summary"])
"""),
        md("### 5.1 Choix du nombre de clusters"),
        code("""
r = clu_figs["A10_choix_k_clustering"]
display(Image(filename=str(ROOT / r["file_png"])))
display(Markdown(f"**Interprétation :** {r['interpretation_fr']}  \\n*Limite : {r['limitations_fr']}*"))
"""),
        md("### 5.2 Projection ACP et validation par CAH (Ward)"),
        code("""
for fid in ["A11_acp_clusters_routes", "A13_dendrogrammes_cah"]:
    r = clu_figs[fid]
    display(Image(filename=str(ROOT / r["file_png"])))
    display(Markdown(f"**{r['title_fr']} — Interprétation :** {r['interpretation_fr']}"))
for key in ["tunisair", "nyc13", "nyc23"]:
    print(f"=== Contributions des variables aux axes ACP — {key} ===")
    display(clu[key]["pca_loadings"].round(2))
"""),
        md("### 5.3 Profils des clusters"),
        code("""
r = clu_figs["A12_profils_clusters_routes"]
display(Image(filename=str(ROOT / r["file_png"])))
display(Markdown(f"**Interprétation :** {r['interpretation_fr']}  \\n*Limite : {r['limitations_fr']}*"))
cols = ["cluster", "name_fr", "n_routes", "share_flights_pct"] + FEATURES + ["example_routes"]
for key in ["tunisair", "nyc13", "nyc23"]:
    print(f"=== Profils — {key} ===")
    display(clu[key]["profiles"][cols].round(3))
"""),
        md("### 5.4 Stabilité des profils de routes NYC (2013 → 2023)"),
        code("""
r = clu_figs["A14_stabilite_clusters_nyc"]
display(Image(filename=str(ROOT / r["file_png"])))
display(Markdown(f"**Interprétation :** {r['interpretation_fr']}  \\n*Limite : {r['limitations_fr']}*"))
display(clu["stability"]["persistence"].round(3))
"""),
        md("""
## 6. Synthèse des enseignements clés pour la modélisation (Phase 4)

- **Asymétrie et déséquilibre de classe** : les distributions de retards présentent une queue droite très épaisse (médiane négative sur NYC, P90 entre 48 et 105+ min). Les taux de retard ≥ 15 min restent minoritaires (≈ 21–24 % sur NYC, plus élevé sur Tunisair où la définition du retard reste non précisée par Zindi) : les modèles supervisés devront privilégier PR-AUC, F1 et calibration des probabilités.
- **L'heure de départ programmée est le premier facteur temporel** (effet *boule de neige* cumulatif tout au long de la journée) : le risque de retard est multiplié par 2 à 3 entre les premiers départs matinaux (6h–8h) et les départs en soirée (18h–21h).
- **Saisonnalité et dérive temporelle** : pics estivaux (juin–août) et fin d'année, creux à l'automne (septembre–novembre) sur les deux continents ; chez Tunisair, le taux de retard passe de 49,0 % en 2016 à 60,1 % en 2018.
- **Facteurs structurels** : les écarts entre compagnies et entre routes dépassent 20 points de pourcentage.
- **Profils de routes (clustering)** : 4 à 6 familles de routes se dégagent (silhouette ≈ 0,30, structure modérée mais confirmée par la CAH, ARI 0,66-0,76). Les routes à risque élevé combinent longue distance et/ou départs du soir. Le cluster de route est une variable candidate pour la Phase 4, **à condition d'être appris sur le jeu d'entraînement uniquement et sur des années récentes** : le profil de retard d'une route n'est pas stable sur 10 ans (ARI 2013/2023 = 0,14 ; ρ = −0,12 pour le taux de retard).
"""),
    ]
    return nb


def main() -> int:
    nb = build_notebook()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, NB_PATH)
    print(f"Notebook écrit : {NB_PATH}")

    t0 = time.time()
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NB_PATH.parent)}},
    )
    client.execute()
    nbformat.write(nb, NB_PATH)
    dur = round(time.time() - t0, 1)

    html, _ = HTMLExporter().from_notebook_node(nb)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Notebook exécuté sans erreur en {dur} s et exporté vers {HTML_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
