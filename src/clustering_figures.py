"""Figures du clustering des routes (A10-A14).

Mêmes conventions que src/analysis_figures.py : identité visuelle du projet,
annotations calculées sur les données, export PNG (200 dpi) + SVG dans
figures/analysis/ et enregistrement dans results/figure_registry.csv.

Couleurs : un cluster = une couleur catégorielle en ordre fixe (C1 = slot 1...).
Au-delà de 3 couleurs sur un nuage de points, la couleur seule ne suffit pas à
distinguer les groupes : chaque cluster a aussi sa forme de marqueur et une
étiquette « Cx » à son centre (double encodage).
"""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram

from .clustering import FEATURE_LABELS_FR, FEATURES, K_CHOICE_RANGE, MIN_FLIGHTS
from .descriptive_analysis import DATASET_META
from .visualization import SERIES, TEXT, TEXT2, footer, save_figure, setup_style

FOLDER = "analysis"
KEYS = ["tunisair", "nyc13", "nyc23"]

# Palette catégorielle de référence (ordre fixe, jamais cyclée).
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLUSTER_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
# Divergente : deux pôles (bleu = sous la moyenne, rouge = au-dessus) et un gris neutre au milieu.
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1f5fae", "#9db9dc", "#e9e9e9", "#efa59a", "#c0392b"])

SHORT_FR = {
    "delay_rate_15": "Taux retard\n≥ 15 min",
    "p90_delay_min": "P90 retard\n(min)",
    "distance_km": "Distance\n(km)",
    "evening_share": "Départs\n≥ 18 h",
    "log_flights_per_year": "Vols / an",
}


def _label(k: str) -> str:
    return DATASET_META[k]["label_fr"]


def _n_flights(res: dict[str, Any]) -> int:
    return int(sum(res[k]["routes"]["n_flights"].sum() for k in KEYS))


# ------------------------------------------------------------------ A10
def fig_A10_choice_of_k(res: dict[str, Any]) -> dict:
    """Coude (inertie) et silhouette pour k = 2..8 ; k retenu marqué."""
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), sharex=True)
    lo, hi = min(K_CHOICE_RANGE), max(K_CHOICE_RANGE)
    notes = []
    for j, key in enumerate(KEYS):
        r = res[key]
        ke, k = r["k_eval"], r["k"]
        a_in, a_si = axes[0, j], axes[1, j]
        for ax in (a_in, a_si):
            ax.axvspan(lo - 0.5, hi + 0.5, color="#f2f2f2", zorder=0)
            ax.axvline(k, color=TEXT, ls="--", lw=1.2, zorder=1)
        a_in.plot(ke["k"], ke["inertia"], marker="o", ms=6, lw=2, color=SERIES[key])
        a_si.plot(ke["k"], ke["silhouette"], marker="o", ms=6, lw=2, color=SERIES[key])
        s_k = float(ke.loc[ke["k"] == k, "silhouette"].iloc[0])
        a_si.text(0.98, 0.04, f"k retenu = {k} · silhouette = {s_k:.3f}", transform=a_si.transAxes,
                  ha="right", va="bottom", fontsize=8.5, color=TEXT,
                  bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#bdbdbd", "lw": 0.8})
        a_in.set_title(f"{_label(key)} — {len(r['routes'])} routes", fontsize=10.5)
        a_si.set_xlabel("Nombre de clusters k")
        a_si.set_ylim(min(0.2, ke["silhouette"].min() - 0.02), ke["silhouette"].max() + 0.04)
        notes.append(f"{_label(key)} : k = {k} (silhouette {s_k:.3f})")
    axes[0, 0].set_ylabel("Inertie intra-cluster\n(méthode du coude)")
    axes[1, 0].set_ylabel("Silhouette moyenne")
    axes[1, 0].set_xticks(list(res["tunisair"]["k_eval"]["k"]))
    fig.suptitle("Choix du nombre de clusters de routes (K-Means)", x=0.01, ha="left", fontweight="bold")
    footer(fig, "Routes ≥ 50 vols, 5 variables standardisées", _n_flights(res),
           f"Zone grisée : plage interprétable k = {lo}-{hi} ; k retenu = meilleure silhouette dans cette plage.")
    interp = ("Le k retenu maximise la silhouette dans la plage k = 3-6 — " + " ; ".join(notes)
              + ". Les silhouettes (≈ 0,30) indiquent une structure réelle mais modérée : les routes forment "
                "un continuum plutôt que des groupes très séparés.")
    return save_figure(
        fig, "A10_choix_k_clustering", FOLDER, "Choix du nombre de clusters (coude et silhouette)",
        "tunisair+nyc13+nyc23", _n_flights(res), interp,
        "k = 2 (silhouette parfois maximale) est écarté car il ne ferait que séparer routes ponctuelles et "
        "retardées ; k > 6 produirait des clusters de quelques routes.",
    )


# ------------------------------------------------------------------ A11
def fig_A11_pca_clusters(res: dict[str, Any]) -> dict:
    """Projection ACP 2D des routes colorées par cluster, avec les axes des variables (biplot)."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.0))
    notes = []
    for ax, key in zip(axes, KEYS):
        r = res[key]
        rt, load, ev = r["routes"], r["pca_loadings"], r["pca_explained"]
        for c in sorted(rt["cluster"].unique()):
            sub = rt[rt["cluster"] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=26 + 10 * np.sqrt(sub["n_flights"] / sub["n_flights"].max()) * 6,
                       color=CLUSTER_COLORS[c - 1], marker=CLUSTER_MARKERS[c - 1], alpha=0.8,
                       edgecolor="white", linewidth=0.8, label=f"C{c} (n={len(sub)})", zorder=3)
            ax.text(sub["pc1"].mean(), sub["pc2"].mean(), f"C{c}", fontsize=10, fontweight="bold", color=TEXT,
                    ha="center", va="center", zorder=8,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": CLUSTER_COLORS[c - 1], "lw": 1.5})
        # Flèches des variables : direction dans laquelle chaque variable augmente.
        # Les variables quasi colinéaires (< 20° d'écart) partagent une seule étiquette.
        scale = 0.8 * min(np.ptp(rt["pc1"]), np.ptp(rt["pc2"])) / 2
        groups: list[list[str]] = []
        for f in FEATURES:
            ang = np.degrees(np.arctan2(load.loc[f, "PC2"], load.loc[f, "PC1"]))
            for g in groups:
                g_ang = np.degrees(np.arctan2(load.loc[g[0], "PC2"], load.loc[g[0], "PC1"]))
                if abs((ang - g_ang + 180) % 360 - 180) < 20:
                    g.append(f)
                    break
            else:
                groups.append([f])
        for g in groups:
            for f in g:
                ax.annotate("", xy=(load.loc[f, "PC1"] * scale, load.loc[f, "PC2"] * scale), xytext=(0, 0),
                            arrowprops={"arrowstyle": "->", "color": TEXT, "lw": 1.2}, zorder=6)
            x = max((load.loc[f, "PC1"] * scale for f in g), key=abs)
            y = max((load.loc[f, "PC2"] * scale for f in g), key=abs)
            ax.text(x * 1.15, y * 1.15, " + ".join(SHORT_FR[f].replace("\n", " ") for f in g),
                    fontsize=7.5, color=TEXT, ha="center", va="center", zorder=7,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
        ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=1)
        ax.axvline(0, color="#d0d0d0", lw=0.8, zorder=1)
        ax.set_xlabel(f"Composante 1 ({ev[0] * 100:.1f} % de variance)")
        ax.set_ylabel(f"Composante 2 ({ev[1] * 100:.1f} % de variance)")
        ax.set_title(f"{_label(key)} — k = {r['k']}", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, markerscale=0.8)
        notes.append(f"{_label(key)} : {ev.sum() * 100:.1f} % de variance sur 2 axes")
    fig.suptitle("Projection ACP des routes colorées par cluster K-Means", x=0.01, ha="left", fontweight="bold")
    footer(fig, "Routes ≥ 50 vols, 5 variables standardisées", _n_flights(res),
           "Taille du point ∝ volume de vols ; flèches = contribution des variables aux axes.")
    interp = ("L'axe 1 est porté par le taux de retard et le P90 (axe « risque de retard »), l'axe 2 par le trafic, "
              "la distance et la part de départs du soir — " + " ; ".join(notes) + ".")
    return save_figure(
        fig, "A11_acp_clusters_routes", FOLDER, "Projection ACP des clusters de routes",
        "tunisair+nyc13+nyc23", _n_flights(res), interp,
        "L'ACP ne conserve que 65-70 % de la variance : des clusters qui se chevauchent sur le plan peuvent être "
        "séparés sur les axes non représentés.",
    )


# ------------------------------------------------------------------ A12
def fig_A12_cluster_profiles(res: dict[str, Any]) -> dict:
    """Carte de chaleur des profils : z-score moyen par cluster (couleur) et valeur brute (texte)."""
    setup_style()
    heights = [res[k]["k"] + 1.2 for k in KEYS]
    # Colonne de droite étroite réservée à la barre de couleur (évite qu'elle chevauche les cartes).
    fig, grid = plt.subplots(3, 2, figsize=(12.5, 0.62 * sum(heights) + 1.6),
                             gridspec_kw={"height_ratios": heights, "width_ratios": [1, 0.025]})
    axes = grid[:, 0]
    for extra in grid[1:, 1]:
        extra.axis("off")
    fmt = {
        "delay_rate_15": lambda v: f"{v * 100:.0f} %",
        "p90_delay_min": lambda v: f"{v:.0f} min",
        "distance_km": lambda v: f"{v:,.0f} km".replace(",", " "),
        "evening_share": lambda v: f"{v * 100:.0f} %",
        "log_flights_per_year": lambda v: f"{np.exp(v):,.0f}".replace(",", " "),
    }
    im = None
    for ax, key in zip(axes, KEYS):
        p = res[key]["profiles"]
        Z = p[[f"z_{f}" for f in FEATURES]].to_numpy()
        im = ax.imshow(Z, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
        for i in range(Z.shape[0]):
            for j, f in enumerate(FEATURES):
                # log moyen -> moyenne géométrique des vols/an
                ax.text(j, i, fmt[f](p.iloc[i][f]), ha="center", va="center", fontsize=8.5,
                        color="white" if abs(Z[i, j]) > 1.3 else TEXT)
        ax.set_yticks(range(len(p)), [f"C{c} · {n}  ({r} routes, {s:.0f} % vols)" for c, n, r, s in
                                      zip(p["cluster"], p["name_fr"], p["n_routes"], p["share_flights_pct"])],
                      fontsize=8.3)
        ax.set_xticks(range(len(FEATURES)), [SHORT_FR[f] for f in FEATURES], fontsize=8.5)
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
        ax.grid(False)
        ax.set_title(_label(key), fontsize=10.5, loc="left")
    cbar = fig.colorbar(im, cax=grid[0, 1])
    cbar.set_label("Écart à la moyenne des routes (z-score)", fontsize=8.5)
    fig.suptitle("Profils des clusters de routes", x=0.01, ha="left", fontweight="bold")
    footer(fig, "Routes ≥ 50 vols", _n_flights(res),
           "Valeurs = moyennes du cluster (vols/an : moyenne géométrique) ; couleur = z-score relatif au jeu.")
    worst = {k: res[k]["profiles"].iloc[-1] for k in KEYS}
    interp = " ; ".join(
        f"{_label(k)} : cluster le plus à risque « {w['name_fr']} » ({w['delay_rate_15'] * 100:.0f} % de retards, "
        f"{w['n_routes']} routes)" for k, w in worst.items()) + "."
    return save_figure(
        fig, "A12_profils_clusters_routes", FOLDER, "Profils des clusters de routes (carte de chaleur)",
        "tunisair+nyc13+nyc23", _n_flights(res), interp,
        "Les noms des clusters sont relatifs à chaque jeu : un « risque modéré » Tunisair (≈ 60 %) dépasse le "
        "« risque élevé » NYC ; la définition du retard Tunisair n'est pas documentée.",
    )


# ------------------------------------------------------------------ A13
def fig_A13_dendrograms(res: dict[str, Any]) -> dict:
    """Dendrogrammes de la CAH (Ward) tronqués, coupés au même k que K-Means."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    notes = []
    for ax, key in zip(axes, KEYS):
        r = res[key]
        Z, k = r["ward_linkage"], r["k"]
        # Hauteur de coupe : entre la fusion qui laisse k groupes et celle qui en laisse k-1.
        cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2
        dendrogram(Z, ax=ax, truncate_mode="lastp", p=30, show_leaf_counts=True, leaf_rotation=90,
                   leaf_font_size=7, link_color_func=lambda _: SERIES[key], above_threshold_color=SERIES[key])
        ax.axhline(cut, color=TEXT, ls="--", lw=1.2)
        ax.text(ax.get_xlim()[1], cut, f" coupure → {k} clusters", va="bottom", ha="right", fontsize=8.5, color=TEXT)
        ax.set_title(f"{_label(key)} — ARI K-Means/CAH = {r['ari_kmeans_ward']:.2f}", fontsize=10.5)
        ax.set_xlabel("Groupes de routes (effectif entre parenthèses)")
        ax.grid(axis="x", visible=False)
        notes.append(f"{_label(key)} : ARI = {r['ari_kmeans_ward']:.2f}")
    axes[0].set_ylabel("Distance de fusion (critère de Ward)")
    fig.suptitle("Classification ascendante hiérarchique (Ward) — validation des clusters K-Means",
                 x=0.01, ha="left", fontweight="bold")
    footer(fig, "Routes ≥ 50 vols, 5 variables standardisées", _n_flights(res),
           "Dendrogrammes tronqués aux 30 dernières fusions.")
    interp = ("Deux méthodes indépendantes (K-Means et CAH de Ward) produisent des partitions proches — "
              + " ; ".join(notes) + " (1 = partitions identiques, 0 = accord dû au hasard) : les clusters "
              "reflètent une structure des données et non un artefact de l'algorithme.")
    return save_figure(
        fig, "A13_dendrogrammes_cah", FOLDER, "Dendrogrammes CAH (Ward) et accord avec K-Means",
        "tunisair+nyc13+nyc23", _n_flights(res), interp,
        "La CAH est déterministe mais sensible aux points atypiques ; K-Means dépend de l'initialisation "
        "(atténué par n_init = 20).",
    )


# ------------------------------------------------------------------ A14
def fig_A14_stability_nyc(res: dict[str, Any]) -> dict:
    """Stabilité NYC 2013 → 2023 : tableau croisé des clusters et persistance des variables."""
    setup_style()
    st = res["stability"]
    ct, pers = st["crosstab"], st["persistence"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})

    a1.imshow(ct.to_numpy(), cmap="Blues", aspect="auto")
    vmax = ct.to_numpy().max()
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = int(ct.iat[i, j])
            a1.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > vmax * 0.6 else TEXT)
    names13 = res["nyc13"]["profiles"].set_index("cluster")["name_fr"]
    names23 = res["nyc23"]["profiles"].set_index("cluster")["name_fr"]
    a1.set_yticks(range(ct.shape[0]), [f"C{c} · {names13[c]}" for c in ct.index], fontsize=7.8)
    a1.set_xticks(range(ct.shape[1]), [f"C{c}\n{names23[c].split(' · ')[0].replace('Risque ', '')}"
                                       for c in ct.columns], fontsize=8)
    a1.set_xlabel("Cluster en 2023 (noms complets en A12)")
    a1.set_title(f"Routes communes : cluster 2013 → cluster 2023 (ARI = {st['ari']:.2f})", fontsize=10)
    a1.grid(False)

    pers = pers.iloc[::-1]
    y = np.arange(len(pers))
    a2.barh(y, pers["spearman_2013_2023"], color=SERIES["nyc23"], height=0.62)
    a2.axvline(0, color=TEXT, lw=0.9)
    a2.set_yticks(y, pers["label_fr"], fontsize=9)
    for yi, v in zip(y, pers["spearman_2013_2023"]):
        a2.text(v + (0.02 if v >= 0 else -0.02), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=TEXT2)
    a2.set_xlim(-0.45, 1.15)
    a2.set_xlabel("Corrélation de Spearman (valeur 2013 vs 2023, même route)")
    a2.set_title("Persistance des caractéristiques des routes en 10 ans", fontsize=10)
    a2.grid(axis="y", visible=False)

    fig.suptitle("Stabilité des profils de routes NYC entre 2013 et 2023", x=0.01, ha="left", fontweight="bold")
    n = st["n_common_routes"]
    footer(fig, "Routes ≥ 50 vols présentes en 2013 et en 2023", n)
    p = pers.set_index("feature")["spearman_2013_2023"]
    interp = (f"Sur {n} routes communes, l'accord entre les segmentations 2013 et 2023 est faible (ARI = {st['ari']:.2f}). "
              f"La distance est stable (rho = {p['distance_km']:+.2f}) mais le taux de retard d'une route en 2013 ne "
              f"prédit pas celui de 2023 (rho = {p['delay_rate_15']:+.2f}) : le profil de retard d'une route n'est pas "
              "une propriété permanente.")
    return save_figure(
        fig, "A14_stabilite_clusters_nyc", FOLDER, "Stabilité des clusters de routes NYC 2013 vs 2023",
        "nyc13+nyc23", n, interp,
        "Les deux segmentations n'ont pas forcément le même k ; l'ARI reste faible (0,11-0,20) même à k identique.",
    )


def generate_all_clustering_figures(res: dict[str, Any]) -> list[dict]:
    """Génère les 5 figures du clustering et retourne leurs entrées de registre."""
    return [
        fig_A10_choice_of_k(res),
        fig_A11_pca_clusters(res),
        fig_A12_cluster_profiles(res),
        fig_A13_dendrograms(res),
        fig_A14_stability_nyc(res),
    ]


__all__ = ["generate_all_clustering_figures", "MIN_FLIGHTS", "FEATURE_LABELS_FR"]
