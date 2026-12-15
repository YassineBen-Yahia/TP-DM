"""Figures exploratoires, une fonction par figure.

Chaque fonction : (1) calcule à partir des données réelles, (2) trace avec
l'identité visuelle commune, (3) rédige une interprétation en français à partir
des valeurs calculées (aucun résultat codé en dur), (4) enregistre PNG + SVG et
une ligne dans results/figure_registry.csv. Elle retourne la ligne du registre.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .datasets import SPECS, load_ourairports
from .visualization import (SERIES, SINGLE, TEXT2, SEQ_CMAP, barh, fmt_int, footer, save_figure,
                            setup_style, thousands)

LABEL = {k: s.label_fr for k, s in SPECS.items()}
SRC = {"tunisair": "tunisair_zindi", "nyc13": "nycflights13", "nyc23": "nycflights23"}


def pct(a, b):
    return 100 * a / b if b else float("nan")


# ------------------------------------------------------------------ F01
def fig_dataset_sizes(dfs: dict) -> dict:
    setup_style()
    keys = list(dfs)
    rows = [len(dfs[k]) for k in keys]
    first = [dfs[k]["x_date"].min() for k in keys]
    last = [dfs[k]["x_date"].max() for k in keys]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    barh(a1, [LABEL[k] for k in keys], rows, color=[SERIES[k] for k in keys][::-1][::-1])
    a1.set_xlabel("Nombre d'enregistrements (lignes)")
    a1.set_title("Taille des jeux de vols acquis")
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        a2.plot([first[i], last[i]], [y, y], color=SERIES[k], lw=6, solid_capstyle="round")
        a2.text(last[i], y + 0.25, f"{first[i]:%d/%m/%Y} → {last[i]:%d/%m/%Y}", fontsize=8, color=TEXT2, ha="right")
    a2.set_yticks(range(len(keys))[::-1], [LABEL[k] for k in keys])
    a2.set_ylim(-0.6, len(keys) - 0.3)
    a2.set_xlabel("Période couverte (date du vol)")
    a2.set_title("Couverture temporelle")
    a2.grid(axis="y", visible=False)
    n = sum(rows)
    footer(fig, " ; ".join(SRC[k] for k in keys), n)
    big = keys[int(np.argmax(rows))]
    interp = (f"Les trois jeux de vols réels totalisent {fmt_int(n)} lignes. Le plus volumineux est "
              f"{LABEL[big]} ({fmt_int(max(rows))} lignes). Les périodes ne se recouvrent pas : Tunisair "
              f"couvre {first[0]:%Y}-{last[0]:%Y}, alors que les jeux NYC couvrent chacun une seule année.")
    return save_figure(fig, "F01_tailles_couverture", "comparison", "Taille et couverture temporelle des jeux de vols",
                       "+".join(SRC[k] for k in keys), n, interp,
                       "Les lignes Tunisair incluent Train + Test et des activités non commerciales ; "
                       "les périodes différentes empêchent une comparaison directe année par année.")


# ------------------------------------------------------------------ F02 / F03
def fig_flights_per_year(dfs: dict) -> dict:
    setup_style()
    fig, axes = plt.subplots(1, len(dfs), figsize=(11, 3.4), sharey=False)
    parts = []
    for ax, (k, d) in zip(axes, dfs.items()):
        c = d["x_date"].dt.year.value_counts().sort_index()
        ax.bar(c.index.astype(str), c.values, color=SERIES[k], width=0.6, edgecolor="white")
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel("Année")
        ax.yaxis.set_major_formatter(thousands)
        ax.grid(axis="x", visible=False)
        for x, v in zip(c.index.astype(str), c.values):
            ax.text(x, v, fmt_int(v), ha="center", va="bottom", fontsize=8, color=TEXT2)
        parts.append(f"{LABEL[k]} : " + ", ".join(f"{y} = {fmt_int(v)}" for y, v in c.items()))
    axes[0].set_ylabel("Nombre de vols")
    fig.suptitle("Nombre de vols par année et par jeu de données", x=0.01, ha="left", fontweight="bold")
    n = sum(len(d) for d in dfs.values())
    footer(fig, " ; ".join(SRC[k] for k in dfs), n)
    t = dfs["tunisair"]["x_date"].dt.year.value_counts().sort_index()
    growth = pct(t.iloc[-1] - t.iloc[0], t.iloc[0])
    interp = ("Répartition annuelle — " + " | ".join(parts) + f". Le volume Tunisair varie de {growth:+.1f} % "
              f"entre {t.index[0]} et {t.index[-1]}.")
    return save_figure(fig, "F02_vols_par_annee", "comparison", "Nombre de vols par année", "+".join(SRC[k] for k in dfs),
                       n, interp, "Échelles verticales indépendantes par panneau ; NYC = un seul aéroport-origine "
                       "(New York) et une seule année.")


def fig_flights_per_month(dfs: dict) -> dict:
    setup_style()
    fig, axes = plt.subplots(len(dfs), 1, figsize=(11, 7), sharex=False)
    txt = []
    for ax, (k, d) in zip(axes, dfs.items()):
        m = d.groupby(d["x_date"].dt.to_period("M")).size()
        ax.plot(m.index.to_timestamp(), m.values, color=SERIES[k], lw=2, marker="o", ms=3)
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_ylabel("Vols / mois")
        ax.yaxis.set_major_formatter(thousands)
        ax.set_ylim(0, m.max() * 1.15)
        mx, mn = m.idxmax(), m.idxmin()
        txt.append(f"{LABEL[k]} : max {mx} ({fmt_int(m.max())}), min {mn} ({fmt_int(m.min())})")
    axes[-1].set_xlabel("Mois")
    fig.suptitle("Nombre de vols par mois", x=0.01, ha="left", fontweight="bold")
    n = sum(len(d) for d in dfs.values())
    footer(fig, " ; ".join(SRC[k] for k in dfs), n)
    interp = "Saisonnalité visible : " + " ; ".join(txt) + "."
    return save_figure(fig, "F03_vols_par_mois", "comparison", "Nombre de vols par mois", "+".join(SRC[k] for k in dfs),
                       n, interp, "Comptes Tunisair = Train + Test (tous les mois sont complets) ; ils incluent des "
                       "activités non commerciales probables (WKL, AOG...) ; NYC = départs de New York uniquement.")


# ------------------------------------------------------------------ F04-F07 (top-N)
def _topn_panels(dfs, col_fn, figure_id, title, xlabel, folder, top=12, note=""):
    setup_style()
    fig, axes = plt.subplots(1, len(dfs), figsize=(13, 4.8))
    txt = []
    for ax, (k, d) in zip(axes, dfs.items()):
        s = col_fn(k, d)
        vc = s.value_counts().head(top)
        barh(ax, list(vc.index.astype(str)), list(vc.values), color=SERIES[k], total=len(s))
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=8)
        share = pct(vc.iloc[0], len(s))
        txt.append(f"{LABEL[k]} : {vc.index[0]} en tête ({share:.1f} % ; {fmt_int(s.nunique())} modalités)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    n = sum(len(d) for d in dfs.values())
    footer(fig, " ; ".join(SRC[k] for k in dfs), n, note)
    return save_figure(fig, figure_id, folder, title, "+".join(SRC[k] for k in dfs), n, " ; ".join(txt) + ".",
                       "Top-N seulement ; pourcentages calculés sur toutes les lignes du jeu. " + note)


def fig_airlines(dfs):
    return _topn_panels(dfs, lambda k, d: d["x_airline_prefix"] if k == "tunisair" else d["carrier"],
                        "F04_compagnies", "Nombre de vols par compagnie (code)", "Nombre de vols", "comparison",
                        note="Tunisair : préfixe de FLTID (TU, UG...), non une compagnie vérifiée pour tous les codes")


def fig_origins(dfs):
    return _topn_panels(dfs, lambda k, d: d[SPECS[k].origin_col], "F05_aeroports_depart",
                        "Aéroports de départ les plus fréquents", "Nombre de vols", "comparison",
                        note="NYC : seulement 3 aéroports d'origine par construction (EWR, JFK, LGA)")


def fig_destinations(dfs):
    return _topn_panels(dfs, lambda k, d: d[SPECS[k].dest_col], "F06_aeroports_arrivee",
                        "Aéroports d'arrivée les plus fréquents", "Nombre de vols", "comparison")


def fig_routes(dfs):
    return _topn_panels(dfs, lambda k, d: d["x_route"], "F07_routes", "Routes (origine-destination) les plus fréquentes",
                        "Nombre de vols", "comparison", top=10)


# ------------------------------------------------------------------ F08 / F09 distributions
def _hist(ax, s, color, lo, hi, step):
    bins = np.arange(lo, hi + step, step)
    ax.hist(s.clip(lo, hi), bins=bins, color=color, edgecolor="white", linewidth=0.6)
    ax.axvline(15, color="#191919", lw=1, ls="--")
    ax.text(15, ax.get_ylim()[1] * 0.95, " seuil 15 min", fontsize=8, color=TEXT2, va="top")
    ax.yaxis.set_major_formatter(thousands)


def fig_arrival_delay(dfs) -> dict:
    setup_style()
    keys = [k for k in dfs if k != "tunisair"]
    fig, axes = plt.subplots(1, len(keys), figsize=(11, 3.8), sharey=True)
    txt, n = [], 0
    for ax, k in zip(axes, keys):
        s = dfs[k]["arr_delay"].dropna()
        n += len(s)
        _hist(ax, s, SERIES[k], -90, 240, 10)
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel("Retard à l'arrivée (minutes ; bornes écrêtées à -90 et 240)")
        txt.append(f"{LABEL[k]} : médiane {s.median():.0f} min, {pct((s >= 15).sum(), len(s)):.1f} % >= 15 min, "
                   f"{pct((s < 0).sum(), len(s)):.1f} % en avance, max {s.max():.0f} min")
    axes[0].set_ylabel("Nombre de vols")
    fig.suptitle("Distribution du retard à l'arrivée (arr_delay, BTS)", x=0.01, ha="left", fontweight="bold")
    footer(fig, "nycflights13 ; nycflights23", n, "vols annulés/déviés exclus (arr_delay manquant)")
    return save_figure(fig, "F08_retard_arrivee", "international", "Distribution du retard à l'arrivée", "nycflights13+nycflights23",
                       n, "Distribution très asymétrique à droite : " + " ; ".join(txt) + ".",
                       "Écrêtage visuel seulement (les valeurs extrêmes sont regroupées dans la dernière classe).")


def fig_tunisair_target(df) -> dict:
    setup_style()
    tr = df[df["split"] == "train"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    s_all = tr["x_target_min"]
    s_ata = tr.loc[tr["STATUS"] == "ATA", "x_target_min"]
    _hist(a1, s_all, SERIES["tunisair"], 0, 300, 10)
    a1.set_title("Toutes les lignes Train", fontsize=10)
    _hist(a2, s_ata, SERIES["tunisair"], 0, 300, 10)
    a2.set_title("Lignes Train de statut ATA uniquement", fontsize=10)
    for a in (a1, a2):
        a.set_xlabel("target (minutes ; écrêté à 300)")
    a1.set_ylabel("Nombre de vols")
    fig.suptitle("Distribution de `target` Tunisair — retard de nature non documentée", x=0.01, ha="left",
                 fontweight="bold")
    footer(fig, "tunisair_zindi (Train.csv)", len(s_all), "ne pas assimiler à un retard à l'arrivée")
    z_all, z_ata = pct((s_all == 0).sum(), len(s_all)), pct((s_ata == 0).sum(), len(s_ata))
    interp = (f"Sur {fmt_int(len(s_all))} lignes Train, {z_all:.1f} % ont target = 0 et "
              f"{pct((s_all >= 15).sum(), len(s_all)):.1f} % ont target >= 15. En ne gardant que les vols ATA "
              f"({fmt_int(len(s_ata))} lignes), la part de zéros tombe à {z_ata:.1f} % et la part >= 15 min monte à "
              f"{pct((s_ata >= 15).sum(), len(s_ata)):.1f} % : une partie des zéros vient de vols non réalisés (SCH/DEL). "
              f"Aucune valeur négative (min = {s_all.min():.0f}) : les avances ne sont pas représentées.")
    return save_figure(fig, "F08b_target_tunisair", "tunisia", "Distribution du target Tunisair", "tunisair_zindi",
                       len(s_all), interp, "Le sens exact de `target` (départ/arrivée) n'est pas documenté par Zindi ; "
                       "absence de valeurs négatives = retard probablement tronqué à 0.")


def fig_departure_delay(dfs) -> dict:
    setup_style()
    keys = [k for k in dfs if k != "tunisair"]
    fig, axes = plt.subplots(1, len(keys), figsize=(11, 3.8), sharey=True)
    txt, n = [], 0
    for ax, k in zip(axes, keys):
        s = dfs[k]["dep_delay"].dropna()
        n += len(s)
        _hist(ax, s, SERIES[k], -30, 240, 10)
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel("Retard au départ (minutes ; écrêté à -30 et 240)")
        txt.append(f"{LABEL[k]} : médiane {s.median():.0f} min, {pct((s >= 15).sum(), len(s)):.1f} % >= 15 min")
    axes[0].set_ylabel("Nombre de vols")
    fig.suptitle("Distribution du retard au départ (dep_delay)", x=0.01, ha="left", fontweight="bold")
    footer(fig, "nycflights13 ; nycflights23", n, "Tunisair : retard au départ non disponible")
    return save_figure(fig, "F09_retard_depart", "international", "Distribution du retard au départ",
                       "nycflights13+nycflights23", n, " ; ".join(txt) + ". Le retard au départ est une variable "
                       "post-départ : utile pour comprendre, interdite comme prédicteur à H-1.",
                       "Vols annulés exclus ; pas de retard au départ distinct dans les données Tunisair.")


# ------------------------------------------------------------------ F12 / F13 statuts
def fig_status(dfs) -> dict:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    txt = []
    t = dfs["tunisair"]["STATUS"].value_counts()
    barh(axes[0], list(t.index), list(t.values), color=SERIES["tunisair"], total=t.sum())
    axes[0].set_title(LABEL["tunisair"] + " — STATUS", fontsize=10)
    txt.append("Tunisair : " + ", ".join(f"{k} {pct(v, t.sum()):.1f} %" for k, v in t.items()))
    for ax, k in zip(axes[1:], ["nyc13", "nyc23"]):
        s = dfs[k]["x_status"].value_counts()
        barh(ax, list(s.index), list(s.values), color=SERIES[k], total=s.sum())
        ax.set_title(LABEL[k] + " — statut déduit", fontsize=10)
        txt.append(f"{LABEL[k]} : " + ", ".join(f"{i} {pct(v, s.sum()):.2f} %" for i, v in s.items()))
    for ax in axes:
        ax.set_xlabel("Nombre de vols")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Statut des vols (codes Tunisair bruts ; statut NYC déduit des valeurs manquantes)", x=0.01,
                 ha="left", fontweight="bold")
    n = sum(len(d) for d in dfs.values())
    footer(fig, " ; ".join(SRC[k] for k in dfs), n, "codes Tunisair non documentés")
    return save_figure(fig, "F12_statuts", "comparison", "Distribution des statuts de vol", "+".join(SRC[k] for k in dfs),
                       n, " ; ".join(txt) + ".", "Les statuts ne sont pas comparables : codes opérationnels "
                       "Tunisair non définis vs statut NYC reconstruit (dep_time / arr_delay manquants).")


def fig_cancel_divert(dfs) -> dict:
    setup_style()
    rows = []
    t = dfs["tunisair"]
    rows.append(("Tunisair", "DEL (supprimé ?)", (t["STATUS"] == "DEL").mean()))
    rows.append(("Tunisair", "RTR (retour ?)", (t["STATUS"] == "RTR").mean()))
    for k in ["nyc13", "nyc23"]:
        d = dfs[k]
        rows.append((LABEL[k], "annulé", (d["x_status"].str.startswith("annulé")).mean()))
        rows.append((LABEL[k], "dévié / arrivée inconnue", (d["x_status"].str.startswith("dévié")).mean()))
    r = pd.DataFrame(rows, columns=["jeu", "type", "part"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = [f"{a} — {b}" for a, b in zip(r["jeu"], r["type"])]
    colors = [SERIES["tunisair"]] * 2 + [SERIES["nyc13"]] * 2 + [SERIES["nyc23"]] * 2
    barh(ax, labels, list(100 * r["part"]), color=colors, value_fmt=lambda v: f"{v:.2f} %")
    ax.set_xlabel("Part des vols (%)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.set_title("Fréquence des annulations et déroutements")
    n = sum(len(d) for d in dfs.values())
    footer(fig, " ; ".join(SRC[k] for k in dfs), n, "interprétation des codes Tunisair non vérifiée")
    interp = " ; ".join(f"{a} {b} : {100*p:.2f} %" for a, b, p in rows) + "."
    return save_figure(fig, "F13_annulations_deroutements", "comparison", "Annulations et déroutements",
                       "+".join(SRC[k] for k in dfs), n, interp,
                       "Tunisair : DEL/RTR sont des hypothèses d'interprétation (non documentés).")


# ------------------------------------------------------------------ F15 classes
def class_table(dfs) -> pd.DataFrame:
    t = dfs["tunisair"]
    tr = t[t["split"] == "train"]
    defs = [
        ("Tunisair — Train, toutes lignes", tr["x_target_min"]),
        ("Tunisair — Train, STATUS = ATA", tr.loc[tr["STATUS"] == "ATA", "x_target_min"]),
        ("Tunisair — ATA, préfixes TU/UG, départ ≠ arrivée",
         tr.loc[(tr["STATUS"] == "ATA") & tr["x_airline_prefix"].isin(["TU", "UG"]) & (tr["DEPSTN"] != tr["ARRSTN"]),
                "x_target_min"]),
        (LABEL["nyc13"] + " — arr_delay connu", dfs["nyc13"]["arr_delay"]),
        (LABEL["nyc23"] + " — arr_delay connu", dfs["nyc23"]["arr_delay"]),
    ]
    rows = []
    for name, s in defs:
        s = s.dropna()
        late = int((s >= 15).sum())
        rows.append({"definition": name, "n": len(s), "class_0": len(s) - late, "class_1": late,
                     "class_1_pct": round(pct(late, len(s)), 2),
                     "target_variable": "target (nature non documentée)" if "Tunisair" in name else "arr_delay"})
    return pd.DataFrame(rows)


def fig_class_distribution(dfs) -> tuple[dict, pd.DataFrame]:
    setup_style()
    ct = class_table(dfs)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(ct))[::-1]
    colors = [SERIES["tunisair"]] * 3 + [SERIES["nyc13"], SERIES["nyc23"]]
    ax.barh(y, 100 - ct["class_1_pct"], color="#d9d9d9", height=0.6, edgecolor="white", label="classe 0 (< 15 min)")
    ax.barh(y, ct["class_1_pct"], left=100 - ct["class_1_pct"], color=colors, height=0.6, edgecolor="white",
            label="classe 1 (>= 15 min)")
    for yi, (p, n) in zip(y, zip(ct["class_1_pct"], ct["n"])):
        ax.text(101, yi, f"{p:.1f} % (n = {fmt_int(n)})", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, ct["definition"], fontsize=8)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 20, 40, 60, 80, 100])  # échelle en pourcentage bornée à 100
    ax.set_xlabel("Part des vols (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8, bbox_to_anchor=(1, -0.32), ncol=2)
    ax.set_title("Distribution préliminaire des classes (seuil 15 min)")
    # n = vols distincts : la 1re définition Tunisair contient les deux autres
    n = int(ct["n"].iloc[0] + ct["n"].iloc[3] + ct["n"].iloc[4])
    footer(fig, "tunisair_zindi ; nycflights13 ; nycflights23", n,
           "n = vols distincts (définitions Tunisair emboîtées) ; cible Tunisair NON vérifiée comme retard à l'arrivée")
    d_status = ct["class_1_pct"].iloc[1] - ct["class_1_pct"].iloc[0]
    d_prefix = ct["class_1_pct"].iloc[2] - ct["class_1_pct"].iloc[1]
    interp = (" ; ".join(f"{r.definition} : {r.class_1_pct:.1f} % de classe 1" for r in ct.itertuples()) +
              f". Les jeux NYC sont déséquilibrés (environ 1 vol sur {100 / ct['class_1_pct'].iloc[4]:.1f} en retard en 2023). "
              f"Pour Tunisair, retenir uniquement les vols ATA modifie la part de classe 1 de {d_status:+.1f} points, "
              f"alors que le filtre préfixe/route ne la modifie que de {d_prefix:+.1f} point : c'est le traitement des "
              "statuts SCH/DEL qui détermine la cible.")
    return save_figure(fig, "F15_distribution_classes", "comparison", "Distribution préliminaire des classes",
                       "tunisair_zindi+nycflights13+nycflights23", n, interp,
                       "Classe Tunisair construite sur `target` dont la nature est incertaine ; "
                       "filtres exploratoires non appliqués aux données."), ct


# ------------------------------------------------------------------ F16 géographie
def _label_spread(ax, ap, codes, min_deg):
    """Étiquette les aéroports principaux en évitant les superpositions."""
    placed = []
    for code in codes:
        x, y = ap.loc[code, "longitude_deg"], ap.loc[code, "latitude_deg"]
        if all(abs(x - px) > min_deg or abs(y - py) > min_deg for px, py in placed):
            ax.annotate(code, (x, y), fontsize=7, color="#191919", xytext=(3, 3), textcoords="offset points")
            placed.append((x, y))


def fig_geography(dfs) -> dict:
    setup_style()
    ap = load_ourairports()
    ap = ap[ap["iata_code"].notna()].drop_duplicates("iata_code").set_index("iata_code")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    txt, n = [], 0
    for ax, k, title in [(axes[0], "tunisair", "Réseau Tunisair (aéroports desservis)"),
                         (axes[1], "nyc13", "Destinations au départ de New York — 2013"),
                         (axes[2], "nyc23", "Destinations au départ de New York — 2023")]:
        d = dfs[k]
        o, de = SPECS[k].origin_col, SPECS[k].dest_col
        cnt = pd.concat([d[o], d[de]]).value_counts()
        m = cnt[cnt.index.isin(ap.index)]
        miss = sorted(set(cnt.index) - set(m.index))
        g = ap.loc[m.index]
        ax.scatter(g["longitude_deg"], g["latitude_deg"], s=8 + 300 * np.sqrt(m / m.max()), color=SERIES[k],
                   alpha=0.55, edgecolor="white", linewidth=0.6)
        _label_spread(ax, ap, list(m.head(12).index), 2.5 if k == "tunisair" else 4)
        n += len(d)
        txt.append(f"{LABEL[k]} : {len(m)} aéroports géolocalisés" +
                   (f", code(s) sans coordonnées dans l'instantané OurAirports : {', '.join(miss)}" if miss else ""))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitude (degrés)")
    axes[0].set_ylabel("Latitude (degrés)")
    fig.suptitle("Couverture géographique (taille du point ∝ racine du nombre de mouvements)", x=0.01, ha="left",
                 fontweight="bold")
    footer(fig, "tunisair_zindi ; nycflights13 ; nycflights23 ; coordonnées OurAirports", n, "projection lon/lat simple")
    return save_figure(fig, "F16_couverture_geographique", "comparison", "Couverture géographique des aéroports",
                       "+".join(SRC.values()) + "+ourairports", n, " ; ".join(txt) + ".",
                       "Pas de fond de carte (aucune donnée cartographique téléchargée) ; projection équirectangulaire ; "
                       "codes historiques absents de l'instantané OurAirports actuel.")


# ------------------------------------------------------------------ F17 comparaison
def comparison_table(dfs) -> pd.DataFrame:
    t = dfs["tunisair"]
    tr = t[t["split"] == "train"]
    ata = tr[tr["STATUS"] == "ATA"]
    rows = [{"dataset": "tunisair", "variable_retard": "target (nature inconnue)",
             "n_mesures": len(ata), "mediane_min": ata["x_target_min"].median(),
             "moyenne_min": ata["x_target_min"].mean(), "part_15_pct": pct((ata["x_target_min"] >= 15).sum(), len(ata)),
             "part_60_pct": pct((ata["x_target_min"] >= 60).sum(), len(ata)),
             "valeurs_negatives": int((ata["x_target_min"] < 0).sum())}]
    for k in ["nyc13", "nyc23"]:
        s = dfs[k]["arr_delay"].dropna()
        rows.append({"dataset": k, "variable_retard": "arr_delay", "n_mesures": len(s), "mediane_min": s.median(),
                     "moyenne_min": s.mean(), "part_15_pct": pct((s >= 15).sum(), len(s)),
                     "part_60_pct": pct((s >= 60).sum(), len(s)), "valeurs_negatives": int((s < 0).sum())})
    return pd.DataFrame(rows).round(2)


def fig_comparison(dfs) -> tuple[dict, pd.DataFrame]:
    setup_style()
    ct = comparison_table(dfs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    labels = [LABEL[k] for k in ct["dataset"]]
    colors = [SERIES[k] for k in ct["dataset"]]
    for ax, col, title in [(axes[0], "part_15_pct", "Part >= 15 min (%)"), (axes[1], "part_60_pct", "Part >= 60 min (%)")]:
        barh(ax, labels, list(ct[col]), color=colors, value_fmt=lambda v: f"{v:.1f} %")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Part des vols mesurés (%)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}"))
    fig.suptitle("Comparaison Tunisie / international — à lire avec prudence (définitions différentes)", x=0.01,
                 ha="left", fontweight="bold")
    footer(fig, "tunisair_zindi (Train, ATA) ; nycflights13 ; nycflights23", int(ct["n_mesures"].sum()),
           "Tunisair = target ; NYC = arr_delay")
    r = ct.set_index("dataset")
    interp = (f"Tunisair (vols ATA) : {r.loc['tunisair','part_15_pct']:.1f} % de target >= 15 min contre "
              f"{r.loc['nyc13','part_15_pct']:.1f} % (2013) et {r.loc['nyc23','part_15_pct']:.1f} % (2023) de retards à "
              f"l'arrivée >= 15 min à New York. Cet écart descriptif n'est PAS une comparaison à définition égale : "
              f"target n'est pas vérifié comme "
              f"retard à l'arrivée et ne contient aucune valeur négative ({int(r.loc['tunisair','valeurs_negatives'])}), "
              f"contre {fmt_int(int(r.loc['nyc23','valeurs_negatives']))} arrivées en avance en 2023 à NYC.")
    return save_figure(fig, "F17_comparaison_tunisie_international", "comparison",
                       "Comparaison des retards Tunisie / international", "tunisair_zindi+nycflights13+nycflights23",
                       int(ct["n_mesures"].sum()), interp,
                       "Périodes, réseaux, réglementations et définitions différents : comparaison indicative."), ct


# ------------------------------------------------------------------ F10 / F11 / F14 qualité
def fig_missing_pct(missing: pd.DataFrame) -> dict:
    setup_style()
    keys = list(missing["dataset"].unique())
    fig, axes = plt.subplots(1, len(keys), figsize=(13, 4.8))
    txt = []
    for ax, k in zip(axes, keys):
        m = missing[missing["dataset"] == k].sort_values("missing_pct")
        ax.barh(m["column"], m["missing_pct"], color=SERIES.get(k, SINGLE), height=0.7, edgecolor="white")
        for y, v in enumerate(m["missing_pct"]):
            ax.text(v + 0.05, y, f"{v:.2f} %", va="center", fontsize=7, color=TEXT2)
        ax.set_title(LABEL.get(k, k), fontsize=10)
        ax.set_xlabel("Valeurs manquantes (% des lignes)")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(m["missing_pct"].max() * 1.35, 1))
        top = m.iloc[-1]
        txt.append(f"{LABEL.get(k,k)} : maximum {top['column']} ({top['missing_pct']:.2f} %)")
    fig.suptitle("Pourcentage de valeurs manquantes par colonne (null + vide + espaces + marqueurs)", x=0.01,
                 ha="left", fontweight="bold")
    n = int(missing.groupby("dataset")["rows"].first().sum())
    footer(fig, " ; ".join(SRC.get(k, k) for k in keys), n)
    return save_figure(fig, "F10_valeurs_manquantes", "quality", "Valeurs manquantes par colonne",
                       "+".join(SRC.get(k, k) for k in keys), n, " ; ".join(txt) + ". Tunisair n'a de manquants "
                       "que sur target (fichier Test, structurel) ; NYC concentre les manquants sur les variables "
                       "post-départ des vols annulés.", "Colonnes techniques (source_file, source_row) exclues.")


def fig_missing_pattern(dfs) -> dict:
    setup_style()
    cols = ["dep_time", "dep_delay", "arr_time", "arr_delay", "air_time", "tailnum"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    txt, n = [], 0
    for ax, k in zip(axes, ["nyc13", "nyc23"]):
        d = dfs[k]
        n += len(d)
        m = d[cols].isna().groupby(d["x_date"].dt.month).mean().mul(100).T
        im = ax.imshow(m.values, aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=max(5, np.nanmax(m.values)))
        ax.set_yticks(range(len(cols)), cols)
        ax.set_xticks(range(12), [str(i) for i in range(1, 13)])
        ax.set_xlabel("Mois")
        ax.set_title(LABEL[k], fontsize=10)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(m.values):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 * np.nanmax(m.values) else "#191919")
        worst = m.loc["arr_delay"].idxmax()
        txt.append(f"{LABEL[k]} : arr_delay manquant maximal en mois {worst} ({m.loc['arr_delay'].max():.1f} %)")
        fig.colorbar(im, ax=ax, label="% manquant", shrink=0.8)
    fig.suptitle("Structure mensuelle des valeurs manquantes (variables sélectionnées)", x=0.01, ha="left",
                 fontweight="bold")
    footer(fig, "nycflights13 ; nycflights23", n)
    return save_figure(fig, "F11_motifs_manquants", "quality", "Motifs mensuels des valeurs manquantes",
                       "nycflights13+nycflights23", n, " ; ".join(txt) + ". Les colonnes dep_time, dep_delay, "
                       "arr_time, arr_delay et air_time manquent ensemble : manquement structurel lié aux "
                       "annulations, concentré sur des mois à perturbations (hiver, orages d'été).",
                       "Tunisair absent : aucun manquant hors target du fichier Test.")


def fig_delay_boxplots(dfs) -> dict:
    setup_style()
    t = dfs["tunisair"]
    data = [("Tunisair target (ATA)", t.loc[(t["split"] == "train") & (t["STATUS"] == "ATA"), "x_target_min"].dropna(),
             SERIES["tunisair"])]
    for k in ["nyc13", "nyc23"]:
        data.append((f"{LABEL[k]} arr_delay", dfs[k]["arr_delay"].dropna(), SERIES[k]))
        data.append((f"{LABEL[k]} dep_delay", dfs[k]["dep_delay"].dropna(), SERIES[k]))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bp = ax.boxplot([d[1] for d in data], vert=False, showfliers=False, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#191919", lw=1.5))
    for patch, (_, _, c) in zip(bp["boxes"], data):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax.set_yticks(range(1, len(data) + 1), [d[0] for d in data], fontsize=8)
    ax.axvline(15, color="#191919", ls="--", lw=1)
    ax.set_xlabel("Minutes (valeurs aberrantes masquées ; moustaches = 1,5 × IQR)")
    ax.set_title("Boîtes à moustaches des variables de retard")
    ax.grid(axis="y", visible=False)
    outl = []
    for name, s, _ in data:
        q1, q3 = s.quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        outl.append(f"{name} : médiane {s.median():.0f}, Q3 {q3:.0f}, {pct((s > hi).sum(), len(s)):.1f} % au-delà de la moustache")
    # n = nombre de vols distincts (arr_delay et dep_delay d'un même vol ne sont pas additionnés)
    n = int(len(data[0][1]) + sum(int((dfs[k]["dep_delay"].notna() | dfs[k]["arr_delay"].notna()).sum()) for k in ["nyc13", "nyc23"]))
    for yi, (name, s_, _) in enumerate(data, start=1):
        ax.text(ax.get_xlim()[1], yi, f" n = {fmt_int(len(s_))}", va="center", fontsize=7.5, color=TEXT2)
    footer(fig, "tunisair_zindi ; nycflights13 ; nycflights23", n,
           "n = vols distincts ; effectif par boîte à droite ; points aberrants non affichés mais conservés")
    return save_figure(fig, "F14_boxplots_retards", "quality", "Boîtes à moustaches des retards",
                       "tunisair_zindi+nycflights13+nycflights23", n, " ; ".join(outl) + ".",
                       "Les valeurs aberrantes (souvent réelles) sont masquées pour la lisibilité, pas supprimées.")
