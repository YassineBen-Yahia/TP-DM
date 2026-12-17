"""Figures de la Phase 3 : Analyse descriptive et tests statistiques (A01-A09).

Toutes les figures utilisent l'identité visuelle du projet (src/visualization.py),
calculent leurs annotations dynamiquement à partir des données réelles et sont
enregistrées en PNG (200 dpi) + SVG dans figures/analysis/ et results/figure_registry.csv.
"""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .descriptive_analysis import (
    DATASET_META,
    MONTH_FR,
    compute_dow_hour_heatmap,
)
from .visualization import (
    SERIES,
    SINGLE,
    TEXT,
    TEXT2,
    fmt_int,
    footer,
    save_figure,
    setup_style,
    thousands,
)

FOLDER = "analysis"


def _label(k: str) -> str:
    return DATASET_META[k]["label_fr"]


# ------------------------------------------------------------------ A01
def fig_A01_delay_distributions(dfs: dict[str, pd.DataFrame], global_summary: pd.DataFrame) -> dict:
    setup_style()
    keys = ["tunisair", "nyc13", "nyc23"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    parts = []
    for ax, k in zip(axes, keys):
        d = dfs[k]["delay_min"]
        row = global_summary.loc[global_summary["dataset"] == k].iloc[0]
        clipped = d.clip(-30, 180)
        bins = np.arange(-30, 185, 5)
        ax.hist(clipped, bins=bins, color=SERIES[k], alpha=0.82, edgecolor="white", linewidth=0.5)
        ax.axvline(15, color="#d63031", ls="--", lw=1.4, label="Seuil 15 min")
        ax.axvline(row["median_min"], color=TEXT, ls="-", lw=1.3, label=f"Médiane : {row['median_min']:.0f} min")
        ax.axvline(row["p90_min"], color="#6c5ce7", ls=":", lw=1.4, label=f"P90 : {row['p90_min']:.0f} min")
        ax.set_title(f"{_label(k)}\n(≥15 min : {row['delay_rate_15_pct']:.1f} %)", fontsize=10)
        ax.set_xlabel("Retard (min, borné à [-30, 180])")
        ax.yaxis.set_major_formatter(thousands)
        ax.legend(fontsize=7.8, loc="upper right")
        parts.append(f"{_label(k)} : médiane {row['median_min']:.0f} min, P90 {row['p90_min']:.0f} min, ≥15 min = {row['delay_rate_15_pct']:.1f} %")
    axes[0].set_ylabel("Nombre de vols")
    fig.suptitle("Distribution des retards sur les jeux nettoyés", x=0.01, ha="left", fontweight="bold")
    n = sum(len(dfs[k]) for k in keys)
    footer(fig, "data/processed/{tunisair,nyc13,nyc23}_clean.parquet", n,
           "Tunisair : nature du retard (départ/arrivée) non documentée par Zindi.")
    interp = "Distributions fortement asymétriques à droite — " + " ; ".join(parts) + "."
    return save_figure(
        fig, "A01_distributions_retards_propres", FOLDER,
        "Distribution des retards sur les jeux nettoyés",
        "tunisair+nyc13+nyc23", n, interp,
        "Queues extrêmes tronquées à 180 min pour la lisibilité ; le retard Tunisair n'est pas garanti comme retard d'arrivée.",
    )


# ------------------------------------------------------------------ A02
def fig_A02_monthly_seasonality(temporal: dict[str, pd.DataFrame]) -> dict:
    setup_style()
    m = temporal["monthly"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    months = list(range(1, 13))
    peaks = []
    for k in ["tunisair", "nyc13", "nyc23"]:
        sub = m[m["dataset"] == k].sort_values("month")
        a1.plot(sub["month"], sub["delay_rate_pct"], marker="o", lw=2.2, color=SERIES[k], label=_label(k))
        a2.plot(sub["month"], sub["n_flights"], marker="s", lw=1.8, color=SERIES[k], alpha=0.85, label=_label(k))
        p = sub.loc[sub["delay_rate_pct"].idxmax()]
        l = sub.loc[sub["delay_rate_pct"].idxmin()]
        peaks.append(f"{_label(k)} : pic en {MONTH_FR[int(p['month'])]} ({p['delay_rate_pct']:.1f} %), creux en {MONTH_FR[int(l['month'])]} ({l['delay_rate_pct']:.1f} %)")
    a1.set_ylabel("Vols en retard ≥ 15 min (%)")
    a1.set_title("Saisonnalité mensuelle : taux de retard (haut) et volume de vols (bas)")
    a1.legend(ncol=3, loc="upper left", fontsize=9)
    a1.set_ylim(0, m["delay_rate_pct"].max() * 1.18)

    a2.set_ylabel("Volume mensuel de vols")
    a2.set_xlabel("Mois")
    a2.set_xticks(months, [MONTH_FR[i] for i in months])
    a2.yaxis.set_major_formatter(thousands)
    n = int(m["n_flights"].sum())
    footer(fig, "Jeux nettoyés (tunisair, nyc13, nyc23)", n,
           "Tunisair agrège 3 années (2016-2018) ; NYC couvre 1 année par jeu.")
    interp = "Forte saisonnalité estivale commune aux trois jeux — " + " | ".join(peaks) + "."
    return save_figure(
        fig, "A02_saisonnalite_mensuelle_retards", FOLDER,
        "Saisonnalité mensuelle des retards et volumes",
        "tunisair+nyc13+nyc23", n, interp,
        "Les volumes mensuels Tunisair cumulent 2016-2018, contrairement aux jeux NYC annuels.",
    )


# ------------------------------------------------------------------ A03
def fig_A03_hourly_snowball(temporal: dict[str, pd.DataFrame]) -> dict:
    setup_style()
    hr = temporal["hourly"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    notes = []
    for k in ["tunisair", "nyc13", "nyc23"]:
        sub = hr[(hr["dataset"] == k) & (hr["n_flights"] >= 100)].sort_values("sched_dep_hour")
        a1.plot(sub["sched_dep_hour"], sub["delay_rate_pct"], marker="o", ms=4, lw=2.1, color=SERIES[k], label=_label(k))
        a2.plot(sub["sched_dep_hour"], sub["mean_delay_min"], marker="o", ms=4, lw=2.1, color=SERIES[k], label=_label(k))
        r_am = sub[sub["sched_dep_hour"].between(6, 8)]["delay_rate_pct"].mean()
        r_pm = sub[sub["sched_dep_hour"].between(18, 21)]["delay_rate_pct"].mean()
        notes.append(f"{_label(k)} : {r_am:.1f} % (6-8h) → {r_pm:.1f} % (18-21h)")
    a1.set_title("Taux de retard ≥ 15 min selon l'heure de départ")
    a1.set_xlabel("Heure de départ programmée (heure locale)")
    a1.set_ylabel("Vols en retard ≥ 15 min (%)")
    a1.set_xticks(range(0, 24, 2))
    a1.legend(fontsize=8.5, loc="upper left")

    a2.set_title("Retard moyen selon l'heure de départ")
    a2.set_xlabel("Heure de départ programmée (heure locale)")
    a2.set_ylabel("Retard moyen (minutes)")
    a2.set_xticks(range(0, 24, 2))
    a2.axhline(0, color=TEXT2, lw=0.8, ls="--")

    fig.suptitle("Effet « boule de neige » : propagation des retards au fil de la journée", x=0.01, ha="left", fontweight="bold")
    n = int(hr["n_flights"].sum())
    footer(fig, "Jeux nettoyés (heures avec n ≥ 100 vols)", n)
    interp = "Propagation cumulative nette en journée — " + " ; ".join(notes) + "."
    return save_figure(
        fig, "A03_effet_boule_de_neige_horaire", FOLDER,
        "Effet boule de neige : taux et durée de retard par heure de départ",
        "tunisair+nyc13+nyc23", n, interp,
        "Les créneaux nocturnes comptant moins de 100 vols sont masqués pour éviter le bruit d'échantillonnage.",
    )


# ------------------------------------------------------------------ A04
def fig_A04_dow_hour_heatmaps(dfs: dict[str, pd.DataFrame]) -> dict:
    setup_style()
    keys = ["tunisair", "nyc13", "nyc23"]
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.2))
    summary_parts = []
    for ax, k in zip(axes, keys):
        piv = compute_dow_hour_heatmap(dfs[k], min_count=15)
        vmax = float(np.nanpercentile(piv.values, 98)) if np.isfinite(piv.values).any() else 50.0
        im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(vmax, 35))
        ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_xticks(range(len(piv.columns)), [f"{int(h):02d}h" for h in piv.columns], fontsize=8)
        ax.set_title(f"{_label(k)} — Taux de retard ≥ 15 min (%)", fontsize=10)
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cbar.set_label("% retard", fontsize=8)
        if np.isfinite(piv.values).any():
            idx = np.unravel_index(int(np.nanargmax(piv.values)), piv.shape)
            summary_parts.append(f"{_label(k)} : max {piv.index[idx[0]]} {int(piv.columns[idx[1]]):02d}h ({piv.values[idx]:.1f} %)")
    axes[-1].set_xlabel("Heure de départ programmée (heure locale)")
    fig.suptitle("Cartographie Jour × Heure du risque de retard", x=0.01, ha="left", fontweight="bold")
    n = sum(len(dfs[k]) for k in keys)
    footer(fig, "Jeux nettoyés (cellules avec n ≥ 15 vols)", n)
    interp = "Créneaux critiques identifiés — " + " ; ".join(summary_parts) + "."
    return save_figure(
        fig, "A04_heatmaps_jour_heure", FOLDER,
        "Cartographie Jour × Heure du taux de retard",
        "tunisair+nyc13+nyc23", n, interp,
        "Cellules blanches : moins de 15 vols observés sur ce créneau.",
    )


# ------------------------------------------------------------------ A05
def fig_A05_airlines_nyc(operational: dict[str, pd.DataFrame], tunisair_df: pd.DataFrame) -> dict:
    setup_style()
    al = operational["airlines"]
    al13 = al[(al["dataset"] == "nyc13") & (al["n_flights"] >= 500)].set_index("airline_code")
    al23 = al[(al["dataset"] == "nyc23") & (al["n_flights"] >= 500)].set_index("airline_code")
    common = sorted(set(al13.index) | set(al23.index),
                    key=lambda c: al23.loc[c, "delay_rate_pct"] if c in al23.index else al13.loc[c, "delay_rate_pct"],
                    reverse=True)
    y = np.arange(len(common))
    h = 0.38
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.55, 1]})

    # Left: NYC airlines 2013 vs 2023
    v13 = [al13.loc[c, "delay_rate_pct"] if c in al13.index else np.nan for c in common]
    v23 = [al23.loc[c, "delay_rate_pct"] if c in al23.index else np.nan for c in common]
    labels = [
        f"{c} — {(al23.loc[c, 'airline_name'] if c in al23.index else al13.loc[c, 'airline_name']).replace(' Inc.', '').replace(' Co.', '')}"
        for c in common
    ]
    a1.barh(y + h / 2, [0 if np.isnan(v) else v for v in v13], height=h, color=SERIES["nyc13"], label="NYC 2013", alpha=0.88)
    a1.barh(y - h / 2, [0 if np.isnan(v) else v for v in v23], height=h, color=SERIES["nyc23"], label="NYC 2023", alpha=0.92)
    a1.set_yticks(y, labels, fontsize=8.5)
    a1.invert_yaxis()
    a1.set_xlabel("Taux de retard à l'arrivée ≥ 15 min (%)")
    a1.set_title("Compagnies NYC (2013 vs 2023, n ≥ 500)", fontsize=10.5)
    a1.grid(axis="y", visible=False)
    a1.legend(loc="lower right")
    for yi, b in zip(y, v23):
        if not np.isnan(b):
            a1.text(b + 0.4, yi - h / 2, f"{b:.1f} %", va="center", fontsize=7.5, color=TEXT2)
    a1.set_xlim(0, max(v for v in v13 + v23 if not np.isnan(v)) * 1.16)

    # Right: Tunisair year-by-year evolution (2016-2018)
    tu_yr = (
        tunisair_df.groupby("year")
        .agg(
            n_flights=("is_late", "size"),
            delay_rate_pct=("is_late", lambda s: float(s.mean() * 100.0)),
            mean_delay_min=("delay_min", "mean"),
        )
        .sort_index()
    )
    x_tu = np.arange(len(tu_yr))
    a2.bar(x_tu, tu_yr["delay_rate_pct"], color=SERIES["tunisair"], width=0.52, alpha=0.92)
    a2.plot(x_tu, tu_yr["delay_rate_pct"], color=TEXT, marker="o", lw=1.4, ms=5)
    a2.set_xticks(x_tu, [str(int(yr)) for yr in tu_yr.index], fontsize=9.5)
    a2.set_xlabel("Année")
    a2.set_ylabel("Vols en retard ≥ 15 min (%)")
    a2.set_title("Tunisair — Évolution annuelle (2016–2018)", fontsize=10.5)
    a2.set_ylim(0, tu_yr["delay_rate_pct"].max() * 1.22)
    for xi, (_, r) in zip(x_tu, tu_yr.iterrows()):
        a2.text(
            xi, r["delay_rate_pct"] + 2.0,
            f"{r['delay_rate_pct']:.1f} %",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT,
        )
        a2.text(
            xi, r["delay_rate_pct"] * 0.5,
            f"n = {fmt_int(int(r['n_flights']))}\nmoy. {r['mean_delay_min']:.1f} min",
            ha="center", va="center", fontsize=8, color="white", fontweight="bold",
        )

    fig.suptitle("Performance des compagnies NYC (2013 vs 2023) et évolution annuelle Tunisair", x=0.01, ha="left", fontweight="bold")
    n = int(al13["n_flights"].sum() + al23["n_flights"].sum() + len(tunisair_df))
    worst23 = al23["delay_rate_pct"].idxmax()
    best23 = al23["delay_rate_pct"].idxmin()
    tu16 = float(tu_yr.loc[2016, "delay_rate_pct"])
    tu18 = float(tu_yr.loc[2018, "delay_rate_pct"])
    footer(fig, "nyc13_clean + nyc23_clean (n ≥ 500/comp.) + tunisair_clean (2016–2018)", n)
    interp = (f"À New York en 2023, l'écart entre compagnies atteint {al23.loc[worst23, 'delay_rate_pct'] - al23.loc[best23, 'delay_rate_pct']:.1f} points "
              f"({worst23} {al23.loc[worst23, 'delay_rate_pct']:.1f} % vs {best23} {al23.loc[best23, 'delay_rate_pct']:.1f} %). "
              f"Chez Tunisair, le taux de retard progresse de {tu16:.1f} % en 2016 à {tu18:.1f} % en 2018 (+{tu18 - tu16:.1f} pts).")
    return save_figure(
        fig, "A05_compagnies_nyc_evolution", FOLDER,
        "Performance des compagnies NYC (2013 vs 2023) et évolution annuelle Tunisair (2016–2018)",
        "nyc13+nyc23+tunisair", n, interp,
        "Certaines compagnies NYC de 2013 ont fusionné ou disparu avant 2023 ; pour Tunisair, la nature du retard (départ/arrivée) n'est pas documentée par Zindi.",
    )


# ------------------------------------------------------------------ A06
def fig_A06_airports_and_routes(operational: dict[str, pd.DataFrame]) -> dict:
    setup_style()
    routes = operational["routes"]
    r_nyc = routes[(routes["dataset"] == "nyc23") & (routes["n_flights"] >= 500)].sort_values("delay_rate_pct", ascending=False).head(10)
    r_tun = routes[(routes["dataset"] == "tunisair") & (routes["n_flights"] >= 200)].sort_values("delay_rate_pct", ascending=False).head(10)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    y1 = np.arange(len(r_nyc))
    a1.barh(y1, r_nyc["delay_rate_pct"], color=SERIES["nyc23"], height=0.72)
    a1.set_yticks(y1, [f"{r} (n={fmt_int(int(nv))})" for r, nv in zip(r_nyc["route"], r_nyc["n_flights"])], fontsize=8.5)
    a1.invert_yaxis()
    a1.set_xlabel("Taux de retard ≥ 15 min (%)")
    a1.set_title("NYC 2023 — Top 10 routes les plus retardées (n ≥ 500)")
    a1.grid(axis="y", visible=False)
    for yi, v in zip(y1, r_nyc["delay_rate_pct"]):
        a1.text(v + 0.5, yi, f"{v:.1f} %", va="center", fontsize=8, color=TEXT2)
    a1.set_xlim(0, r_nyc["delay_rate_pct"].max() * 1.18)

    y2 = np.arange(len(r_tun))
    a2.barh(y2, r_tun["delay_rate_pct"], color=SERIES["tunisair"], height=0.72)
    a2.set_yticks(y2, [f"{r} (n={fmt_int(int(nv))})" for r, nv in zip(r_tun["route"], r_tun["n_flights"])], fontsize=8.5)
    a2.invert_yaxis()
    a2.set_xlabel("Taux de retard ≥ 15 min (%)")
    a2.set_title("Tunisair — Top 10 routes les plus retardées (n ≥ 200)")
    a2.grid(axis="y", visible=False)
    for yi, v in zip(y2, r_tun["delay_rate_pct"]):
        a2.text(v + 0.6, yi, f"{v:.1f} %", va="center", fontsize=8, color=TEXT2)
    a2.set_xlim(0, r_tun["delay_rate_pct"].max() * 1.18)

    fig.suptitle("Routes commerciales les plus exposées aux retards", x=0.01, ha="left", fontweight="bold")
    n = int(r_nyc["n_flights"].sum() + r_tun["n_flights"].sum())
    footer(fig, "nyc23_clean (n ≥ 500/route) et tunisair_clean (n ≥ 200/route)", n)
    interp = (f"Route la plus exposée NYC 2023 : {r_nyc.iloc[0]['route']} ({r_nyc.iloc[0]['delay_rate_pct']:.1f} %) ; "
              f"Tunisair : {r_tun.iloc[0]['route']} ({r_tun.iloc[0]['delay_rate_pct']:.1f} %).")
    return save_figure(
        fig, "A06_routes_critiques", FOLDER,
        "Top 10 des routes les plus exposées aux retards (NYC 2023 et Tunisair)",
        "nyc23+tunisair", n, interp,
        "Filtrage sur un volume minimal par route afin d'écarter les taux extrêmes sur petits effectifs.",
    )


# ------------------------------------------------------------------ A07
def fig_A07_distance_duration_propagation(dfs: dict[str, pd.DataFrame]) -> dict:
    setup_style()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.8, 4.1))

    # 1. NYC 2023 distance buckets
    n23 = dfs["nyc23"].copy()
    n23["dist_bin"] = pd.cut(n23["distance_miles"], bins=[0, 400, 800, 1200, 2000, 6000],
                             labels=["<400", "400-800", "800-1200", "1200-2000", ">2000"])
    g1 = n23.groupby("dist_bin", observed=False)["is_late"].mean() * 100
    a1.bar(g1.index.astype(str), g1.values, color=SERIES["nyc23"], width=0.62)
    a1.set_title("NYC 2023 : retard par distance (miles)", fontsize=9.8)
    a1.set_ylabel("Taux de retard ≥ 15 min (%)")
    a1.set_xlabel("Distance (miles)")
    for i, v in enumerate(g1.values):
        a1.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT2)
    a1.set_ylim(0, max(g1.values) * 1.2)

    # 2. Tunisair duration buckets
    tu = dfs["tunisair"].copy()
    tu["dur_bin"] = pd.cut(tu["sched_duration_min"], bins=[0, 90, 150, 210, 300, 2000],
                           labels=["<90m", "90-150m", "150-210m", "210-300m", ">300m"])
    g2 = tu.groupby("dur_bin", observed=False)["is_late"].mean() * 100
    a2.bar(g2.index.astype(str), g2.values, color=SERIES["tunisair"], width=0.62)
    a2.set_title("Tunisair : retard par durée programmée", fontsize=9.8)
    a2.set_xlabel("Durée programmée")
    for i, v in enumerate(g2.values):
        a2.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT2)
    a2.set_ylim(0, max(g2.values) * 1.2)

    # 3. Propagation dep_delay -> arr_delay (NYC 2023 hexbin / sample scatter)
    samp = n23.sample(n=min(15000, len(n23)), random_state=42)
    corr = float(n23["dep_delay_min"].corr(n23["arr_delay_min"]))
    a3.scatter(samp["dep_delay_min"].clip(-30, 300), samp["arr_delay_min"].clip(-50, 300),
               s=4, alpha=0.18, color=SERIES["nyc23"], edgecolors="none")
    a3.plot([-30, 300], [-30, 300], color="#d63031", ls="--", lw=1.2, label="y = x")
    a3.set_title(f"NYC 2023 : départ vs arrivée (r = {corr:.3f})", fontsize=9.8)
    a3.set_xlabel("Retard au départ (min)")
    a3.set_ylabel("Retard à l'arrivée (min)")
    a3.legend(fontsize=8)

    fig.suptitle("Effet de la distance/durée et transmission départ → arrivée", x=0.01, ha="left", fontweight="bold")
    n = len(n23) + len(tu)
    footer(fig, "nyc23_clean + tunisair_clean", n)
    interp = (f"Dans NYC 2023, la corrélation entre retard au départ et retard à l'arrivée atteint r = {corr:.3f}, "
              f"confirmant qu'un retard au décollage se rattrape rarement en vol.")
    return save_figure(
        fig, "A07_distance_duree_propagation", FOLDER,
        "Effet de la distance/durée et transmission du retard départ → arrivée",
        "nyc23+tunisair", n, interp,
        "Le retard au départ n'est pas disponible avant le départ (variable explicative a posteriori, non utilisable en prédiction H-1).",
    )


# ------------------------------------------------------------------ A08
def fig_A08_weather_impact(
    nyc23_weather: pd.DataFrame,
    weather_match_pct: float | None = None,
) -> dict:
    """Impact de la visibilité, des précipitations et du vent sur les retards (NYC 2023)."""
    setup_style()
    cols = ["visib", "precip", "wind_speed", "delay_min", "is_late"]
    sub = nyc23_weather[cols].dropna().copy()
    n = len(sub)
    baseline_rate = float(sub["is_late"].mean() * 100.0)

    specs = [
        (
            "Visibilité au départ (miles)",
            pd.cut(
                sub["visib"],
                bins=[-1.0, 2.0, 5.0, 9.99, 11.0],
                labels=["≤ 2 mi", "2–5 mi", "5–9 mi", "10 mi\n(optimale)"],
            ),
            ["#d63031", "#e17055", "#f4a261", SERIES["nyc23"]],
        ),
        (
            "Précipitations horaires (pouces/h)",
            pd.cut(
                sub["precip"],
                bins=[-1.0, 0.0, 0.05, 100.0],
                labels=["Aucune\n(0)", "Légère\n(≤ 0,05)", "Mod. / Forte\n(> 0,05)"],
            ),
            [SERIES["nyc23"], "#f4a261", "#d63031"],
        ),
        (
            "Vitesse du vent au départ (mph)",
            pd.cut(
                sub["wind_speed"],
                bins=[-1.0, 9.999, 15.0, 20.0, 200.0],
                labels=["< 10", "10–15", "15–20", "> 20"],
            ),
            [SERIES["nyc23"], "#55c7a8", "#f4a261", "#d63031"],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), sharey=True)
    summary_bits: list[str] = []

    for idx, (ax, (title, cat, colors)) in enumerate(zip(axes, specs)):
        grp = (
            sub.groupby(cat, observed=False)
            .agg(
                n=("is_late", "size"),
                rate=("is_late", lambda s: float(s.mean() * 100.0)),
                mean_delay=("delay_min", "mean"),
            )
            .reset_index()
        )
        x = np.arange(len(grp))
        bars = ax.bar(x, grp["rate"], width=0.62, color=colors, edgecolor="white", linewidth=1.0)
        ax.axhline(
            baseline_rate,
            color=TEXT2,
            ls="--",
            lw=1.1,
            zorder=1,
            label=f"Moyenne NYC 2023 ({baseline_rate:.1f} %)" if idx == 0 else None,
        )
        for xi, row in grp.iterrows():
            r_val = row["rate"]
            m_val = row["mean_delay"]
            sign = "+" if m_val >= 0 else "−"
            ax.text(
                xi,
                r_val + 1.2,
                f"{r_val:.1f} %\n({sign}{abs(m_val):.1f} min)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEXT,
                linespacing=1.15,
                zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
            )
        tick_labels = [
            f"{lbl}\n(n={fmt_int(int(cnt))})"
            for lbl, cnt in zip(grp.iloc[:, 0], grp["n"])
        ]
        ax.set_xticks(x, tick_labels, fontsize=8.3)
        ax.set_title(title, fontsize=10.2)
        ax.grid(axis="x", visible=False)
        if idx == 0:
            ax.set_ylabel("Vols en retard ≥ 15 min (%)")
            ax.legend(fontsize=8.0, loc="upper right")

        best = grp.loc[grp["rate"].idxmin()]
        worst = grp.loc[grp["rate"].idxmax()]
        summary_bits.append(
            f"{title.split(' (')[0]} : {best['rate']:.1f} % → {worst['rate']:.1f} %"
        )

    axes[0].set_ylim(0, 52)
    fig.suptitle(
        "Impact des conditions météorologiques au départ sur les retards (NYC 2023)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    match_note = (
        f"Appariement horaire : {weather_match_pct:.2f} % — "
        if weather_match_pct is not None
        else ""
    )
    footer(
        fig,
        "nyc23_clean.parquet + weather.csv (BTS 2023)",
        n,
        f"{match_note}vols complets sur visibilité, précipitations et vent. Entre parenthèses : retard moyen à l'arrivée.",
    )
    interp = "Dégradation nette de la ponctualité par mauvais temps — " + " ; ".join(summary_bits) + "."
    return save_figure(
        fig,
        "A08_impact_meteo_nyc23",
        FOLDER,
        "Impact des conditions météorologiques au départ sur les retards (NYC 2023)",
        "nyc23_weather",
        n,
        interp,
        "Météo observée uniquement à l'aéroport de départ (JFK, LGA, EWR) ; la météo à destination n'est pas incluse.",
    )


# ------------------------------------------------------------------ A09
def fig_A09_correlations_and_effect_sizes(stat_tests: pd.DataFrame) -> dict:
    setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: Cramér's V for categorical/temporal factors
    chi = stat_tests[stat_tests["test"] == "Chi-2 (indépendance)"].copy()
    factors = ["sched_dep_hour", "month", "airline_code", "origin_airport", "dow"]
    fac_labels = {
        "sched_dep_hour": "Heure départ",
        "month": "Mois",
        "airline_code": "Compagnie",
        "origin_airport": "Aéroport origine",
        "dow": "Jour semaine",
    }
    x = np.arange(len(factors))
    w = 0.26
    for i, k in enumerate(["tunisair", "nyc13", "nyc23"]):
        sub = chi[chi["dataset"] == k].set_index("variable")
        vals = [sub.loc[f, "effect_size"] if f in sub.index else 0.0 for f in factors]
        a1.bar(x + (i - 1) * w, vals, width=w, color=SERIES[k], label=_label(k))
    a1.set_xticks(x, [fac_labels[f] for f in factors], rotation=15, ha="right")
    a1.set_ylabel("V de Cramér (taille d'effet)")
    a1.set_title("Force d'association avec le retard ≥ 15 min (Chi-2)")
    a1.legend(fontsize=8.2)

    # Right: Spearman correlations NYC 2023 (pre-departure + weather)
    sp = stat_tests[
        stat_tests["dataset"].isin(["nyc23", "nyc23_weather"])
        & stat_tests["test"].str.startswith("Spearman")
        & (stat_tests["variable"] != "dep_delay_min")
    ].copy()
    sp = sp.sort_values("statistic")
    colors = ["#d63031" if v > 0 else "#0984e3" for v in sp["statistic"]]
    y = np.arange(len(sp))
    a2.barh(y, sp["statistic"], color=colors, height=0.68)
    a2.axvline(0, color=TEXT, lw=0.9)
    a2.set_yticks(y, sp["variable"], fontsize=8.8)
    a2.set_xlabel("Corrélation de rang de Spearman (rho)")
    a2.set_title("NYC 2023 : corrélations pré-départ avec le retard d'arrivée")
    a2.grid(axis="y", visible=False)
    for yi, v in zip(y, sp["statistic"]):
        offset = 0.006 if v >= 0 else -0.006
        ha = "left" if v >= 0 else "right"
        a2.text(v + offset, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=8, color=TEXT2)
    lim = max(abs(sp["statistic"]).max() * 1.32, 0.25)
    a2.set_xlim(-lim, lim)

    fig.suptitle("Hiérarchie des facteurs explicatifs (tests statistiques)", x=0.01, ha="left", fontweight="bold")
    footer(fig, "Tests Chi-2 (V de Cramér) et Spearman sur jeux nettoyés", int(len(stat_tests)),
           "Toutes les p-valeurs principales sont < 0,001.")
    top_f = chi[chi["dataset"] == "nyc23"].sort_values("effect_size", ascending=False).iloc[0]
    interp = (f"Pour NYC 2023, le facteur catégoriel/temporel le plus discriminant est {top_f['variable']} "
              f"(V de Cramér = {top_f['effect_size']:.3f}), suivi des effets saisonniers et météo.")
    return save_figure(
        fig, "A09_correlations_taille_effet", FOLDER,
        "Hiérarchie des facteurs explicatifs (V de Cramér et corrélations de Spearman)",
        "tunisair+nyc13+nyc23", int(len(stat_tests)), interp,
        "La variable dep_delay_min est exclue du panneau droit car elle n'est pas connue une heure avant le départ.",
    )


def generate_all_analysis_figures(desc_res: dict[str, Any]) -> list[dict]:
    """Génère les 9 figures de la Phase 3 et retourne leurs entrées de registre."""
    dfs = desc_res["dfs"]
    rows = [
        fig_A01_delay_distributions(dfs, desc_res["global_summary"]),
        fig_A02_monthly_seasonality(desc_res["temporal"]),
        fig_A03_hourly_snowball(desc_res["temporal"]),
        fig_A04_dow_hour_heatmaps(dfs),
        fig_A05_airlines_nyc(desc_res["operational"], dfs["tunisair"]),
        fig_A06_airports_and_routes(desc_res["operational"]),
        fig_A07_distance_duration_propagation(dfs),
        fig_A08_weather_impact(desc_res["nyc23_weather"], desc_res.get("weather_match_pct")),
        fig_A09_correlations_and_effect_sizes(desc_res["stat_tests"]),
    ]
    return rows
