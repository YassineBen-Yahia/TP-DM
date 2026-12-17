"""Phase 3 — Analyse descriptive et tests statistiques.

Calcule les statistiques univariées, profils temporels (mois, jour, heure),
profils opérationnels (compagnies, aéroports, routes) et tests d'hypothèses
(Chi-2 + V de Cramér, Kruskal-Wallis, Spearman) sur les jeux nettoyés dans
data/processed/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_META: dict[str, dict[str, str]] = {
    "tunisair": {
        "file": "tunisair_clean.parquet",
        "label_fr": "Tunisair (2016-2018)",
        "delay_col": "delay_min_unspecified",
        "target_col": "is_delayed_15_unspecified",
        "size_col": "sched_duration_min",
        "size_label": "Durée programmée (min)",
    },
    "nyc13": {
        "file": "nyc13_clean.parquet",
        "label_fr": "NYC 2013 (BTS)",
        "delay_col": "arr_delay_min",
        "target_col": "class",
        "size_col": "distance_miles",
        "size_label": "Distance (miles)",
    },
    "nyc23": {
        "file": "nyc23_clean.parquet",
        "label_fr": "NYC 2023 (BTS)",
        "delay_col": "arr_delay_min",
        "target_col": "class",
        "size_col": "distance_miles",
        "size_label": "Distance (miles)",
    },
}

DOW_FR = {
    0: "Lun",
    1: "Mar",
    2: "Mer",
    3: "Jeu",
    4: "Ven",
    5: "Sam",
    6: "Dim",
}

MONTH_FR = {
    1: "Jan", 2: "Fév", 3: "Mar", 4: "Avr", 5: "Mai", 6: "Juin",
    7: "Juil", 8: "Août", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Déc",
}


def load_clean_datasets(root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Charge les trois jeux nettoyés et ajoute les colonnes analytiques dérivées."""
    processed = root / "data" / "processed"
    dfs: dict[str, pd.DataFrame] = {}
    for key, meta in DATASET_META.items():
        path = processed / meta["file"]
        if not path.exists():
            raise FileNotFoundError(f"Jeu nettoyé introuvable : {path}. Exécuter scripts/clean_data.py.")
        df = pd.read_parquet(path).copy()
        df["delay_min"] = df[meta["delay_col"]].astype(float)
        df["is_late"] = df[meta["target_col"]].astype(int)
        df["dow"] = df["flight_date"].dt.day_of_week.astype(int)
        df["dow_fr"] = df["dow"].map(DOW_FR)
        df["is_weekend"] = (df["dow"] >= 5).astype(int)
        df["route"] = df["origin_airport"].astype(str) + "-" + df["dest_airport"].astype(str)
        hour = df["sched_dep_hour"].astype(int)
        df["time_slot"] = pd.cut(
            hour,
            bins=[-1, 5, 11, 17, 21, 24],
            labels=["Nuit (00-05h)", "Matin (06-11h)", "Après-midi (12-17h)", "Soirée (18-21h)", "Tardif (22-23h)"],
        )
        dfs[key] = df
    return dfs


def load_airlines_lookup(year: int, root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Retourne un dictionnaire code IATA -> nom complet pour nycflights13/23."""
    if year == 2013:
        p = root / "data" / "raw" / "international" / "nycflights13" / "airlines.csv"
    else:
        p = root / "data" / "raw" / "international" / "nycflights23" / "converted_csv" / "airlines.csv"
    if not p.exists():
        return {}
    al = pd.read_csv(p)
    return dict(zip(al["carrier"].astype(str), al["name"].astype(str)))


def enrich_nyc_with_weather(df: pd.DataFrame, year: int, root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, float]:
    """Joint les observations météo horaires BTS sur (origin_airport, year, month, day, sched_dep_hour)."""
    if year == 2013:
        wpath = root / "data" / "raw" / "international" / "nycflights13" / "weather.csv"
    else:
        wpath = root / "data" / "raw" / "international" / "nycflights23" / "converted_csv" / "weather.csv"
    w = pd.read_csv(wpath)
    weather_cols = ["temp", "dewp", "humid", "wind_dir", "wind_speed", "wind_gust", "precip", "pressure", "visib"]
    w = w[["origin", "year", "month", "day", "hour"] + [c for c in weather_cols if c in w.columns]].copy()
    w = w.drop_duplicates(subset=["origin", "year", "month", "day", "hour"])

    # Élimine les rafales aberrantes (> 150 mph, artefact connu dans nycflights)
    if "wind_speed" in w.columns:
        w.loc[w["wind_speed"] > 150, "wind_speed"] = np.nan

    left = df.copy()
    left["_w_year"] = left["year"].astype(int)
    left["_w_month"] = left["month"].astype(int)
    left["_w_day"] = left["day"].astype(int)
    left["_w_hour"] = left["sched_dep_hour"].astype(int)

    merged = left.merge(
        w,
        how="left",
        left_on=["origin_airport", "_w_year", "_w_month", "_w_day", "_w_hour"],
        right_on=["origin", "year", "month", "day", "hour"],
        suffixes=("", "_w"),
    )
    drop_cols = ["_w_year", "_w_month", "_w_day", "_w_hour", "origin", "year_w", "month_w", "day_w", "hour"]
    merged = merged.drop(columns=[c for c in drop_cols if c in merged.columns])
    match_rate = float(merged["temp"].notna().mean() * 100.0)
    return merged, match_rate


def compute_global_summary(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Statistiques descriptives univariées globales pour chaque jeu nettoyé."""
    rows: list[dict[str, Any]] = []
    for key, df in dfs.items():
        d = df["delay_min"]
        rows.append({
            "dataset": key,
            "label_fr": DATASET_META[key]["label_fr"],
            "n_flights": int(len(df)),
            "delay_rate_15_pct": round(float(df["is_late"].mean() * 100), 2),
            "severe_rate_60_pct": round(float((d >= 60).mean() * 100), 2),
            "on_time_or_early_pct": round(float((d <= 0).mean() * 100), 2),
            "mean_delay_min": round(float(d.mean()), 2),
            "std_delay_min": round(float(d.std()), 2),
            "min_delay_min": round(float(d.min()), 1),
            "p10_min": round(float(d.quantile(0.10)), 1),
            "p25_min": round(float(d.quantile(0.25)), 1),
            "median_min": round(float(d.median()), 1),
            "p75_min": round(float(d.quantile(0.75)), 1),
            "p90_min": round(float(d.quantile(0.90)), 1),
            "p95_min": round(float(d.quantile(0.95)), 1),
            "p99_min": round(float(d.quantile(0.99)), 1),
            "max_delay_min": round(float(d.max()), 1),
            "skewness": round(float(d.skew()), 2),
            "kurtosis": round(float(d.kurt()), 2),
            "n_airlines": int(df["airline_code"].nunique()),
            "n_origins": int(df["origin_airport"].nunique()),
            "n_destinations": int(df["dest_airport"].nunique()),
            "n_routes": int(df["route"].nunique()),
            "n_aircraft": int(df["aircraft_id"].nunique()),
        })
    return pd.DataFrame(rows)


def _group_delay_stats(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    agg = (
        df.groupby(group_cols, observed=False)
        .agg(
            n_flights=("is_late", "size"),
            n_delayed=("is_late", "sum"),
            delay_rate_pct=("is_late", lambda s: float(s.mean() * 100)),
            mean_delay_min=("delay_min", "mean"),
            median_delay_min=("delay_min", "median"),
            p90_delay_min=("delay_min", lambda s: float(np.percentile(s, 90)) if len(s) else np.nan),
        )
        .reset_index()
    )
    for c in ["delay_rate_pct", "mean_delay_min", "median_delay_min", "p90_delay_min"]:
        agg[c] = agg[c].round(2)
    return agg


def compute_temporal_profiles(dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Profils mensuels, hebdomadaires, horaires et par tranche horaire."""
    monthly_list, dow_list, hourly_list, slot_list = [], [], [], []
    for key, df in dfs.items():
        m = _group_delay_stats(df, ["month"])
        m.insert(0, "dataset", key)
        m["month_fr"] = m["month"].map(MONTH_FR)
        monthly_list.append(m)

        dw = _group_delay_stats(df, ["dow"])
        dw.insert(0, "dataset", key)
        dw["dow_fr"] = dw["dow"].map(DOW_FR)
        dow_list.append(dw)

        hr = _group_delay_stats(df, ["sched_dep_hour"])
        hr.insert(0, "dataset", key)
        hourly_list.append(hr)

        sl = _group_delay_stats(df, ["time_slot"])
        sl.insert(0, "dataset", key)
        slot_list.append(sl)

    return {
        "monthly": pd.concat(monthly_list, ignore_index=True),
        "dow": pd.concat(dow_list, ignore_index=True),
        "hourly": pd.concat(hourly_list, ignore_index=True),
        "time_slot": pd.concat(slot_list, ignore_index=True),
    }


def compute_dow_hour_heatmap(df: pd.DataFrame, min_count: int = 10) -> pd.DataFrame:
    """Matrice (7 jours × heures) du taux de retard ≥15 min en %."""
    piv = df.pivot_table(index="dow", columns="sched_dep_hour", values="is_late", aggfunc="mean") * 100.0
    cnt = df.pivot_table(index="dow", columns="sched_dep_hour", values="is_late", aggfunc="size")
    piv = piv.where(cnt >= min_count)
    piv.index = [DOW_FR[int(i)] for i in piv.index]
    return piv


def compute_operational_profiles(dfs: dict[str, pd.DataFrame], root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Profils par compagnie aérienne, aéroport d'origine et route."""
    al13 = load_airlines_lookup(2013, root)
    al23 = load_airlines_lookup(2023, root)
    tu_names = {"TU": "Tunisair", "UG": "Tunisair Express"}

    airlines_list, origins_list, routes_list = [], [], []
    for key, df in dfs.items():
        lookup = tu_names if key == "tunisair" else (al13 if key == "nyc13" else al23)
        al = _group_delay_stats(df, ["airline_code"])
        al.insert(0, "dataset", key)
        al["airline_name"] = al["airline_code"].map(lambda c: lookup.get(str(c), str(c)))
        al = al.sort_values("n_flights", ascending=False)
        airlines_list.append(al)

        orig = _group_delay_stats(df, ["origin_airport"])
        orig.insert(0, "dataset", key)
        orig = orig.sort_values("n_flights", ascending=False)
        origins_list.append(orig)

        rt = _group_delay_stats(df, ["route", "origin_airport", "dest_airport"])
        rt.insert(0, "dataset", key)
        if "distance_miles" in df.columns:
            dist = df.groupby("route")["distance_miles"].mean().round(1)
            rt["mean_distance_miles"] = rt["route"].map(dist)
        if "sched_duration_min" in df.columns:
            dur = df.groupby("route")["sched_duration_min"].mean().round(1)
            rt["mean_sched_duration_min"] = rt["route"].map(dur)
        rt = rt.sort_values("n_flights", ascending=False)
        routes_list.append(rt)

    return {
        "airlines": pd.concat(airlines_list, ignore_index=True),
        "origins": pd.concat(origins_list, ignore_index=True),
        "routes": pd.concat(routes_list, ignore_index=True),
    }


def _cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * min(r - 1, c - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(chi2 / denom))


def run_statistical_tests(dfs: dict[str, pd.DataFrame], nyc23_w: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tests d'indépendance (Chi-2 + V de Cramér), Kruskal-Wallis et corrélations de Spearman."""
    results: list[dict[str, Any]] = []

    for key, df in dfs.items():
        # Chi-2 : cible binaire vs facteurs catégoriels/temporels
        for factor in ["month", "dow", "sched_dep_hour", "origin_airport", "airline_code"]:
            if df[factor].nunique() < 2:
                continue
            ct = pd.crosstab(df[factor], df["is_late"])
            chi2, pval, dof, _ = stats.chi2_contingency(ct)
            v = _cramers_v(float(chi2), int(len(df)), ct.shape[0], ct.shape[1])
            results.append({
                "dataset": key,
                "test": "Chi-2 (indépendance)",
                "variable": factor,
                "target": "is_late",
                "statistic": round(float(chi2), 2),
                "effect_size": round(v, 4),
                "effect_metric": "Cramér V",
                "p_value": float(pval),
                "significant_001": bool(pval < 0.01),
            })

        # Kruskal-Wallis sur le retard continu par mois et tranche horaire
        for factor in ["month", "time_slot"]:
            groups = [g["delay_min"].to_numpy() for _, g in df.groupby(factor, observed=True) if len(g) > 5]
            if len(groups) >= 2:
                h_stat, pval = stats.kruskal(*groups)
                results.append({
                    "dataset": key,
                    "test": "Kruskal-Wallis",
                    "variable": factor,
                    "target": "delay_min",
                    "statistic": round(float(h_stat), 2),
                    "effect_size": round(float(h_stat / max(len(df) - 1, 1)), 4),
                    "effect_metric": "Epsilon²",
                    "p_value": float(pval),
                    "significant_001": bool(pval < 0.01),
                })

        # Spearman sur variables numériques
        num_cols = ["sched_dep_hour", "month", "dow"]
        if key == "tunisair":
            num_cols.append("sched_duration_min")
        else:
            num_cols.extend(["distance_miles", "dep_delay_min", "air_time_min"])
        for col in num_cols:
            sub = df[[col, "delay_min"]].dropna()
            rho, pval = stats.spearmanr(sub[col], sub["delay_min"])
            results.append({
                "dataset": key,
                "test": "Spearman (rang)",
                "variable": col,
                "target": "delay_min",
                "statistic": round(float(rho), 4),
                "effect_size": round(abs(float(rho)), 4),
                "effect_metric": "|rho|",
                "p_value": float(pval),
                "significant_001": bool(pval < 0.01),
            })

    if nyc23_w is not None:
        for col in ["visib", "precip", "wind_speed", "humid", "temp", "pressure"]:
            if col not in nyc23_w.columns:
                continue
            sub = nyc23_w[[col, "delay_min"]].dropna()
            rho, pval = stats.spearmanr(sub[col], sub["delay_min"])
            results.append({
                "dataset": "nyc23_weather",
                "test": "Spearman (météo)",
                "variable": col,
                "target": "delay_min",
                "statistic": round(float(rho), 4),
                "effect_size": round(abs(float(rho)), 4),
                "effect_metric": "|rho|",
                "p_value": float(pval),
                "significant_001": bool(pval < 0.01),
            })

    return pd.DataFrame(results)


def run_descriptive_pipeline(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Exécute l'ensemble de l'analyse descriptive et exporte les tables CSV dans results/analysis/."""
    out_dir = root / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = load_clean_datasets(root)
    nyc23_w, weather_match_pct = enrich_nyc_with_weather(dfs["nyc23"], 2023, root)

    global_summary = compute_global_summary(dfs)
    temporal = compute_temporal_profiles(dfs)
    operational = compute_operational_profiles(dfs, root)
    stat_tests = run_statistical_tests(dfs, nyc23_w)

    global_summary.to_csv(out_dir / "global_summary.csv", index=False)
    temporal["monthly"].to_csv(out_dir / "temporal_monthly.csv", index=False)
    temporal["dow"].to_csv(out_dir / "temporal_dow.csv", index=False)
    temporal["hourly"].to_csv(out_dir / "temporal_hourly.csv", index=False)
    temporal["time_slot"].to_csv(out_dir / "temporal_time_slot.csv", index=False)
    operational["airlines"].to_csv(out_dir / "operational_airlines.csv", index=False)
    operational["origins"].to_csv(out_dir / "operational_origins.csv", index=False)
    operational["routes"].to_csv(out_dir / "operational_routes.csv", index=False)
    stat_tests.to_csv(out_dir / "statistical_tests.csv", index=False)

    return {
        "dfs": dfs,
        "nyc23_weather": nyc23_w,
        "weather_match_pct": weather_match_pct,
        "global_summary": global_summary,
        "temporal": temporal,
        "operational": operational,
        "stat_tests": stat_tests,
    }
