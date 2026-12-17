"""Tests unitaires de la Phase 3 : analyse descriptive, tests statistiques et clustering des routes.

Les tests de clustering « synthétiques » utilisent de petites FIXTURES construites
en mémoire (jamais écrites dans data/) dont la bonne réponse est connue d'avance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.clustering import (
    FEATURES,
    build_route_features,
    choose_k,
    cluster_dataset,
    fit_kmeans,
    haversine_km,
    name_cluster,
    run_clustering_pipeline,
    standardize,
)
from src.descriptive_analysis import (
    compute_global_summary,
    compute_operational_profiles,
    compute_temporal_profiles,
    enrich_nyc_with_weather,
    load_clean_datasets,
    run_statistical_tests,
)

ROOT = Path(__file__).resolve().parents[1]


def test_clean_datasets_and_global_summary():
    dfs = load_clean_datasets(ROOT)
    assert set(dfs.keys()) == {"tunisair", "nyc13", "nyc23"}
    for k, df in dfs.items():
        assert len(df) > 50_000, f"{k} trop petit"
        assert df["delay_min"].isna().sum() == 0
        assert set(df["is_late"].unique()) <= {0, 1}

    gs = compute_global_summary(dfs)
    assert len(gs) == 3
    assert (gs["delay_rate_15_pct"] > 0).all()
    assert (gs["delay_rate_15_pct"] < 100).all()


def test_profiles_and_stat_tests():
    dfs = load_clean_datasets(ROOT)
    temporal = compute_temporal_profiles(dfs)
    assert set(temporal.keys()) == {"monthly", "dow", "hourly", "time_slot"}

    operational = compute_operational_profiles(dfs, ROOT)
    assert set(operational.keys()) == {"airlines", "origins", "routes"}

    nyc23_w, match_pct = enrich_nyc_with_weather(dfs["nyc23"], 2023, ROOT)
    assert match_pct > 95.0
    st = run_statistical_tests(dfs, nyc23_w)
    assert len(st) >= 20
    assert (st["test"] == "Chi-2 (indépendance)").any()


# ------------------------------------------------------------------ Clustering des routes
def _synthetic_flights(n_routes_per_group: int = 12, n_flights: int = 80, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Vols fictifs en 3 groupes de routes au comportement très différent.

    A : courtes, ponctuelles, de jour ; B : longues, très en retard ; C : soir, retard moyen.
    """
    rng = np.random.default_rng(seed)
    groups = {"A": (300.0, 2.0, 9, 0.05), "B": (4000.0, 60.0, 11, 0.30), "C": (1200.0, 25.0, 20, 0.15)}
    rows, truth = [], {}
    for g, (dist, mean_delay, hour, sd) in groups.items():
        for i in range(n_routes_per_group):
            route_dist = dist * (1 + rng.normal(0, 0.05))
            for _ in range(int(rng.integers(n_flights, 2 * n_flights))):  # trafic variable selon la route
                delay = rng.normal(mean_delay, 10 + 40 * sd)
                rows.append({"year": 2023, "origin_airport": f"{g}{i:02d}", "dest_airport": "ZZZ",
                             "route": f"{g}{i:02d}-ZZZ", "distance_miles": route_dist,
                             "delay_min": delay, "is_late": int(delay >= 15),
                             "sched_dep_hour": int(np.clip(rng.normal(hour, 1), 0, 23))})
            truth[f"{g}{i:02d}-ZZZ"] = g
    return pd.DataFrame(rows), truth


def test_haversine_known_distances():
    # 1 degré de longitude à l'équateur = 2*pi*6371/360 ≈ 111,19 km
    assert abs(float(haversine_km(0, 0, 0, 1)) - 111.19) < 0.1
    # Tunis-Carthage (TUN) -> Paris-Orly (ORY) ≈ 1 470 km
    assert 1400 < float(haversine_km(36.851, 10.227, 48.723, 2.379)) < 1550


def test_route_features_filter_and_values():
    flights, _ = _synthetic_flights()
    small = flights[flights["route"] == "A00-ZZZ"].head(10).assign(route="TINY-ZZZ", origin_airport="TINY")
    routes = build_route_features(pd.concat([flights, small]), min_flights=50)
    assert "TINY-ZZZ" not in set(routes["route"])  # route sous le seuil exclue
    assert len(routes) == 36
    assert routes[FEATURES].notna().all().all()
    assert routes["delay_rate_15"].between(0, 1).all()
    assert routes["evening_share"].between(0, 1).all()


def test_kmeans_recovers_known_groups():
    flights, truth = _synthetic_flights()
    routes = build_route_features(flights, min_flights=50)
    X, _ = standardize(routes)
    assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1, atol=1e-9)
    labels, _ = fit_kmeans(X, 3, routes["delay_rate_15"].to_numpy())
    assert adjusted_rand_score(routes["route"].map(truth), labels) == 1.0
    # Clusters numérotés par retard croissant : le groupe ponctuel A est C1, le groupe B (60 min) est C3
    by_route = dict(zip(routes["route"], labels))
    assert by_route["A00-ZZZ"] == 1 and by_route["B00-ZZZ"] == 3


def test_choose_k_and_naming():
    k_eval = pd.DataFrame({"k": range(2, 9), "silhouette": [0.9, 0.3, 0.5, 0.4, 0.2, 0.1, 0.1]})
    assert choose_k(k_eval) == 4  # k = 2 ignoré même s'il a la meilleure silhouette
    z = pd.Series({"delay_rate_15": 1.2, "p90_delay_min": 0.9, "distance_km": 1.5,
                   "evening_share": 0.1, "log_flights_per_year": -0.2})
    assert name_cluster(z) == "Risque élevé · longue distance · retards extrêmes"


def test_clustering_pipeline_on_real_data():
    dfs = load_clean_datasets(ROOT)
    res = run_clustering_pipeline(ROOT, dfs=dfs)
    for key in ["tunisair", "nyc13", "nyc23"]:
        r = res[key]
        assert len(r["routes"]) >= 150
        assert 3 <= r["k"] <= 6
        assert r["routes"]["cluster"].nunique() == r["k"]
        assert r["silhouette"] > 0.2
        assert r["ari_kmeans_ward"] > 0.5  # K-Means et CAH concordent
        # Profils triés : le taux de retard moyen croît de C1 à Ck
        assert r["profiles"]["delay_rate_15"].is_monotonic_increasing
    assert res["stability"]["n_common_routes"] > 100
    assert (ROOT / "results" / "analysis" / "clustering_summary.csv").exists()


def test_cluster_dataset_is_deterministic():
    flights, _ = _synthetic_flights(seed=1)
    a, b = cluster_dataset(flights), cluster_dataset(flights)
    assert (a["routes"]["cluster"].to_numpy() == b["routes"]["cluster"].to_numpy()).all()
