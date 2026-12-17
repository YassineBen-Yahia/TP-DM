"""Phase 3 — Clustering des routes (segmentation non supervisée).

Idée : regrouper les routes (couple aéroport de départ → aéroport d'arrivée) qui
présentent un comportement de retard similaire, afin d'obtenir quelques
« profils de route » interprétables (ex. : routes courtes et ponctuelles,
routes longues à forte variance, routes congestionnées chroniquement en retard).

Pourquoi les routes et pas les vols ?
- Un vol est décrit surtout par des variables catégorielles (compagnie, aéroport,
  heure) : un clustering direct sur ~400 000 vols donne des groupes flous.
- Une route agrège des centaines de vols en variables numériques robustes
  (taux de retard, P90, distance...) : ~200 lignes, rapides à segmenter et à
  visualiser, et chaque cluster se lit comme un profil métier.

Démarche (identique pour les 3 jeux, chacun segmenté SÉPARÉMENT car les
définitions du retard diffèrent : arrivée BTS vs « non précisée » Zindi) :
  1. table des routes (>= MIN_FLIGHTS vols) et 5 variables descriptives ;
  2. standardisation (z-score) ;
  3. choix de k (coude + silhouette) ;
  4. K-Means ;
  5. validation croisée par CAH (Ward) et indice de Rand ajusté (ARI) ;
  6. projection ACP 2D pour la visualisation ;
  7. profils et noms des clusters, stabilité NYC 2013 vs NYC 2023.

Remarque fuite de données : en analyse exploratoire, le clustering utilise toutes
les années. Pour la modélisation (Partie 2), le cluster de route devra être
appris sur le jeu d'entraînement uniquement puis appliqué au jeu de test.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .descriptive_analysis import PROJECT_ROOT, load_clean_datasets

RANDOM_STATE = 42  # config/project.yaml -> random_seed

# Une route doit avoir assez de vols pour que ses statistiques (taux, P90) soient
# fiables. 50 vols conservent 96 % (Tunisair) à 99,8 % (NYC) des vols.
MIN_FLIGHTS = 50

# k testés pour le coude et la silhouette, puis plage retenue pour l'interprétation :
# k = 2 ne ferait que séparer « en retard / à l'heure » (déjà visible en A06) et
# k > 6 produirait des clusters de quelques routes seulement (~200 routes au total).
K_RANGE = range(2, 9)
K_CHOICE_RANGE = range(3, 7)

# Variables retenues : une par comportement. Les variables redondantes ont été
# écartées après une matrice de Spearman (médiane ~ taux de retard, rho = 0,98 ;
# part >= 60 min ~ P90, rho = 0,90-0,98 ; heure moyenne ~ part du soir, rho = 0,61-0,85).
FEATURES: list[str] = [
    "delay_rate_15",       # fréquence : part des vols >= 15 min
    "p90_delay_min",       # sévérité : retard dépassé par les 10 % pires vols
    "distance_km",         # longueur de la route
    "evening_share",       # part des départs programmés à partir de 18 h (effet boule de neige)
    "log_flights_per_year",  # trafic / congestion (log car très asymétrique)
]

FEATURE_LABELS_FR: dict[str, str] = {
    "delay_rate_15": "Taux de retard ≥ 15 min",
    "p90_delay_min": "P90 du retard (min)",
    "distance_km": "Distance (km)",
    "evening_share": "Part départs ≥ 18 h",
    "log_flights_per_year": "Trafic (log vols/an)",
}

# SXF (Berlin-Schönefeld) a fermé en 2020 (remplacé par BER) et n'est plus dans
# OurAirports : coordonnées officielles ajoutées manuellement.
MISSING_AIRPORT_COORDS: dict[str, tuple[float, float]] = {"SXF": (52.380001, 13.522500)}

MILES_TO_KM = 1.609344
EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------- 1. Table des routes
def load_airport_coords(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Coordonnées (lat, lon) par code IATA, depuis OurAirports."""
    path = root / "data" / "raw" / "complementary" / "airports" / "airports.csv"
    ap = pd.read_csv(path, usecols=["iata_code", "latitude_deg", "longitude_deg"])
    ap = ap.dropna(subset=["iata_code"]).drop_duplicates("iata_code").set_index("iata_code")
    extra = pd.DataFrame.from_dict(MISSING_AIRPORT_COORDS, orient="index",
                                   columns=["latitude_deg", "longitude_deg"])
    return pd.concat([ap, extra[~extra.index.isin(ap.index)]])


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance orthodromique (à vol d'oiseau) en km entre deux points du globe."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def build_route_features(df: pd.DataFrame, root: Path = PROJECT_ROOT,
                         min_flights: int = MIN_FLIGHTS) -> pd.DataFrame:
    """Agrège les vols nettoyés en une ligne par route avec les variables de FEATURES.

    `df` doit venir de load_clean_datasets (colonnes harmonisées delay_min, is_late, route).
    Distance : distance BTS officielle pour NYC ; distance orthodromique calculée
    depuis OurAirports pour Tunisair (qui ne fournit pas de distance).
    """
    n_years = int(df["year"].nunique())
    g = df.groupby(["route", "origin_airport", "dest_airport"], observed=True)
    routes = g.agg(
        n_flights=("is_late", "size"),
        delay_rate_15=("is_late", "mean"),
        p90_delay_min=("delay_min", lambda s: float(s.quantile(0.90))),
        mean_delay_min=("delay_min", "mean"),  # descriptif seulement (non utilisé pour le clustering)
        evening_share=("sched_dep_hour", lambda s: float((s >= 18).mean())),
    ).reset_index()
    routes = routes[routes["n_flights"] >= min_flights].copy()

    if "distance_miles" in df.columns:
        dist = df.groupby("route")["distance_miles"].median() * MILES_TO_KM
        routes["distance_km"] = routes["route"].map(dist)
    else:
        coords = load_airport_coords(root)
        o = coords.reindex(routes["origin_airport"]).to_numpy()
        d = coords.reindex(routes["dest_airport"]).to_numpy()
        routes["distance_km"] = haversine_km(o[:, 0], o[:, 1], d[:, 0], d[:, 1])

    routes["flights_per_year"] = routes["n_flights"] / n_years
    routes["log_flights_per_year"] = np.log(routes["flights_per_year"])

    missing = routes[FEATURES].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"Variables manquantes pour les routes : {routes.loc[missing, 'route'].tolist()}")
    return routes.sort_values("n_flights", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 2-3. Standardisation et choix de k
def standardize(routes: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """z-score : chaque variable a moyenne 0 et écart-type 1.

    Indispensable car K-Means mesure des distances euclidiennes : sans cela, la
    distance (milliers de km) écraserait le taux de retard (entre 0 et 1).
    """
    scaler = StandardScaler()
    return scaler.fit_transform(routes[FEATURES].to_numpy()), scaler


def evaluate_k(X: np.ndarray, k_range=K_RANGE) -> pd.DataFrame:
    """Inertie (méthode du coude) et silhouette moyenne pour chaque k.

    - Inertie : somme des distances² des routes à leur centre ; baisse toujours
      avec k, on cherche le « coude » où le gain devient faible.
    - Silhouette (-1 à 1) : une route est-elle plus proche de son cluster que du
      cluster voisin ? Plus elle est haute, plus les clusters sont nets.
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(X, km.labels_))})
    return pd.DataFrame(rows)


def choose_k(k_eval: pd.DataFrame, choice_range=K_CHOICE_RANGE) -> int:
    """k retenu : meilleure silhouette dans la plage interprétable K_CHOICE_RANGE."""
    sub = k_eval[k_eval["k"].isin(list(choice_range))]
    return int(sub.loc[sub["silhouette"].idxmax(), "k"])


# ---------------------------------------------------------------- 4-6. Modèles et projection
def _relabel_by_delay(labels: np.ndarray, delay_rate: np.ndarray) -> np.ndarray:
    """Renumérote les clusters de 1 à k par taux de retard moyen croissant.

    Les numéros produits par K-Means sont arbitraires ; cet ordre rend les
    figures et la comparaison entre jeux lisibles (C1 = routes les plus ponctuelles).
    """
    order = pd.Series(delay_rate).groupby(labels).mean().sort_values().index
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return np.array([mapping[lab] for lab in labels])


def fit_kmeans(X: np.ndarray, k: int, delay_rate: np.ndarray) -> tuple[np.ndarray, KMeans]:
    """K-Means (n_init=20 initialisations, on garde la meilleure) ; labels 1..k ordonnés par retard."""
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    return _relabel_by_delay(km.labels_, delay_rate), km


def fit_ward(X: np.ndarray, k: int, delay_rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classification ascendante hiérarchique (CAH) avec le critère de Ward.

    Part de chaque route isolée et fusionne à chaque étape les deux groupes dont
    la fusion augmente le moins la variance intra-cluster. L'arbre (linkage) sert
    au dendrogramme ; on le coupe à k clusters pour comparer avec K-Means.
    """
    Z = linkage(X, method="ward")
    labels = fcluster(Z, t=k, criterion="maxclust")
    return _relabel_by_delay(labels, delay_rate), Z


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """ACP : projette les 5 variables standardisées sur les 2 axes de plus grande variance."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    return pca.fit_transform(X), pca


# ---------------------------------------------------------------- 7. Profils, noms, stabilité
def profile_clusters(routes: pd.DataFrame, X: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Profil de chaque cluster : taille, moyennes brutes, z-scores moyens et nom métier."""
    tmp = routes.assign(cluster=labels)
    prof = tmp.groupby("cluster").agg(
        n_routes=("route", "size"),
        n_flights=("n_flights", "sum"),
        **{f: (f, "mean") for f in FEATURES},
        flights_per_year=("flights_per_year", "mean"),
        mean_delay_min=("mean_delay_min", "mean"),
    )
    z = pd.DataFrame(X, columns=FEATURES).assign(cluster=labels).groupby("cluster").mean()
    for f in FEATURES:
        prof[f"z_{f}"] = z[f]
    prof["example_routes"] = (
        tmp.sort_values("n_flights", ascending=False).groupby("cluster")["route"]
        .apply(lambda s: ", ".join(s.head(4)))
    )
    prof["name_fr"] = [name_cluster(z.loc[c]) for c in prof.index]
    prof["share_flights_pct"] = prof["n_flights"] / prof["n_flights"].sum() * 100
    return prof.reset_index()


def name_cluster(z: pd.Series, threshold: float = 0.5) -> str:
    """Nom métier déduit des z-scores du centre du cluster.

    Niveau de risque d'après le taux de retard (z > +0,5 : élevé, z < -0,5 : faible),
    puis jusqu'à deux traits distinctifs parmi les autres variables (|z| > 0,5).
    """
    zr = z["delay_rate_15"]
    risk = "Risque élevé" if zr > threshold else ("Risque faible" if zr < -threshold else "Risque modéré")
    traits = {
        "p90_delay_min": ("retards extrêmes", "retards contenus"),
        "distance_km": ("longue distance", "courte distance"),
        "evening_share": ("départs du soir", "départs de journée"),
        "log_flights_per_year": ("fort trafic", "faible trafic"),
    }
    ranked = sorted(traits, key=lambda f: abs(z[f]), reverse=True)
    parts = [traits[f][0] if z[f] > 0 else traits[f][1] for f in ranked if abs(z[f]) > threshold][:2]
    return " · ".join([risk] + parts)


def stability_nyc(res_13: dict[str, Any], res_23: dict[str, Any]) -> dict[str, Any]:
    """Compare les segmentations NYC 2013 et NYC 2023 sur les routes communes.

    ARI = 1 : mêmes regroupements ; ARI ≈ 0 : accord dû au hasard. Le tableau
    croisé montre où chaque route de 2013 se retrouve en 2023.
    """
    a = res_13["routes"][["route", "cluster"]]
    b = res_23["routes"][["route", "cluster"]]
    common = a.merge(b, on="route", suffixes=("_2013", "_2023"))

    # Persistance de chaque variable : la valeur d'une route en 2013 prédit-elle
    # sa valeur en 2023 ? (corrélation de rang de Spearman sur les routes communes)
    fa = res_13["routes"][["route"] + FEATURES]
    fb = res_23["routes"][["route"] + FEATURES]
    feat = fa.merge(fb, on="route", suffixes=("_2013", "_2023"))
    persistence = pd.DataFrame([
        {"feature": f, "label_fr": FEATURE_LABELS_FR[f],
         "spearman_2013_2023": float(feat[f"{f}_2013"].corr(feat[f"{f}_2023"], method="spearman"))}
        for f in FEATURES
    ])
    return {
        "n_common_routes": int(len(common)),
        "ari": float(adjusted_rand_score(common["cluster_2013"], common["cluster_2023"])),
        "crosstab": pd.crosstab(common["cluster_2013"], common["cluster_2023"],
                                rownames=["Cluster 2013"], colnames=["Cluster 2023"]),
        "persistence": persistence,
        "common": common,
    }


# ---------------------------------------------------------------- Pipeline
def cluster_dataset(df: pd.DataFrame, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Exécute toutes les étapes du clustering pour un jeu de données."""
    routes = build_route_features(df, root)
    X, scaler = standardize(routes)
    k_eval = evaluate_k(X)
    k = choose_k(k_eval)
    delay = routes["delay_rate_15"].to_numpy()
    km_labels, km = fit_kmeans(X, k, delay)
    ward_labels, Z = fit_ward(X, k, delay)
    coords, pca = pca_2d(X)
    routes = routes.assign(cluster=km_labels, cluster_ward=ward_labels, pc1=coords[:, 0], pc2=coords[:, 1])
    return {
        "routes": routes,
        "X": X,
        "scaler": scaler,
        "k_eval": k_eval,
        "k": k,
        "kmeans": km,
        "silhouette": float(silhouette_score(X, km_labels)),
        "ward_linkage": Z,
        "ari_kmeans_ward": float(adjusted_rand_score(km_labels, ward_labels)),
        "pca": pca,
        "pca_explained": pca.explained_variance_ratio_,
        "pca_loadings": pd.DataFrame(pca.components_.T, index=FEATURES, columns=["PC1", "PC2"]),
        "profiles": profile_clusters(routes, X, km_labels),
    }


def run_clustering_pipeline(root: Path = PROJECT_ROOT,
                            dfs: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Clustering des routes pour les 3 jeux + stabilité NYC ; exporte les tables dans results/analysis/."""
    dfs = dfs if dfs is not None else load_clean_datasets(root)
    out_dir = root / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {key: cluster_dataset(df, root) for key, df in dfs.items()}
    results["stability"] = stability_nyc(results["nyc13"], results["nyc23"])

    summary_rows = []
    for key in dfs:
        r = results[key]
        r["routes"].to_csv(out_dir / f"clustering_routes_{key}.csv", index=False)
        r["profiles"].to_csv(out_dir / f"clustering_profiles_{key}.csv", index=False)
        r["k_eval"].assign(dataset=key).to_csv(out_dir / f"clustering_k_eval_{key}.csv", index=False)
        summary_rows.append({
            "dataset": key, "n_routes": len(r["routes"]), "n_flights": int(r["routes"]["n_flights"].sum()),
            "k": r["k"], "silhouette": round(r["silhouette"], 3),
            "ari_kmeans_ward": round(r["ari_kmeans_ward"], 3),
            "pca_var_explained_pct": round(float(r["pca_explained"].sum() * 100), 1),
        })
    results["summary"] = pd.DataFrame(summary_rows)
    results["summary"].to_csv(out_dir / "clustering_summary.csv", index=False)
    results["stability"]["crosstab"].to_csv(out_dir / "clustering_stability_crosstab_nyc.csv")
    results["stability"]["persistence"].to_csv(out_dir / "clustering_stability_persistence_nyc.csv", index=False)
    return results
