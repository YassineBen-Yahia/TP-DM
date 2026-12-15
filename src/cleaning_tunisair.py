"""Nettoyage et harmonisation des vols Tunisair (concours Zindi, 2016-2018).

Règles décidées avec l'équipe (étapes S2.03 à S2.06) :
  * seuls les vols commerciaux réellement arrivés (statut ATA, préfixes TU/UG, départ != arrivée)
    du fichier Train sont retenus ;
  * toute autre ligne est écartée dans une catégorie disjointe, avec sa raison ;
  * aucun fuseau horaire n'est inventé, aucune cible n'est imputée ;
  * la cible est nommée `is_delayed_15_unspecified` : la nature du retard n'est pas documentée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning_common import assert_accounting, build_ledger

COMMERCIAL_PREFIXES = ("TU", "UG")
NON_OPERATED_STATUSES = ("SCH", "DEL")
AMBIGUOUS_STATUSES = ("DEP", "RTR")
SHARED_FLIGHT_KEY = ["flight_date", "flight_id", "origin_airport", "dest_airport", "sched_dep_datetime"]
DUPLICATE_CONTENT_COLS = ["split", "flight_id", "flight_date", "origin_airport", "dest_airport",
                          "sched_dep_datetime", "sched_arr_datetime", "aircraft_id", "flight_status",
                          "delay_min_unspecified"]

TUNISAIR_HARMONIZED_COLUMNS = [
    "record_id", "dataset_id", "split", "source_file", "source_row", "original_id",
    "year", "month", "day", "flight_date", "flight_id", "airline_code", "flight_number",
    "origin_airport", "dest_airport", "sched_dep_datetime", "sched_dep_hour_ts", "sched_dep_hour",
    "sched_dep_minute", "sched_arr_datetime", "sched_duration_min", "sched_duration_flag",
    "aircraft_id", "flight_status", "delay_min_unspecified", "is_delayed_15_unspecified",
]

# Ordre = priorité : une ligne reçoit la première catégorie qui la concerne (catégories disjointes).
TUNISAIR_REJECTION_CATEGORIES = {
    "exact_duplicate": "Doublon exact confirmé (même contenu sur tous les champs)",
    "unlabeled_test_split": "Fichier Test du concours : retard masqué, jamais imputé",
    "non_operated_status_sch_del": "Statut SCH ou DEL : vol non réalisé, retard 0 sans signification",
    "ambiguous_status_dep_rtr": "Statut DEP ou RTR : sens non documenté, mis de côté",
    "non_commercial_prefix": "Préfixe de vol hors TU/UG (maintenance, affrètement, autre code)",
    "same_origin_destination": "Aéroport de départ identique à l'aéroport d'arrivée",
    "quarantine_shared_key_conflict": "Quarantaine : vol enregistré plusieurs fois (même clé), conflit non arbitré",
}
_CATEGORY_NAMES = list(TUNISAIR_REJECTION_CATEGORIES)


def prepare_tunisair_input(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute record_id et dataset_id à la table Tunisair consolidée (S2.01).

    Args:
        df: DataFrame lu depuis data/consolidated/tunisair_flights.parquet (déjà vérifié).

    Returns:
        Copie avec record_id (ex. 'tunisair_train_000001') et dataset_id.

    Raises:
        ValueError: si record_id n'est pas unique.
    """
    out = df.copy()
    # Position in the verified consolidated table is stable and unique across Train and Test.
    out["record_id"] = pd.Series(
        [f"tunisair_{position:06d}" for position in range(1, len(out) + 1)],
        index=out.index, dtype="string",
    )
    if not out["record_id"].is_unique:
        raise ValueError("record_id Tunisair non unique")
    out["dataset_id"] = pd.Series("tunisair_zindi", index=out.index, dtype="string")
    return out


def normalize_tunisair_text(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les champs texte : espaces de fin, préfixe compagnie et numéro de vol séparés.

    Args:
        df: DataFrame Tunisair préparé (colonnes brutes Zindi).

    Returns:
        Copie enrichie de flight_id, airline_code, flight_number, origin_airport, dest_airport,
        aircraft_id et flight_status.

    Raises:
        ValueError: si un champ obligatoire est manquant ou si un identifiant de vol est illisible.
    """
    out = df.copy()
    squeeze = lambda s: s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
    out["flight_id"] = squeeze(out["FLTID"])
    parts = out["flight_id"].str.extract(r"^(?P<airline_code>[A-Z0-9]+)\s*(?P<flight_number>.*)$")
    out["airline_code"], out["flight_number"] = parts["airline_code"], parts["flight_number"]
    out["origin_airport"], out["dest_airport"] = squeeze(out["DEPSTN"]), squeeze(out["ARRSTN"])
    out["aircraft_id"], out["flight_status"] = squeeze(out["AC"]), squeeze(out["STATUS"])

    required = ["flight_id", "airline_code", "origin_airport", "dest_airport", "aircraft_id", "flight_status"]
    if out[required].isna().any().any():
        raise ValueError(f"Valeurs manquantes inattendues : {out[required].isna().sum().to_dict()}")
    return out


def add_tunisair_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Lit les dates avec leurs formats explicites et signale les durées programmées suspectes.

    STD s'écrit 'AAAA-MM-JJ HH:MM:SS' mais STA 'AAAA-MM-JJ HH.MM.SS'. Le fuseau horaire n'est
    pas documenté : les horodatages restent « naïfs » et aucune conversion n'est inventée.

    Args:
        df: DataFrame passé par normalize_tunisair_text.

    Returns:
        Copie avec flight_date, sched_dep_datetime, sched_arr_datetime, sched_duration_min et
        sched_duration_flag ('ok', 'over_24h' ou 'under_20min').
    """
    out = df.copy()
    out["flight_date"] = pd.to_datetime(out["DATOP"], format="%Y-%m-%d", errors="raise")
    out["sched_dep_datetime"] = pd.to_datetime(out["STD"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    out["sched_arr_datetime"] = pd.to_datetime(out["STA"], format="%Y-%m-%d %H.%M.%S", errors="raise")
    out["sched_dep_hour_ts"] = out["sched_dep_datetime"].dt.floor("h")
    out["sched_dep_hour"] = out["sched_dep_datetime"].dt.hour.astype("Int8")
    out["sched_dep_minute"] = out["sched_dep_datetime"].dt.minute.astype("Int8")
    duration = (out["sched_arr_datetime"] - out["sched_dep_datetime"]).dt.total_seconds() / 60.0
    out["sched_duration_min"] = duration
    out["sched_duration_flag"] = pd.Series(
        np.select([duration > 1440, duration < 20], ["over_24h", "under_20min"], default="ok"),
        index=out.index, dtype="string")
    return out


def harmonize_tunisair_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Applique le schéma standardisé (mêmes noms que NYC quand le sens est identique).

    Args:
        df: DataFrame passé par add_tunisair_datetimes.

    Returns:
        DataFrame aux colonnes TUNISAIR_HARMONIZED_COLUMNS. La cible binaire est laissée vide ici ;
        elle n'est calculée que sur les lignes retenues (split_and_validate_tunisair).
    """
    harmonized = pd.DataFrame({
        "record_id": df["record_id"], "dataset_id": df["dataset_id"], "split": df["split"].astype("string"),
        "source_file": df["source_file"].astype("string"), "source_row": df["source_row"].astype("int64"),
        "original_id": df["ID"].astype("string"),
        "year": df["flight_date"].dt.year.astype("Int16"), "month": df["flight_date"].dt.month.astype("Int8"),
        "day": df["flight_date"].dt.day.astype("Int8"), "flight_date": df["flight_date"],
        "flight_id": df["flight_id"], "airline_code": df["airline_code"], "flight_number": df["flight_number"],
        "origin_airport": df["origin_airport"], "dest_airport": df["dest_airport"],
        "sched_dep_datetime": df["sched_dep_datetime"], "sched_dep_hour_ts": df["sched_dep_hour_ts"],
        "sched_dep_hour": df["sched_dep_hour"], "sched_dep_minute": df["sched_dep_minute"],
        "sched_arr_datetime": df["sched_arr_datetime"], "sched_duration_min": df["sched_duration_min"],
        "sched_duration_flag": df["sched_duration_flag"], "aircraft_id": df["aircraft_id"],
        "flight_status": df["flight_status"],
        "delay_min_unspecified": pd.to_numeric(df["target"], errors="raise").astype("float64"),
        "is_delayed_15_unspecified": pd.Series(pd.NA, index=df.index, dtype="Int8"),
    })
    return harmonized[TUNISAIR_HARMONIZED_COLUMNS]


def assign_row_disposition(h: pd.DataFrame) -> pd.Series:
    """Attribue à chaque ligne sa catégorie finale : 'retained' ou une catégorie de rejet.

    Les règles sont testées dans l'ordre de TUNISAIR_REJECTION_CATEGORIES ; la première qui
    s'applique l'emporte, ce qui rend les catégories disjointes. Les groupes de vols commerciaux
    partageant la même clé (date, vol, route, départ) sont mis en quarantaine en entier.

    Args:
        h: DataFrame harmonisé (toutes les lignes du Parquet consolidé).

    Returns:
        Série de chaînes alignée sur l'index de h.
    """
    exact_dup = h.duplicated(DUPLICATE_CONTENT_COLS, keep="first")
    commercial_prefix = h["airline_code"].isin(COMMERCIAL_PREFIXES)
    same_airport = h["origin_airport"] == h["dest_airport"]

    # Les règles précédentes ont priorité : Test et statuts exclus ne peuvent pas entraîner
    # la mise en quarantaine d'un enregistrement Train autrement exploitable.
    candidates = (
        commercial_prefix & ~same_airport & ~exact_dup
        & (h["split"] != "test")
        & ~h["flight_status"].isin(NON_OPERATED_STATUSES + AMBIGUOUS_STATUSES)
    )
    shares_key = pd.Series(False, index=h.index)
    shares_key.loc[candidates] = h.loc[candidates].duplicated(SHARED_FLIGHT_KEY, keep=False)

    conditions = [
        exact_dup,
        h["split"] == "test",
        h["flight_status"].isin(NON_OPERATED_STATUSES),
        h["flight_status"].isin(AMBIGUOUS_STATUSES),
        ~commercial_prefix,
        same_airport,
        shares_key,
    ]
    return pd.Series(np.select(conditions, _CATEGORY_NAMES, default="retained"), index=h.index, dtype="string")


def split_and_validate_tunisair(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Sépare Tunisair en tables clean et rejected disjointes et valide toutes les contraintes S2.06.

    Args:
        h: DataFrame harmonisé complet (117 166 lignes avant nettoyage).

    Returns:
        Tuple (table clean avec cible, table rejected avec motif, lignes du bilan par catégorie).

    Raises:
        AssertionError: si une règle de conservation ou de qualité est violée.
    """
    disposition = assign_row_disposition(h)
    retained = disposition == "retained"

    clean_df = h.loc[retained].reset_index(drop=True)
    clean_df["is_delayed_15_unspecified"] = (clean_df["delay_min_unspecified"] >= 15.0).astype("Int8")

    rejected_df = h.loc[~retained].reset_index(drop=True)
    rejected_df["rejection_category"] = disposition.loc[~retained].reset_index(drop=True)
    rejected_df["rejection_reason"] = rejected_df["rejection_category"].map(TUNISAIR_REJECTION_CATEGORIES).astype("string")

    assert_accounting(clean_df, rejected_df, len(h))
    if clean_df["delay_min_unspecified"].isna().any() or (clean_df["delay_min_unspecified"] < 0).any():
        raise AssertionError("Retard manquant ou négatif dans clean_df")
    if not (clean_df["split"] == "train").all() or not (clean_df["flight_status"] == "ATA").all():
        raise AssertionError("clean_df doit contenir uniquement des vols Train de statut ATA")
    if not clean_df["airline_code"].isin(COMMERCIAL_PREFIXES).all() or (clean_df["origin_airport"] == clean_df["dest_airport"]).any():
        raise AssertionError("clean_df doit contenir uniquement des vols commerciaux TU/UG entre deux aéroports distincts")
    if clean_df.duplicated(SHARED_FLIGHT_KEY, keep=False).any():
        raise AssertionError("Clé de vol partagée restante dans clean_df")
    if not rejected_df["is_delayed_15_unspecified"].isna().all():
        raise AssertionError("La cible binaire ne doit exister que sur les lignes retenues")

    ledger = build_ledger("tunisair_zindi", clean_df, rejected_df, len(h),
                          "Vol commercial Train de statut ATA, hors doublon et conflit de clé",
                          TUNISAIR_REJECTION_CATEGORIES)
    return clean_df, rejected_df, ledger


def sensitivity_table(h: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Mesure l'effet de chaque filtre sur la part de retards >= 15 min (analyse de sensibilité).

    Args:
        h: DataFrame harmonisé complet.
        clean_df: Table propre finale, pour la dernière ligne du tableau.

    Returns:
        Tableau (hypothèse, lignes, retards >= 15 min, part en %) : une ligne par jeu de filtres.
    """
    train = h.loc[h["split"] == "train"]
    ata = train.loc[train["flight_status"] == "ATA"]
    tu_ug = ata.loc[ata["airline_code"].isin(COMMERCIAL_PREFIXES)]
    distinct = tu_ug.loc[tu_ug["origin_airport"] != tu_ug["dest_airport"]]
    with_at = ata.loc[ata["airline_code"].isin(COMMERCIAL_PREFIXES + ("AT",)) & (ata["origin_airport"] != ata["dest_airport"])]
    steps = [
        ("Train, toutes lignes", train), ("+ statut ATA seul", ata), ("+ préfixes TU/UG", tu_ug),
        ("+ départ différent de l'arrivée", distinct),
        ("= table propre finale (sans conflit de clé)", clean_df),
        ("Variante : préfixes TU/UG et AT (avions Tunisair sous code AT)", with_at),
    ]
    rows = []
    for name, subset in steps:
        late = int((subset["delay_min_unspecified"] >= 15).sum())
        rows.append({"hypothesis": name, "rows": len(subset), "late_15_rows": late,
                     "late_15_pct": round(100.0 * late / len(subset), 2)})
    return pd.DataFrame(rows)


def clean_tunisair_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Enchaîne toutes les étapes du nettoyage Tunisair (utilisé par le script).

    Args:
        raw_df: Parquet Tunisair consolidé déjà vérifié (S2.01).

    Returns:
        Tuple (table clean, table rejected, lignes du bilan).
    """
    prepared = prepare_tunisair_input(raw_df)
    harmonized = harmonize_tunisair_schema(add_tunisair_datetimes(normalize_tunisair_text(prepared)))
    return split_and_validate_tunisair(harmonized)
