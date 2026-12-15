"""Nettoyage et harmonisation des vols au départ de New York (nycflights13 et nycflights23).

Étapes : identifiant stable (S2.01), doublons exacts (S2.04), schéma standardisé et cible
`class` sans imputation (S2.05), séparation retenues / exclues et validation (S2.06).
La conversion des dates et heures est dans cleaning_nyc_time.py (S2.02).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning_common import assert_accounting, build_ledger
from .cleaning_nyc_time import add_clean_nyc_datetimes

NYC_TECHNICAL_COLS = {"rownames", "source_file", "source_row", "record_id", "dataset_id", "split"}
NYC_NATURAL_KEY = ["year", "month", "day", "carrier", "flight", "origin", "sched_dep_time"]

NYC_HARMONIZED_COLUMNS = [
    "record_id", "dataset_id", "split", "source_file", "source_row",
    "year", "month", "day", "flight_date",
    "airline_code", "flight_number", "origin_airport", "dest_airport",
    "sched_dep_datetime", "sched_dep_hour_ts", "sched_dep_time_local", "sched_arr_time_local",
    "sched_dep_hour", "sched_dep_minute", "distance_miles", "aircraft_id",
    "flight_status", "actual_dep_datetime", "actual_dep_time_local", "actual_arr_time_local",
    "dep_time_is_2400", "arr_time_is_2400", "dep_delay_min", "arr_delay_min", "air_time_min",
    "class",
]
NYC_REQUIRED_COLUMNS = NYC_HARMONIZED_COLUMNS[:20]  # identité, horaire prévu, route, distance : jamais manquants

NYC_REJECTION_CATEGORIES = {
    "exact_duplicate": "Doublon exact confirmé supprimé",
    "missing_target_probable_cancellation": "Exclu : dep_time et arr_delay manquants (annulation probable)",
    "missing_target_diverted_or_unrecorded": "Exclu : départ réel présent mais arr_delay manquant (dérouté / inconnu)",
}
NYC_REJECTION_REASONS = {
    "exact_duplicate": "Doublon exact confirmé sur toutes les colonnes métier",
    "missing_target_probable_cancellation":
        "dep_time et arr_delay manquants (annulation probable, cible non imputée)",
    "missing_target_diverted_or_unrecorded":
        "Départ enregistré mais arr_delay manquant (vol dérouté ou arrivée inconnue, cible non imputée)",
}


def prepare_nyc_input(df: pd.DataFrame, dataset_id: str, short_key: str) -> pd.DataFrame:
    """Ajoute l'identifiant stable record_id, dataset_id et split à un jeu NYC consolidé.

    Args:
        df: DataFrame lu depuis data/consolidated/ (déjà vérifié).
        dataset_id: 'nycflights13' ou 'nycflights23'.
        short_key: Préfixe court de l'identifiant ('nyc13' ou 'nyc23').

    Returns:
        Copie du DataFrame avec les trois colonnes ajoutées (record_id dérivé de source_row).
    """
    out = df.copy()
    out["record_id"] = short_key + "_" + out["source_row"].astype("int64").astype("string").str.zfill(6)
    out["dataset_id"] = pd.Series(dataset_id, index=out.index, dtype="string")
    out["split"] = pd.Series("all", index=out.index, dtype="string")
    return out


def deduplicate_nyc_exact(df: pd.DataFrame, short_key: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Sépare les doublons exacts confirmés et mesure les collisions sur la clé naturelle de vol.

    Args:
        df: DataFrame NYC préparé (record_id présent).
        short_key: Identifiant court du jeu, repris dans le résumé.

    Returns:
        Tuple (lignes conservées, doublons exacts écartés, dictionnaire de statistiques).
    """
    content_cols = [c for c in df.columns if c not in NYC_TECHNICAL_COLS]
    exact_dup_mask = df.duplicated(subset=content_cols, keep="first")
    kept = df.loc[~exact_dup_mask].copy()
    stats = {
        "dataset": short_key,
        "input_rows": len(df),
        "exact_duplicates_removed": int(exact_dup_mask.sum()),
        "rows_after_exact_dedup": len(kept),
        "rows_sharing_natural_flight_key": int(kept.duplicated(subset=NYC_NATURAL_KEY, keep=False).sum()),
    }
    return kept, df.loc[exact_dup_mask].copy(), stats


def harmonize_nyc_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Applique le schéma standardisé et construit la cible `class` sans aucune imputation.

    `class` vaut 1 si arr_delay >= 15, 0 sinon, et reste <NA> quand arr_delay est absent.

    Args:
        df: DataFrame NYC doté des colonnes temporelles nettoyées.

    Returns:
        DataFrame aux colonnes standardisées (NYC_HARMONIZED_COLUMNS) et typées.
    """
    arr_delay = pd.to_numeric(df["arr_delay"], errors="coerce").astype("float64")
    dep_missing = df["dep_time"].isna()
    status = np.select(
        [dep_missing & arr_delay.isna(), (~dep_missing) & arr_delay.isna()],
        ["probable_cancellation", "diverted_or_missing_arrival"], default="completed")

    target_class = pd.Series(pd.NA, index=df.index, dtype="Int8")
    has_target = arr_delay.notna()
    target_class.loc[has_target] = (arr_delay.loc[has_target] >= 15.0).astype("Int8")

    tailnum = df["tailnum"].astype("string").str.strip().str.upper()
    tailnum = tailnum.where(tailnum.notna() & (tailnum != ""), pd.NA)

    harmonized = pd.DataFrame({
        "record_id": df["record_id"].astype("string"), "dataset_id": df["dataset_id"].astype("string"),
        "split": df["split"].astype("string"), "source_file": df["source_file"].astype("string"),
        "source_row": df["source_row"].astype("int64"),
        "year": df["year_int"], "month": df["month_int"], "day": df["day_int"], "flight_date": df["flight_date"],
        "airline_code": df["carrier"].astype("string").str.strip().str.upper(),
        "flight_number": df["flight"].round().astype("Int64").astype("string"),
        "origin_airport": df["origin"].astype("string").str.strip().str.upper(),
        "dest_airport": df["dest"].astype("string").str.strip().str.upper(),
        "sched_dep_datetime": df["sched_dep_datetime"], "sched_dep_hour_ts": df["sched_dep_hour_ts"],
        "sched_dep_time_local": df["sched_dep_time_local"], "sched_arr_time_local": df["sched_arr_time_local"],
        "sched_dep_hour": df["sched_dep_hour"], "sched_dep_minute": df["sched_dep_minute"],
        "distance_miles": pd.to_numeric(df["distance"], errors="coerce").astype("float64"),
        "aircraft_id": tailnum, "flight_status": pd.Series(status, index=df.index, dtype="string"),
        "actual_dep_datetime": df["actual_dep_datetime"],
        "actual_dep_time_local": df["actual_dep_time_local"], "actual_arr_time_local": df["actual_arr_time_local"],
        "dep_time_is_2400": df["dep_time_is_2400"].astype("bool"),
        "arr_time_is_2400": df["arr_time_is_2400"].astype("bool"),
        "dep_delay_min": pd.to_numeric(df["dep_delay"], errors="coerce").astype("float64"),
        "arr_delay_min": arr_delay,
        "air_time_min": pd.to_numeric(df["air_time"], errors="coerce").astype("float64"),
        "class": target_class,
    })
    return harmonized[NYC_HARMONIZED_COLUMNS]


def split_and_validate_nyc(harmonized_df: pd.DataFrame, exact_dups_raw: pd.DataFrame,
                           input_rows: int, expected_year: int) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Sépare un jeu NYC en tables clean et rejected disjointes et valide toutes les contraintes S2.06.

    Args:
        harmonized_df: Vols harmonisés après dédoublonnage.
        exact_dups_raw: Doublons exacts écartés à l'étape S2.04 (colonnes brutes préparées).
        input_rows: Effectif du Parquet consolidé avant nettoyage.
        expected_year: Année attendue de tous les vols retenus (2013 ou 2023).

    Returns:
        Tuple (table clean, table rejected, lignes du bilan comptable par catégorie).

    Raises:
        AssertionError: si une règle de conservation ou de qualité est violée.
    """
    has_target = harmonized_df["arr_delay_min"].notna()
    clean_df = harmonized_df.loc[has_target].reset_index(drop=True)
    missing = harmonized_df.loc[~has_target].copy()
    missing["rejection_category"] = pd.Series(np.where(
        missing["flight_status"] == "probable_cancellation",
        "missing_target_probable_cancellation", "missing_target_diverted_or_unrecorded"),
        index=missing.index, dtype="string")

    if exact_dups_raw.empty:
        rejected_df = missing.reset_index(drop=True)
    else:
        dups = harmonize_nyc_schema(add_clean_nyc_datetimes(exact_dups_raw))
        dups["rejection_category"] = pd.Series("exact_duplicate", index=dups.index, dtype="string")
        rejected_df = pd.concat([dups, missing], ignore_index=True)
    rejected_df["rejection_reason"] = rejected_df["rejection_category"].map(NYC_REJECTION_REASONS).astype("string")

    assert_accounting(clean_df, rejected_df, input_rows)
    if clean_df["class"].isna().any() or not set(clean_df["class"].unique()).issubset({0, 1}):
        raise AssertionError("Cible class invalide ou manquante dans clean_df")
    if not rejected_df.loc[rejected_df["rejection_category"] != "exact_duplicate", "class"].isna().all():
        raise AssertionError("Imputation interdite détectée dans rejected_df")
    if clean_df[NYC_REQUIRED_COLUMNS].isna().any().any():
        raise AssertionError("Valeurs manquantes inattendues sur les colonnes connues à H-1")
    if not (clean_df["year"] == expected_year).all() or not (clean_df["distance_miles"] > 0).all():
        raise AssertionError("Année ou distance invalide dans clean_df")

    ledger = build_ledger(str(harmonized_df["dataset_id"].iloc[0]), clean_df, rejected_df, input_rows,
                          "Vol terminé avec arr_delay_min et cible binaire class valides",
                          NYC_REJECTION_CATEGORIES)
    return clean_df, rejected_df, ledger


def clean_nyc_dataset(raw_df: pd.DataFrame, dataset_id: str, short_key: str,
                      expected_year: int) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Enchaîne toutes les étapes du nettoyage d'un jeu NYC (utilisé par le script).

    Args:
        raw_df: Parquet consolidé déjà vérifié (S2.01).
        dataset_id: 'nycflights13' ou 'nycflights23'.
        short_key: 'nyc13' ou 'nyc23'.
        expected_year: Année attendue des vols.

    Returns:
        Tuple (table clean, table rejected, lignes du bilan).
    """
    prepared = prepare_nyc_input(raw_df, dataset_id, short_key)
    kept, exact_dups, _ = deduplicate_nyc_exact(prepared, short_key)
    harmonized = harmonize_nyc_schema(add_clean_nyc_datetimes(kept))
    return split_and_validate_nyc(harmonized, exact_dups, len(raw_df), expected_year)
