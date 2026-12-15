"""Fonctions communes à tous les nettoyages de la Phase 2 (NYC et Tunisair).

Ce module regroupe ce qui ne dépend d'aucun jeu en particulier : lecture vérifiée d'un
Parquet consolidé, contrôles comptables « entrées = retenues + exclues », construction
du bilan par catégorie et écriture atomique des fichiers Parquet.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def load_consolidated_verified(parquet_path: Path, dataset_id: str, report_df: pd.DataFrame) -> pd.DataFrame:
    """Lit un Parquet consolidé et vérifie son effectif et sa traçabilité (étape S2.01).

    Args:
        parquet_path: Chemin du fichier Parquet de data/consolidated/.
        dataset_id: Identifiant du jeu dans consolidation_report.csv (ex. 'nycflights23').
        report_df: Contenu de consolidation_report.csv.

    Returns:
        Le DataFrame lu, inchangé.

    Raises:
        FileNotFoundError: si le Parquet est absent.
        KeyError: si le jeu est absent du rapport de consolidation.
        ValueError: si l'effectif ou la traçabilité (source_file, source_row) est incohérent.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Fichier consolidé introuvable : {parquet_path}")
    matching = report_df.loc[report_df["dataset"] == dataset_id]
    if matching.empty:
        raise KeyError(f"Jeu {dataset_id!r} absent de consolidation_report.csv")

    expected_rows = int(matching["rows_in_parquet"].iloc[0])
    df = pd.read_parquet(parquet_path)
    if len(df) != expected_rows:
        raise ValueError(f"{dataset_id} : {len(df)} lignes lues contre {expected_rows} attendues")
    if df["source_file"].isna().any() or df["source_row"].isna().any():
        raise ValueError(f"{dataset_id} : source_file / source_row manquants")
    if df.duplicated(["source_file", "source_row"]).any():
        raise ValueError(f"{dataset_id} : couple (source_file, source_row) non unique")
    return df


def assert_accounting(clean_df: pd.DataFrame, rejected_df: pd.DataFrame, input_rows: int) -> None:
    """Vérifie que entrées = retenues + exclues, sans chevauchement ni identifiant en double.

    Args:
        clean_df: Table des lignes retenues (doit contenir record_id).
        rejected_df: Table des lignes exclues ou en quarantaine (doit contenir record_id).
        input_rows: Nombre de lignes du Parquet consolidé avant nettoyage.

    Raises:
        AssertionError: dès qu'une règle de conservation est violée.
    """
    if len(clean_df) + len(rejected_df) != input_rows:
        raise AssertionError(f"Bilan non équilibré : {len(clean_df)} + {len(rejected_df)} != {input_rows}")
    if not clean_df["record_id"].is_unique or not rejected_df["record_id"].is_unique:
        raise AssertionError("record_id non unique dans une des deux tables")
    if not set(clean_df["record_id"]).isdisjoint(set(rejected_df["record_id"])):
        raise AssertionError("Une même ligne figure à la fois dans clean et rejected")


def build_ledger(dataset_id: str, clean_df: pd.DataFrame, rejected_df: pd.DataFrame, input_rows: int,
                 retained_description: str, category_descriptions: dict[str, str]) -> list[dict]:
    """Construit le bilan comptable (une ligne par catégorie) d'un jeu nettoyé.

    Args:
        dataset_id: Identifiant du jeu (ex. 'tunisair_zindi').
        clean_df: Table des lignes retenues.
        rejected_df: Table des exclues, avec la colonne rejection_category.
        input_rows: Effectif avant nettoyage (dénominateur des pourcentages).
        retained_description: Phrase décrivant les lignes retenues.
        category_descriptions: Dictionnaire {catégorie de rejet: description}, y compris
            les catégories à zéro ligne (elles restent visibles dans le bilan).

    Returns:
        Liste de dictionnaires prête à devenir un DataFrame (colonnes du bilan).
    """
    def row(disposition: str, category: str, n: int, description: str) -> dict:
        return {"dataset_id": dataset_id, "disposition": disposition, "category": category, "rows": n,
                "pct_of_input": round(100.0 * n / input_rows, 4), "description": description}

    ledger = [row("retained", "clean_completed_flight", len(clean_df), retained_description)]
    for category, description in category_descriptions.items():
        n_cat = int((rejected_df["rejection_category"] == category).sum())
        ledger.append(row("rejected", category, n_cat, description))
    return ledger


def write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    """Écrit un DataFrame en Parquet (Zstd) via un fichier .part puis un renommage atomique.

    Args:
        df: Tableau à sauvegarder.
        out_path: Chemin final du fichier Parquet (dossier créé si besoin).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".part")
    df.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, out_path)
