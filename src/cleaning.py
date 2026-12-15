"""Point d'entrée de la Phase 2 : nettoyage et harmonisation des trois jeux de vols.

Lit data/consolidated/, applique le nettoyage NYC puis Tunisair, valide la conservation des lignes
(entrées = retenues + exclues) et écrit data/processed/ ainsi que results/cleaning_summary.csv.
Les données Tunisair (Zindi) sont facultatives : si elles sont absentes, seul NYC est traité.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cleaning_common import load_consolidated_verified, write_parquet_atomic
from .cleaning_nyc import clean_nyc_dataset
from .cleaning_tunisair import clean_tunisair_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NYC_DATASETS = [  # (préfixe court, identifiant du rapport, fichier consolidé, année)
    ("nyc13", "nycflights13", "nyc13_flights.parquet", 2013),
    ("nyc23", "nycflights23", "nyc23_flights.parquet", 2023),
]
TUNISAIR_FILE = "tunisair_flights.parquet"


def run_cleaning(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Exécute tout le nettoyage et écrit les tables propres, les rejets et le bilan.

    Args:
        root: Racine du projet (contient data/ et results/).

    Returns:
        Le bilan comptable complet (une ligne par jeu et par catégorie).

    Raises:
        FileNotFoundError, ValueError, AssertionError: si une entrée ou une règle de validation échoue.
    """
    consolidated, processed = root / "data" / "consolidated", root / "data" / "processed"
    report = pd.read_csv(consolidated / "consolidation_report.csv")
    ledger: list[dict] = []

    for short_key, dataset_id, filename, year in NYC_DATASETS:
        raw = load_consolidated_verified(consolidated / filename, dataset_id, report)
        clean_df, rejected_df, rows = clean_nyc_dataset(raw, dataset_id, short_key, year)
        write_parquet_atomic(clean_df, processed / f"{short_key}_clean.parquet")
        write_parquet_atomic(rejected_df, processed / f"{short_key}_rejected.parquet")
        ledger += rows

    if (consolidated / TUNISAIR_FILE).exists():
        raw = load_consolidated_verified(consolidated / TUNISAIR_FILE, "tunisair_zindi", report)
        clean_df, rejected_df, rows = clean_tunisair_dataset(raw)
        write_parquet_atomic(clean_df, processed / "tunisair_clean.parquet")
        write_parquet_atomic(rejected_df, processed / "tunisair_rejected.parquet")
        ledger += rows
    else:
        print(f"Tunisair ignoré : {TUNISAIR_FILE} absent (données Zindi à importer localement).")

    summary = pd.DataFrame(ledger)
    (root / "results").mkdir(exist_ok=True)
    summary.to_csv(root / "results" / "cleaning_summary.csv", index=False)
    return summary
