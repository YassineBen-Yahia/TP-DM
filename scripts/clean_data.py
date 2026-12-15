#!/usr/bin/env python3
"""SmartDelay — nettoyage et harmonisation des données (Phase 2).

Exemple :
    python scripts/clean_data.py

Entrées : data/consolidated/*.parquet
Sorties : data/processed/{nyc13,nyc23,tunisair}_{clean,rejected}.parquet et results/cleaning_summary.csv
Les fichiers Tunisair ne doivent jamais être publiés (règles du concours Zindi).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import run_cleaning  # noqa: E402


def main() -> int:
    """Lance le nettoyage complet et affiche le bilan par jeu.

    Returns:
        Code de sortie du programme (0 si tout s'est bien passé).
    """
    summary = run_cleaning(ROOT)
    print(summary.to_string(index=False))
    print("Nettoyage terminé : entrées = retenues + exclues vérifié pour chaque jeu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
