#!/usr/bin/env python3
"""SmartDelay — Phase 3 : Analyse descriptive et visualisations.

Exemple :
    python scripts/run_analysis.py

Entrées : data/processed/{tunisair,nyc13,nyc23}_clean.parquet (+ weather.csv / airlines.csv)
Sorties :
    - results/analysis/*.csv (statistiques descriptives, tests)
    - figures/analysis/A01..A07, A09.{png,svg}
    - results/figure_registry.csv (mis à jour)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis_figures import generate_all_analysis_figures  # noqa: E402
from src.descriptive_analysis import run_descriptive_pipeline  # noqa: E402


def main() -> int:
    print("1/2 — Analyse descriptive et tests statistiques...")
    desc_res = run_descriptive_pipeline(ROOT)
    print(desc_res["global_summary"][[
        "label_fr", "n_flights", "delay_rate_15_pct", "severe_rate_60_pct",
        "mean_delay_min", "median_min", "p90_min",
    ]].to_string(index=False))

    print("\n2/2 — Génération des 8 figures (PNG + SVG)...")
    fig_rows = generate_all_analysis_figures(desc_res)
    for r in fig_rows:
        print(f"  [OK] {r['figure_id']} -> {r['file_png']}")
    print("\nAnalyse descriptive terminée avec succès.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
