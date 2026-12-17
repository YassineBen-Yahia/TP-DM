#!/usr/bin/env python3
"""SmartDelay — Phase 3 : Analyse descriptive, visualisations et clustering des routes.

Exemple :
    python scripts/run_analysis.py

Entrées : data/processed/{tunisair,nyc13,nyc23}_clean.parquet (+ weather.csv / airlines.csv / airports.csv)
Sorties :
    - results/analysis/*.csv (statistiques descriptives, tests, clustering)
    - figures/analysis/A01..A07, A09 (descriptif) et A10..A14 (clustering) .{png,svg}
    - results/figure_registry.csv (mis à jour)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis_figures import generate_all_analysis_figures  # noqa: E402
from src.clustering import run_clustering_pipeline  # noqa: E402
from src.clustering_figures import generate_all_clustering_figures  # noqa: E402
from src.descriptive_analysis import run_descriptive_pipeline  # noqa: E402


def main() -> int:
    print("1/4 — Analyse descriptive et tests statistiques...")
    desc_res = run_descriptive_pipeline(ROOT)
    print(desc_res["global_summary"][[
        "label_fr", "n_flights", "delay_rate_15_pct", "severe_rate_60_pct",
        "mean_delay_min", "median_min", "p90_min",
    ]].to_string(index=False))

    print("\n2/4 — Génération des 8 figures descriptives (PNG + SVG)...")
    for r in generate_all_analysis_figures(desc_res):
        print(f"  [OK] {r['figure_id']} -> {r['file_png']}")

    print("\n3/4 — Clustering des routes (K-Means + CAH Ward)...")
    clu_res = run_clustering_pipeline(ROOT, dfs=desc_res["dfs"])
    print(clu_res["summary"].to_string(index=False))
    print(f"  Stabilité NYC 2013 vs 2023 : ARI = {clu_res['stability']['ari']:.3f} "
          f"sur {clu_res['stability']['n_common_routes']} routes communes")

    print("\n4/4 — Génération des 5 figures de clustering (PNG + SVG)...")
    for r in generate_all_clustering_figures(clu_res):
        print(f"  [OK] {r['figure_id']} -> {r['file_png']}")
    print("\nAnalyse descriptive et clustering terminés avec succès.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
