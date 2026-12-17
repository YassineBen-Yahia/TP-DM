"""Tests unitaires des figures de la Phase 3 (impact météorologique A08)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import src.visualization as vis
from src.analysis_figures import fig_A08_weather_impact
from src.descriptive_analysis import enrich_nyc_with_weather

ROOT = Path(__file__).resolve().parents[1]


def test_fig_A08_weather_impact(tmp_path, monkeypatch):
    monkeypatch.setattr(vis, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(vis, "REGISTRY", tmp_path / "results" / "figure_registry.csv")
    monkeypatch.setattr(vis, "ROOT", tmp_path)

    nyc23 = pd.read_parquet(ROOT / "data" / "processed" / "nyc23_clean.parquet")
    nyc23["delay_min"] = nyc23["arr_delay_min"].astype(float)
    nyc23["is_late"] = nyc23["class"].astype(int)
    nyc23_w, match_pct = enrich_nyc_with_weather(nyc23, 2023, ROOT)

    row = fig_A08_weather_impact(nyc23_w, match_pct)
    assert row["figure_id"] == "A08_impact_meteo_nyc23"
    assert row["n"] == 405_045
    assert (tmp_path / row["file_png"]).exists()
    assert (tmp_path / row["file_svg"]).exists()
