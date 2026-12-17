"""Tests unitaires de la Phase 3 : analyse descriptive et tests statistiques."""
from __future__ import annotations

from pathlib import Path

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
