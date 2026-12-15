"""Profilage descriptif générique."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import SPECS, DatasetSpec


def file_size_mb(path: Path) -> float:
    return round(Path(path).stat().st_size / 1e6, 3)


def overview(df: pd.DataFrame, spec: DatasetSpec, original_files: list[Path] | None = None) -> dict:
    """Dimensions, couverture temporelle et cardinalités principales."""
    technical = {"split"}  # ajoutée par la consolidation, pas une colonne d'origine
    cols = [c for c in df.columns if not c.startswith("x_") and c not in spec.exclude_from_stats
            and c not in technical]
    d = df[spec.date_col]
    out = {
        "dataset": spec.key, "label": spec.label_fr, "rows": len(df), "original_columns": len(cols),
        "first_date": d.min().date().isoformat() if d.notna().any() else None,
        "last_date": d.max().date().isoformat() if d.notna().any() else None,
        "distinct_days": int(d.dt.normalize().nunique()),
        "distinct_flight_ids": int(df[spec.flight_id_cols].drop_duplicates().shape[0]),
        "distinct_origins": int(df[spec.origin_col].nunique()),
        "distinct_destinations": int(df[spec.dest_col].nunique()),
        "distinct_airlines": int(df[spec.airline_col].nunique()) if spec.airline_col else None,
        "distinct_routes": int((df[spec.origin_col] + "-" + df[spec.dest_col]).nunique()),
        "distinct_aircraft": int(df[spec.aircraft_col].nunique()) if spec.aircraft_col else None,
        "consolidated_size_mb": file_size_mb(spec.path),
        "original_size_mb": round(sum(file_size_mb(p) for p in original_files), 3) if original_files else None,
    }
    return out


def schema_table(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        if c.startswith("x_") or c in spec.exclude_from_stats:
            continue
        s = df[c]
        ex = s.dropna()
        rows.append({"dataset": spec.key, "column": c, "dtype": str(s.dtype),
                     "non_null": int(s.notna().sum()), "distinct": int(s.nunique(dropna=True)),
                     "example": str(ex.iloc[0]) if len(ex) else ""})
    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    rows = []
    for c in spec.numeric_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        q = s.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        rows.append({"dataset": spec.key, "variable": c, "count": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "mean": s.mean(), "std": s.std(), "min": s.min(),
                     "p01": q[0.01], "p25": q[0.25], "median": q[0.5], "p75": q[0.75], "p99": q[0.99],
                     "max": s.max(), "skewness": s.skew()})
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame, spec: DatasetSpec, top: int = 5) -> pd.DataFrame:
    rows = []
    for c in spec.categorical_cols:
        s = df[c]
        vc = s.value_counts(dropna=True)
        rows.append({"dataset": spec.key, "variable": c, "count": int(s.notna().sum()),
                     "cardinality": int(s.nunique()),
                     "top_values": " ; ".join(f"{k!s} ({v}, {100*v/len(s):.1f} %)" for k, v in vc.head(top).items()),
                     "top1_share_pct": round(100 * vc.iloc[0] / len(s), 2) if len(vc) else None})
    return pd.DataFrame(rows)


def monthly_counts(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    m = df[spec.date_col].dt.to_period("M").astype(str)
    return m.value_counts().sort_index().rename_axis("month").reset_index(name="flights").assign(dataset=spec.key)


def date_coverage(dates: pd.Series) -> dict:
    """Couverture : premier/dernier jour, jours couverts et jours manquants dans l'intervalle."""
    d = pd.to_datetime(dates, errors="coerce").dropna().dt.normalize()
    if d.empty:
        return {"first": None, "last": None, "days_covered": 0, "days_in_span": 0, "missing_days": 0}
    span = pd.date_range(d.min(), d.max(), freq="D")
    covered = d.unique()
    return {"first": d.min().date().isoformat(), "last": d.max().date().isoformat(),
            "days_covered": int(len(covered)), "days_in_span": int(len(span)),
            "missing_days": int(len(span) - len(covered))}
