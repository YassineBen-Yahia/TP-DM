"""Consolidation des fichiers bruts.

Principes : aucune ligne supprimée, aucune valeur modifiée ou imputée, aucun
dédoublonnage. Chaque enregistrement consolidé porte `source_file` (fichier
d'origine) et `source_row` (numéro de ligne de données, 1 = première ligne
après l'en-tête). Traitement par blocs (chunks) pour les gros fichiers.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACE_COLS = ["source_file", "source_row"]


@dataclass
class FileContribution:
    dataset: str
    source_file: str
    rows: int
    columns: int
    schema_hash: str
    column_names: str


def schema_hash(columns: Sequence[str]) -> str:
    return hashlib.sha256("|".join(columns).encode()).hexdigest()[:12]


def read_header(path: str | os.PathLike) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def compare_schemas(paths: Sequence[str | os.PathLike]) -> pd.DataFrame:
    """Compare les en-têtes : une ligne par (fichier, colonne) avec présence / position."""
    headers = {Path(p).name: read_header(p) for p in paths}
    all_cols = list(dict.fromkeys(c for h in headers.values() for c in h))
    rows = []
    for f, h in headers.items():
        for c in all_cols:
            rows.append({"file": f, "column": c, "present": c in h,
                         "position": h.index(c) if c in h else None})
    df = pd.DataFrame(rows)
    df["schema_hash"] = df["file"].map({f: schema_hash(h) for f, h in headers.items()})
    return df


def infer_column_kinds(paths: Sequence[str | os.PathLike], chunksize: int, na_values=None) -> dict[str, str]:
    """Première passe : une colonne est 'numeric' si toutes ses valeurs non nulles
    sont numériques dans TOUS les fichiers, sinon 'string'. Garantit un schéma
    Parquet stable entre blocs et entre fichiers mensuels."""
    kinds: dict[str, str] = {}
    for p in paths:
        for chunk in pd.read_csv(p, chunksize=chunksize, dtype=str, keep_default_na=True,
                                 na_values=na_values, low_memory=False):
            for c in chunk.columns:
                if kinds.get(c) == "string":
                    continue
                s = chunk[c].dropna()
                num = pd.to_numeric(s, errors="coerce")
                kinds[c] = "numeric" if num.notna().all() else "string"
    return kinds


def consolidate_csv_files(dataset: str, paths: Sequence[str | os.PathLike], out_parquet: str | os.PathLike, *,
                          source_labels: Sequence[str] | None = None, all_string: bool = False,
                          chunksize: int = 200_000, extra_constant_cols: Sequence[dict] | None = None,
                          out_csv: str | os.PathLike | None = None) -> tuple[pd.DataFrame, dict]:
    """Consolide des CSV de même jeu de données en un Parquet (et un CSV optionnel).

    - all_string=True : toutes les valeurs restent du texte brut, y compris les
      chaînes vides (keep_default_na=False) -> fidélité maximale (Tunisair).
    - sinon : typage stable numérique / texte déterminé sur l'ensemble des fichiers.
    Retourne (tableau des contributions par fichier, rapport de vérification).
    """
    paths = [Path(p) for p in paths]
    labels = list(source_labels) if source_labels else [p.name for p in paths]
    extra_constant_cols = extra_constant_cols or [{} for _ in paths]
    headers = [read_header(p) for p in paths]
    union = list(dict.fromkeys(c for h in headers for c in h))
    kinds = {c: "string" for c in union} if all_string else infer_column_kinds(paths, chunksize)
    extra_keys = list(dict.fromkeys(k for d in extra_constant_cols for k in d))
    fields = []
    for c in union:
        fields.append(pa.field(c, pa.string() if kinds.get(c, "string") == "string" else pa.float64()))
    fields += [pa.field(k, pa.string()) for k in extra_keys]
    fields += [pa.field("source_file", pa.string()), pa.field("source_row", pa.int64())]
    schema = pa.schema(fields)

    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_name(out_parquet.name + ".part")
    csv_tmp = Path(str(out_csv) + ".part") if out_csv else None
    contributions: list[FileContribution] = []
    total_written = 0
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    first_csv_block = True
    try:
        for p, label, hdr, extra in zip(paths, labels, headers, extra_constant_cols):
            n_file = 0
            reader = pd.read_csv(p, chunksize=chunksize, dtype=str, keep_default_na=not all_string,
                                 low_memory=False)
            for chunk in reader:
                for c in union:  # colonnes absentes d'un fichier -> nulles (schéma union)
                    if c not in chunk.columns:
                        chunk[c] = None
                chunk = chunk[union]
                for c in union:
                    if kinds.get(c) == "numeric":
                        chunk[c] = pd.to_numeric(chunk[c], errors="raise").astype("float64")
                for k in extra_keys:
                    chunk[k] = extra.get(k)
                chunk["source_file"] = label
                chunk["source_row"] = range(n_file + 1, n_file + 1 + len(chunk))
                table = pa.Table.from_pandas(chunk, schema=schema, preserve_index=False)
                writer.write_table(table)
                if csv_tmp is not None:
                    chunk.to_csv(csv_tmp, mode="w" if first_csv_block else "a", header=first_csv_block,
                                 index=False)
                    first_csv_block = False
                n_file += len(chunk)
            contributions.append(FileContribution(dataset, label, n_file, len(hdr), schema_hash(hdr),
                                                  "|".join(hdr)))
            total_written += n_file
    finally:
        writer.close()
    os.replace(tmp, out_parquet)
    if csv_tmp is not None:
        os.replace(csv_tmp, out_csv)

    n_parquet = pq.ParquetFile(out_parquet).metadata.num_rows
    expected = sum(c.rows for c in contributions)
    report = {
        "dataset": dataset, "input_files": len(paths), "rows_expected_sum_inputs": expected,
        "rows_written": total_written, "rows_in_parquet": n_parquet,
        "row_count_preserved": expected == n_parquet == total_written,
        "schemas_identical": len({c.schema_hash for c in contributions}) == 1,
        "columns_union": len(union), "output": out_parquet.name,
    }
    if not report["row_count_preserved"]:
        raise AssertionError(f"Perte de lignes lors de la consolidation de {dataset}: {report}")
    return pd.DataFrame([asdict(c) for c in contributions]), report


def count_csv_data_rows(path: str | os.PathLike, chunksize: int = 500_000) -> int:
    """Compte les enregistrements CSV (gère les champs multi-lignes entre guillemets)."""
    return sum(len(c) for c in pd.read_csv(path, chunksize=chunksize, dtype=str, usecols=[0]))
