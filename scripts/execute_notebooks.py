#!/usr/bin/env python3
"""Exécute les notebooks dans l'ordre avec un noyau Jupyter neuf (nbclient),
enregistre les sorties dans les .ipynb, exporte en HTML et journalise
statut et durée dans results/notebook_execution_log.csv."""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
ORDER = [
    "01_business_and_data_sources.ipynb",
    "02_data_understanding.ipynb",
    "03_data_quality_audit.ipynb",
    "04_data_cleaning.ipynb",
    "05_descriptive_analysis_and_clustering.ipynb",
]


def run(name: str) -> dict:
    path = ROOT / "notebooks" / name
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    t0 = time.time()
    status, err = "success", ""
    try:
        client.execute()  # démarre un noyau neuf pour chaque notebook
    except CellExecutionError as exc:
        status, err = "error", str(exc).splitlines()[0][:300]
    dur = round(time.time() - t0, 1)
    nbformat.write(nb, path)
    n_err = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error")
    n_code = sum(1 for c in nb.cells if c.cell_type == "code")
    n_exec = sum(1 for c in nb.cells if c.cell_type == "code" and c.get("execution_count"))
    html, _ = HTMLExporter().from_notebook_node(nb)
    out = ROOT / "exports" / "notebooks_html" / name.replace(".ipynb", ".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return {"notebook": name, "status": status if n_err == 0 else "error", "duration_s": dur, "code_cells": n_code,
            "executed_cells": n_exec, "error_outputs": n_err, "message": err,
            "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


if __name__ == "__main__":
    rows = []
    for name in ORDER:
        r = run(name)
        print(r)
        rows.append(r)
    log = ROOT / "results" / "notebook_execution_log.csv"
    with open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sys.exit(0 if all(r["status"] == "success" for r in rows) else 1)
