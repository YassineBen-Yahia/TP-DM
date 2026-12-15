"""Identité visuelle et export des figures.

Palette catégorielle validée (palette de référence du skill dataviz, 3 premiers
emplacements : valides en daltonisme pour toutes les paires). Une couleur par
JEU DE DONNÉES, fixe dans toutes les figures (la couleur suit l'entité).
Chaque figure porte : titre français, axes et unités, n, identifiant de source,
et une note de limites ; elle est enregistrée dans results/figure_registry.csv.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
REGISTRY = ROOT / "results" / "figure_registry.csv"

SERIES = {"tunisair": "#257de0", "nyc13": "#f47230", "nyc23": "#00b894"}  # slots 1-3
SINGLE = "#257de0"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"

REGISTRY_FIELDS = ["figure_id", "file_png", "file_svg", "title_fr", "dataset", "n", "interpretation_fr",
                   "limitations_fr"]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT, "axes.edgecolor": "#bdbdbd", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "legend.frameon": False, "svg.fonttype": "none", "axes.prop_cycle": plt.cycler(color=[SINGLE]),
    })


thousands = FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " "))


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def footer(fig, dataset: str, n: int, note: str = "") -> None:
    txt = f"Source : {dataset} — n = {fmt_int(n)}"
    if note:
        txt += f" — {note}"
    fig.text(0.01, 0.005, txt, ha="left", va="bottom", fontsize=7.5, color=TEXT2, wrap=True)


def save_figure(fig, figure_id: str, folder: str, title_fr: str, dataset: str, n: int,
                interpretation_fr: str, limitations_fr: str, formats=("png", "svg")) -> dict:
    out_dir = FIG_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for ext in formats:
        p = out_dir / f"{figure_id}.{ext}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        paths[ext] = p.relative_to(ROOT).as_posix()
    plt.close(fig)
    row = {"figure_id": figure_id, "file_png": paths.get("png", ""), "file_svg": paths.get("svg", ""),
           "title_fr": title_fr, "dataset": dataset, "n": n, "interpretation_fr": interpretation_fr,
           "limitations_fr": limitations_fr}
    _upsert_registry(row)
    return row


def _upsert_registry(row: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if REGISTRY.exists():
        with open(REGISTRY, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["figure_id"] != row["figure_id"]]
    rows.append(row)
    rows.sort(key=lambda r: r["figure_id"])
    tmp = REGISTRY.with_suffix(".part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, REGISTRY)


def barh(ax, labels, values, color=SINGLE, value_fmt=fmt_int, total=None):
    """Barres horizontales triées, étiquettes de valeur sélectives (texte neutre)."""
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=color, height=0.72, edgecolor="white", linewidth=1)
    ax.set_yticks(list(y), labels)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(thousands)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))  # évite le chevauchement des graduations
    vmax = max(values) if len(values) else 0
    for yi, v in zip(y, values):
        lab = value_fmt(v) + (f" ({100*v/total:.1f} %)" if total else "")
        ax.text(v + vmax * 0.01, yi, lab, va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, vmax * 1.22 if vmax else 1)
