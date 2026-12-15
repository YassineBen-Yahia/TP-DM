#!/usr/bin/env python3
"""SmartDelay — pipeline d'acquisition des données réelles.

Exemples :
    python scripts/download_data.py                                   # toutes les sources
    python scripts/download_data.py --sources nycflights13 ourairports
    python scripts/download_data.py --bts-start 2024-01 --bts-end 2024-12
    python scripts/download_data.py --zindi-train ~/Téléchargements/Train.csv \
        --zindi-test ~/Téléchargements/Test.csv

Les données Zindi (Tunisair) exigent un compte : elles sont importées depuis des
fichiers locaux (aucun contournement d'authentification).
Sorties : data/manifests/acquisition_manifest.{csv,json} et source_registry.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.acquisition import (  # noqa: E402
    ManifestEntry, bts_month_range, download_file, entry_for_file, rel, safe_extract_zip,
    sha256_file, utc_now, validate_file, write_manifest,
)

REGISTRY_FIELDS = ["dataset_id", "group", "provider", "method", "status", "files_ok", "files_failed",
                   "attempted_urls", "last_message", "licence", "redistribution", "documentation",
                   "remaining_action", "checked_utc"]


def load_yaml(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def copy_atomic(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


# ------------------------------------------------------------------ handlers
def handle_http(src: dict, cfg: dict, force: bool) -> tuple[list[ManifestEntry], dict]:
    entries, ok, failed, msgs = [], 0, 0, []
    target = ROOT / src["target_dir"]
    for url in src["urls"]:
        name = url.split("?")[0].rstrip("/").split("/")[-1] or "download"
        if "?" in url and src.get("expected_format") in ("json", "csv"):
            name = f"{src['id']}.{src['expected_format']}"
        dest = target / name
        print(f"[{src['id']}] {url}")
        res = download_file(url, dest, timeout=cfg["http"]["timeout_seconds"],
                            max_retries=cfg["http"]["max_retries"], backoff=cfg["http"]["backoff_seconds"],
                            chunk=cfg["http"]["chunk_bytes"], expected_format=src.get("expected_format"),
                            force=force)
        print(f"    -> {res['status']} : {res['message']}")
        entries.append(entry_for_file(src, url, dest, res["status"], res["message"]))
        if res["status"] in ("downloaded", "cached"):
            ok += 1
        else:
            failed += 1
            entries[-1].file_path = ""
        msgs.append(res["message"])
    return entries, {"files_ok": ok, "files_failed": failed, "attempted_urls": len(src["urls"]),
                     "last_message": msgs[-1] if msgs else ""}


def handle_bts(src: dict, cfg: dict, force: bool, start: str, end: str, stop_after: int) -> tuple[list, dict]:
    """Archives mensuelles BTS, traitées une par une (jamais toutes en mémoire)."""
    entries, ok, failed, consecutive_refusals, last = [], 0, 0, 0, ""
    months = bts_month_range(start, end)
    target = ROOT / src["target_dir"] / "zip"
    for i, (y, m) in enumerate(months):
        url = src["url_template"].format(year=y, month=m)
        dest = target / url.split("/")[-1]
        print(f"[bts_ontime] {y}-{m:02d}")
        res = download_file(url, dest, timeout=cfg["http"]["timeout_seconds"],
                            max_retries=cfg["http"]["max_retries"], backoff=cfg["http"]["backoff_seconds"],
                            expected_format="zip", force=force)
        print(f"    -> {res['status']} : {res['message']}")
        e = entry_for_file(src, url, dest, res["status"], res["message"])
        e.coverage = f"{y}-{m:02d}"
        if res["status"] in ("downloaded", "cached"):
            ok += 1
            consecutive_refusals = 0
            safe_extract_zip(dest, ROOT / src["target_dir"] / "csv" / f"{y}_{m:02d}")
        else:
            failed += 1
            e.file_path = ""
            consecutive_refusals += 1 if res.get("http_status") == 403 else 0
        entries.append(e)
        last = res["message"]
        if stop_after and consecutive_refusals >= stop_after:
            remaining = months[i + 1:]
            print(f"    -> {consecutive_refusals} refus réseau consécutifs : "
                  f"{len(remaining)} mois restants marqués 'not_attempted'")
            for (yy, mm) in remaining:
                u = src["url_template"].format(year=yy, month=mm)
                ne = entry_for_file(src, u, Path("/nonexistent"), "not_attempted",
                                    "non tenté : hôte refusé par le réseau pour les mois précédents")
                ne.coverage = f"{yy}-{mm:02d}"
                entries.append(ne)
            break
    return entries, {"files_ok": ok, "files_failed": failed, "attempted_urls": ok + failed,
                     "last_message": last}


def handle_zindi(src: dict, args) -> tuple[list, dict]:
    target = ROOT / src["target_dir"]
    entries, msgs = [], []
    provided = {"Train.csv": args.zindi_train, "Test.csv": args.zindi_test}
    for name in src["expected_files"]:
        dest = target / name
        given = Path(provided[name]).expanduser() if provided.get(name) else None
        if given and given.exists():
            ok, msg, _ = validate_file(given, "csv")
            if not ok:
                msgs.append(f"{name}: fichier fourni invalide ({msg})")
                continue
            if not dest.exists() or sha256_file(dest) != sha256_file(given):
                copy_atomic(given, dest)
            status, how = "imported", f"importé depuis un fichier local ({msg})"
        elif dest.exists():
            status, how = "cached", "déjà présent dans data/raw (import antérieur)"
        else:
            msgs.append(f"{name}: non disponible — action manuelle requise")
            entries.append(entry_for_file(src, src["documentation"], Path("/nonexistent"),
                                          "manual_action_required",
                                          "connexion Zindi + acceptation des règles nécessaires"))
            continue
        entries.append(entry_for_file(src, src["documentation"], dest, status, how))
        msgs.append(f"{name}: {status}")
    n_ok = sum(e.status in ("imported", "cached") for e in entries)
    return entries, {"files_ok": n_ok, "files_failed": len(src["expected_files"]) - n_ok,
                     "attempted_urls": 0, "last_message": " ; ".join(msgs)}


def convert_rda(src: dict, entries: list[ManifestEntry]) -> list[ManifestEntry]:
    """Conversion .rda -> .csv (format uniquement, valeurs inchangées)."""
    import pyreadr
    out = []
    conv_dir = ROOT / src["target_dir"] / "converted_csv"
    conv_dir.mkdir(parents=True, exist_ok=True)
    for e in list(entries):
        if not e.file_path or not e.file_path.endswith(".rda"):
            continue
        rda = ROOT / e.file_path
        objs = pyreadr.read_r(str(rda))
        for name, df in objs.items():
            dest = conv_dir / f"{name}.csv"
            tmp = dest.with_name(dest.name + ".part")
            df.to_csv(tmp, index=False)
            os.replace(tmp, dest)
            d = entry_for_file(src, e.original_url, dest, "derived",
                               f"converti depuis {Path(e.file_path).name} via pyreadr ({len(df)} lignes, "
                               f"{df.shape[1]} colonnes) ; valeurs inchangées",
                               kind="transformed (conversion de format .rda -> .csv)")
            out.append(d)
            print(f"    -> converti {rda.name} -> {dest.name} ({len(df)} lignes)")
    return out


def crosscheck_nycflights13(entries: list[ManifestEntry]) -> str:
    """Compare le CSV Rdatasets au paquet PyPI nycflights13 (si installé)."""
    try:
        import nycflights13 as nf
        import pandas as pd
    except ImportError:
        return "paquet PyPI nycflights13 absent : recoupement non effectué"
    res = []
    for e in entries:
        if e.file_path and e.file_path.endswith(".csv"):
            name = Path(e.file_path).stem
            if hasattr(nf, name):
                n_csv = sum(1 for _ in open(ROOT / e.file_path, encoding="utf-8")) - 1
                n_pkg = len(getattr(nf, name))
                res.append(f"{name}: CSV={n_csv} lignes physiques, PyPI={n_pkg}")
    return " ; ".join(res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="*", help="identifiants des sources (défaut : toutes)")
    ap.add_argument("--bts-start", default=None, help="AAAA-MM (défaut : config)")
    ap.add_argument("--bts-end", default=None, help="AAAA-MM (défaut : config)")
    ap.add_argument("--bts-stop-after-refusals", type=int, default=3,
                    help="arrêter BTS après N refus réseau consécutifs (0 = tout tenter)")
    ap.add_argument("--zindi-train", default=os.environ.get("SMARTDELAY_ZINDI_TRAIN"))
    ap.add_argument("--zindi-test", default=os.environ.get("SMARTDELAY_ZINDI_TEST"))
    ap.add_argument("--force", action="store_true", help="retélécharger même si présent")
    args = ap.parse_args(argv)

    sources = load_yaml(ROOT / "config" / "sources.yaml")["sources"]
    cfg = load_yaml(ROOT / "config" / "project.yaml")
    wanted = set(args.sources) if args.sources else None

    manifest_csv = ROOT / "data" / "manifests" / "acquisition_manifest.csv"
    registry_csv = ROOT / "data" / "manifests" / "source_registry.csv"
    # conserver les entrées des sources non relancées
    previous_manifest, previous_registry = [], {}
    if wanted and manifest_csv.exists():
        with open(manifest_csv, encoding="utf-8") as f:
            previous_manifest = [r for r in csv.DictReader(f) if r["dataset_id"] not in wanted]
    if wanted and registry_csv.exists():
        with open(registry_csv, encoding="utf-8") as f:
            previous_registry = {r["dataset_id"]: r for r in csv.DictReader(f) if r["dataset_id"] not in wanted}

    all_entries: list = []
    registry: dict = dict(previous_registry)
    zindi_dir = ROOT / "data/raw/tunisia/zindi"
    for src in sources:
        if wanted and src["id"] not in wanted:
            continue
        method = src["method"]
        print(f"\n=== {src['id']} ({method}) ===")
        if method == "http":
            entries, info = handle_http(src, cfg, args.force)
            if src["id"] == "nycflights23" and info["files_ok"]:
                entries += convert_rda(src, entries)
            if src["id"] == "nycflights13" and info["files_ok"]:
                info["last_message"] += " ; recoupement : " + crosscheck_nycflights13(entries)
        elif method == "bts_monthly":
            entries, info = handle_bts(src, cfg, args.force, args.bts_start or src["default_start"],
                                       args.bts_end or src["default_end"], args.bts_stop_after_refusals)
        elif method == "local_import" and src["id"] == "tunisair_zindi":
            entries, info = handle_zindi(src, args)
        elif method == "evaluated_only":
            entries = []
            info = {"files_ok": 0, "files_failed": 0, "attempted_urls": 0, "last_message": src["notes"]}
        else:
            print(f"méthode inconnue : {method}")
            continue
        all_entries += entries
        if method == "evaluated_only":
            status = "evaluated_not_collected"
        elif info["files_ok"] and not info["files_failed"]:
            status = "acquired"
        elif info["files_ok"]:
            status = "partial"
        elif any(getattr(e, "status", "") == "manual_action_required" for e in entries):
            status = "manual_action_required"
        else:
            status = "unavailable"
        remaining = ""
        if status in ("unavailable", "partial"):
            remaining = f"Relancer : python scripts/download_data.py --sources {src['id']}"
        elif status == "manual_action_required":
            remaining = ("Se connecter à la plateforme, accepter les règles, télécharger puis relancer avec "
                         "--zindi-train/--zindi-test")
        registry[src["id"]] = {
            "dataset_id": src["id"], "group": src["group"], "provider": src["provider"], "method": method,
            "status": status, **info, "licence": src.get("licence", ""),
            "redistribution": src.get("redistribution", ""), "documentation": src.get("documentation", ""),
            "remaining_action": remaining, "checked_utc": utc_now(),
        }
        print(f"  => statut : {status}")

    write_manifest(previous_manifest + all_entries, manifest_csv,
                   ROOT / "data" / "manifests" / "acquisition_manifest.json")
    with open(registry_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        w.writeheader()
        order = [s["id"] for s in sources]
        for sid in order:
            if sid in registry:
                w.writerow({k: registry[sid].get(k, "") for k in REGISTRY_FIELDS})
    print(f"\nManifeste : {rel(manifest_csv)}\nRegistre  : {rel(registry_csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
