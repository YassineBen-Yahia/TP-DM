"""Acquisition robuste de données réelles .

Fonctions réutilisables : téléchargement HTTP avec retries bornés et écriture
atomique, validation de format (détection des pages HTML d'erreur), extraction
sûre d'archives (anti path-traversal), SHA-256, manifeste et registre des sources.
Aucune donnée n'est générée ici : on télécharge ou on importe des fichiers réels.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_FIELDS = [
    "dataset_id", "provider", "group", "original_url", "download_timestamp_utc",
    "file_path", "file_size_bytes", "sha256", "status", "coverage", "licence",
    "redistribution_permitted", "original_or_transformed", "detected_format",
    "message",
]

NON_RETRYABLE_STATUS = {400, 401, 403, 404, 405, 407, 410, 451}


class DownloadError(Exception):
    """Erreur de téléchargement non récupérable ou après épuisement des retries."""


# ----------------------------------------------------------------- utilitaires
def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: str | os.PathLike) -> str:
    """Chemin relatif à la racine du projet (jamais de chemin machine absolu)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.name


# ------------------------------------------------------------ validation format
HTML_MARKERS = (b"<!doctype html", b"<html", b"<head", b"<body", b"<title")


def looks_like_html(head: bytes) -> bool:
    h = head.lstrip().lower()[:2048]
    return any(m in h for m in HTML_MARKERS)


def detect_format(path: str | os.PathLike) -> str:
    """Détecte le format réel d'un fichier à partir de ses octets."""
    with open(path, "rb") as f:
        head = f.read(4096)
    if not head:
        return "empty"
    if head.startswith(b"PK\x03\x04"):
        return "zip"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"BZh"):
        return "bzip2"          # les .rda R sont souvent compressés bzip2
    if head.startswith(b"\xfd7zXZ"):
        return "xz"
    if head.startswith(b"RDX") or head.startswith(b"RDA"):
        return "rda"
    if looks_like_html(head):
        return "html"
    stripped = head.lstrip()
    if stripped[:1] in (b"{", b"["):
        return "json"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        try:
            head.decode("latin-1")
        except Exception:  # pragma: no cover
            return "binary"
    return "text"


def validate_csv(path: str | os.PathLike, min_columns: int = 2, sample_lines: int = 50) -> tuple[bool, str]:
    """Vérifie qu'un fichier est un CSV plausible (et pas une page HTML)."""
    fmt = detect_format(path)
    if fmt == "html":
        return False, "page HTML reçue à la place d'un CSV"
    if fmt == "empty":
        return False, "fichier vide"
    if fmt != "text":
        return False, f"format binaire inattendu ({fmt})"
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        lines = [l for _, l in zip(range(sample_lines), f)]
    if len(lines) < 2:
        return False, "moins de deux lignes (en-tête + données)"
    try:
        dialect = csv.Sniffer().sniff("".join(lines[:10]), delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    rows = list(csv.reader(lines, delimiter=delim))
    ncols = len(rows[0])
    if ncols < min_columns:
        return False, f"seulement {ncols} colonne(s) détectée(s)"
    bad = sum(1 for r in rows[1:] if r and len(r) != ncols)
    if bad > max(1, len(rows) // 10):
        return False, f"{bad} lignes d'échantillon avec un nombre de colonnes incohérent"
    return True, f"CSV valide ({ncols} colonnes, séparateur '{delim}')"


def validate_file(path: str | os.PathLike, expected: str | None) -> tuple[bool, str, str]:
    """Retourne (valide, message, format détecté)."""
    fmt = detect_format(path)
    if expected is None:
        return fmt not in ("html", "empty"), f"format détecté : {fmt}", fmt
    if expected == "csv":
        ok, msg = validate_csv(path)
        return ok, msg, fmt
    if expected == "json":
        if fmt != "json":
            return False, f"JSON attendu, {fmt} reçu", fmt
        try:
            with open(path, "r", encoding="utf-8") as f:
                json.load(f)
        except Exception as exc:
            return False, f"JSON invalide : {exc}", fmt
        return True, "JSON valide", fmt
    if expected == "zip":
        if fmt != "zip" or not zipfile.is_zipfile(path):
            return False, f"ZIP attendu, {fmt} reçu", fmt
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
        return (bad is None), ("ZIP valide" if bad is None else f"membre corrompu : {bad}"), fmt
    if expected == "rda":
        if fmt in ("bzip2", "gzip", "xz", "rda"):
            return True, f"fichier R .rda ({fmt})", fmt
        return False, f".rda attendu, {fmt} reçu", fmt
    if expected == "parquet":
        return fmt == "parquet", ("Parquet valide" if fmt == "parquet" else f"Parquet attendu, {fmt} reçu"), fmt
    return fmt not in ("html", "empty"), f"format détecté : {fmt}", fmt


# --------------------------------------------------------- extraction d'archive
def _safe_target(base: Path, member: str) -> Path:
    base = base.resolve()
    target = (base / member).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"Chemin dangereux dans l'archive (path traversal) : {member!r}")
    return target


def safe_extract_zip(zip_path: str | os.PathLike, dest_dir: str | os.PathLike) -> list[Path]:
    """Extrait un ZIP en refusant les chemins absolus, '..' et les liens symboliques."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        for m in members:  # validation complète avant toute écriture
            _safe_target(dest, m.filename)
            mode = (m.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Lien symbolique refusé dans l'archive : {m.filename!r}")
        for m in members:
            target = _safe_target(dest, m.filename)
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with z.open(m) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, target)
            out.append(target)
    return out


def safe_extract_gzip(gz_path: str | os.PathLike, dest_dir: str | os.PathLike) -> Path:
    gz_path = Path(gz_path)
    name = gz_path.name[:-3] if gz_path.name.endswith(".gz") else gz_path.name + ".out"
    target = _safe_target(Path(dest_dir), name)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    with gzip.open(gz_path, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------- téléchargement
def _progress(done: int, total: int | None, label: str) -> None:
    if not sys.stderr.isatty():
        return
    if total:
        pct = 100 * done / total
        sys.stderr.write(f"\r  {label}: {done/1e6:7.1f} / {total/1e6:.1f} Mo ({pct:5.1f} %)")
    else:
        sys.stderr.write(f"\r  {label}: {done/1e6:7.1f} Mo")
    sys.stderr.flush()


def download_file(url: str, dest: str | os.PathLike, *, timeout: float = 60, max_retries: int = 3,
                  backoff: float = 2.0, chunk: int = 1 << 20, session: requests.Session | None = None,
                  expected_format: str | None = None, force: bool = False) -> dict:
    """Télécharge `url` vers `dest` de manière atomique.

    - retries bornés avec back-off exponentiel pour les erreurs transitoires ;
    - pas de retry pour les refus définitifs (403, 404, ...) ;
    - écriture dans un fichier .part puis os.replace (atomique) ;
    - validation du format réel avant de conserver le fichier ;
    - si le fichier existe déjà et est valide, il n'est pas retéléchargé.
    Retourne un dict {status, message, attempts, http_status, skipped}.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        ok, msg, _ = validate_file(dest, expected_format)
        if ok:
            return {"status": "cached", "message": f"déjà présent et valide ({msg})", "attempts": 0,
                    "http_status": None, "skipped": True}
    sess = session or requests.Session()
    last_err = ""
    http_status = None
    for attempt in range(1, max_retries + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            with sess.get(url, stream=True, timeout=timeout, allow_redirects=True,
                          headers={"User-Agent": "SmartDelay-academic-project/1.0"}) as r:
                http_status = r.status_code
                if r.status_code in NON_RETRYABLE_STATUS:
                    raise DownloadError(f"HTTP {r.status_code} (refus définitif, pas de nouvel essai)")
                r.raise_for_status()
                # Content-Length décrit les octets *encodés* : si le serveur compresse
                # (Content-Encoding: gzip), requests décompresse et la taille diffère.
                encoded = r.headers.get("Content-Encoding", "identity").lower() not in ("", "identity")
                total = None if encoded else (int(r.headers.get("Content-Length", 0)) or None)
                done = 0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(chunk_size=chunk):
                        if block:
                            f.write(block)
                            done += len(block)
                            _progress(done, total, dest.name)
                if sys.stderr.isatty():
                    sys.stderr.write("\n")
                if total is not None and done != total:
                    raise IOError(f"transfert incomplet : {done} / {total} octets")
            ok, msg, fmt = validate_file(tmp, expected_format)
            if not ok:
                raise DownloadError(f"validation échouée : {msg}")
            os.replace(tmp, dest)
            return {"status": "downloaded", "message": msg, "attempts": attempt,
                    "http_status": http_status, "skipped": False}
        except DownloadError as exc:
            tmp.unlink(missing_ok=True)
            return {"status": "failed", "message": str(exc), "attempts": attempt,
                    "http_status": http_status, "skipped": False}
        except (requests.RequestException, IOError) as exc:
            tmp.unlink(missing_ok=True)
            last_err = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, requests.exceptions.ProxyError) or "403" in str(exc):
                return {"status": "failed", "message": f"accès refusé par le réseau : {last_err[:300]}",
                        "attempts": attempt, "http_status": 403, "skipped": False}
            if attempt < max_retries:
                time.sleep(backoff * (2 ** (attempt - 1)))
    return {"status": "failed", "message": f"échec après {max_retries} essais : {last_err[:300]}",
            "attempts": max_retries, "http_status": http_status, "skipped": False}


# ---------------------------------------------------------- manifeste / registre
@dataclass
class ManifestEntry:
    dataset_id: str
    provider: str
    group: str
    original_url: str
    download_timestamp_utc: str
    file_path: str
    file_size_bytes: int | None
    sha256: str | None
    status: str
    coverage: str
    licence: str
    redistribution_permitted: str
    original_or_transformed: str
    detected_format: str = ""
    message: str = ""


def entry_for_file(source: dict, url: str, path: Path, status: str, message: str,
                   kind: str = "original") -> ManifestEntry:
    exists = path.exists()
    return ManifestEntry(
        dataset_id=source["id"], provider=source.get("provider", ""), group=source.get("group", ""),
        original_url=url, download_timestamp_utc=utc_now(),
        file_path=rel(path) if exists else "",
        file_size_bytes=path.stat().st_size if exists else None,
        sha256=sha256_file(path) if exists else None,
        status=status, coverage=str(source.get("coverage", "")), licence=str(source.get("licence", "")),
        redistribution_permitted=str(source.get("redistribution", "unknown")),
        original_or_transformed=kind, detected_format=detect_format(path) if exists else "",
        message=message,
    )


def write_manifest(entries: Iterable[ManifestEntry], csv_path: str | os.PathLike,
                   json_path: str | os.PathLike | None = None) -> None:
    rows = [asdict(e) if isinstance(e, ManifestEntry) else dict(e) for e in entries]
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(".csv.part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})
    os.replace(tmp, csv_path)
    if json_path:
        json_path = Path(json_path)
        tmpj = json_path.with_suffix(".json.part")
        with open(tmpj, "w", encoding="utf-8") as f:
            json.dump({"generated_utc": utc_now(), "files": rows}, f, ensure_ascii=False, indent=2)
        os.replace(tmpj, json_path)


def verify_manifest(csv_path: str | os.PathLike) -> list[dict]:
    """Recalcule les SHA-256 et signale les fichiers modifiés ou manquants."""
    problems = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["file_path"] or row["status"] not in ("downloaded", "cached", "imported", "derived"):
                continue
            p = PROJECT_ROOT / row["file_path"]
            if not p.exists():
                problems.append({"file": row["file_path"], "problem": "manquant"})
            elif sha256_file(p) != row["sha256"]:
                problems.append({"file": row["file_path"], "problem": "checksum différent"})
    return problems


def bts_month_range(start: str, end: str) -> list[tuple[int, int]]:
    """'2023-01', '2025-12' -> [(2023,1), ..., (2025,12)]."""
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    if (y0, m0) > (y1, m1):
        raise ValueError("date de début postérieure à la date de fin")
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out
