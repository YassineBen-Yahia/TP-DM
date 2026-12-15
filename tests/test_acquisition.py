"""Tests unitaires de src/acquisition.py (fixtures isolées dans tmp_path)."""
import gzip
import hashlib
import zipfile

import pytest

from src import acquisition as A


def write(p, data: bytes):
    p.write_bytes(data)
    return p


# ------------------------------------------------------------ détection CSV
def test_valid_csv_detected(tmp_path):
    p = write(tmp_path / "ok.csv", b"a,b,c\n1,2,3\n4,5,6\n")
    ok, msg = A.validate_csv(p)
    assert ok, msg


@pytest.mark.parametrize("payload,reason", [
    (b"<!DOCTYPE html><html><body>Error 404</body></html>", "HTML"),
    (b"", "vide"),
    (b"PK\x03\x04binary", "binaire"),
    (b"onlyonecolumn\nvalue\n", "colonne"),
])
def test_invalid_csv_detected(tmp_path, payload, reason):
    p = write(tmp_path / "bad.csv", payload)
    ok, msg = A.validate_csv(p)
    assert not ok and reason in msg


def test_html_error_page_saved_as_csv_is_rejected(tmp_path):
    p = write(tmp_path / "x.csv", b"\n  <html><head><title>Access denied</title></head></html>")
    ok, msg, fmt = A.validate_file(p, "csv")
    assert not ok and fmt == "html"


def test_detect_formats(tmp_path):
    assert A.detect_format(write(tmp_path / "a", b"PAR1xxxx")) == "parquet"
    assert A.detect_format(write(tmp_path / "b", gzip.compress(b"abc"))) == "gzip"
    assert A.detect_format(write(tmp_path / "c", b'{"a": 1}')) == "json"


# ------------------------------------------------------------ checksum / manifeste
def test_sha256_matches_hashlib(tmp_path):
    data = b"SmartDelay" * 1000
    p = write(tmp_path / "f.bin", data)
    assert A.sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_manifest_creation_and_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "PROJECT_ROOT", tmp_path)
    f = write(tmp_path / "data.csv", b"a,b\n1,2\n")
    src = {"id": "demo", "provider": "test", "group": "g", "coverage": "c", "licence": "l", "redistribution": "yes"}
    e = A.entry_for_file(src, "http://x/data.csv", f, "downloaded", "ok")
    A.write_manifest([e], tmp_path / "m.csv", tmp_path / "m.json")
    text = (tmp_path / "m.csv").read_text()
    for field in A.MANIFEST_FIELDS:
        assert field in text.splitlines()[0]
    assert (tmp_path / "m.json").exists()
    assert A.verify_manifest(tmp_path / "m.csv") == []
    f.write_bytes(b"a,b\n1,3\n")  # modification -> détectée
    assert A.verify_manifest(tmp_path / "m.csv")[0]["problem"] == "checksum différent"


def test_bts_month_range():
    r = A.bts_month_range("2023-11", "2024-02")
    assert r == [(2023, 11), (2023, 12), (2024, 1), (2024, 2)]
    assert len(A.bts_month_range("2023-01", "2025-12")) == 36
    with pytest.raises(ValueError):
        A.bts_month_range("2025-01", "2024-01")


# ------------------------------------------------------------ archives
def test_safe_zip_extraction(tmp_path):
    z = tmp_path / "ok.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("folder/file.csv", "a,b\n1,2\n")
    out = A.safe_extract_zip(z, tmp_path / "out")
    assert out[0].read_text() == "a,b\n1,2\n"


@pytest.mark.parametrize("name", ["../evil.csv", "/abs/evil.csv", "a/../../evil.csv"])
def test_zip_path_traversal_refused(tmp_path, name):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("good.csv", "x")
        zf.writestr(name, "x")
    with pytest.raises(ValueError):
        A.safe_extract_zip(z, tmp_path / "out")
    assert not (tmp_path / "out" / "good.csv").exists(), "aucun fichier ne doit être écrit si l'archive est dangereuse"
    assert not (tmp_path / "evil.csv").exists()


def test_gzip_extraction(tmp_path):
    g = tmp_path / "f.csv.gz"
    g.write_bytes(gzip.compress(b"a,b\n1,2\n"))
    out = A.safe_extract_gzip(g, tmp_path / "o")
    assert out.name == "f.csv" and out.read_bytes() == b"a,b\n1,2\n"


# ------------------------------------------------------------ téléchargement (serveur local)
def test_download_success_atomic_and_cached(http_server, tmp_path, no_proxy):
    base, www = http_server
    (www / "flights.csv").write_bytes(b"a,b\n1,2\n3,4\n")
    dest = tmp_path / "dl" / "flights.csv"
    r = A.download_file(f"{base}/flights.csv", dest, expected_format="csv", max_retries=1, backoff=0)
    assert r["status"] == "downloaded" and dest.read_bytes() == b"a,b\n1,2\n3,4\n"
    assert not list(dest.parent.glob("*.part")), "aucun fichier temporaire ne doit rester"
    r2 = A.download_file(f"{base}/flights.csv", dest, expected_format="csv")
    assert r2["status"] == "cached" and r2["skipped"]


def test_download_404_not_retried(http_server, tmp_path, no_proxy):
    base, _ = http_server
    dest = tmp_path / "missing.csv"
    r = A.download_file(f"{base}/missing.csv", dest, expected_format="csv", max_retries=3, backoff=0)
    assert r["status"] == "failed" and r["attempts"] == 1 and r["http_status"] == 404
    assert not dest.exists()


def test_download_html_instead_of_csv_rejected(http_server, tmp_path, no_proxy):
    base, www = http_server
    (www / "data.csv").write_bytes(b"<html><body>Please log in</body></html>")
    dest = tmp_path / "data.csv"
    r = A.download_file(f"{base}/data.csv", dest, expected_format="csv", max_retries=1, backoff=0)
    assert r["status"] == "failed" and "HTML" in r["message"]
    assert not dest.exists()


def test_download_connection_error_bounded_retries(tmp_path, no_proxy):
    r = A.download_file("http://127.0.0.1:9/none.csv", tmp_path / "x.csv", timeout=2, max_retries=2, backoff=0)
    assert r["status"] == "failed" and r["attempts"] == 2
