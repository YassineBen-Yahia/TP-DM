"""Fixtures de test.

Les petits fichiers créés ici sont des FIXTURES DE TEST, générées dans un
répertoire temporaire de pytest (tmp_path). Elles ne sont jamais écrites dans
data/ et n'entrent dans aucune statistique du projet.
"""
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass


@pytest.fixture
def http_server(tmp_path):
    """Serveur HTTP local (aucun accès Internet) servant tmp_path/www."""
    www = tmp_path / "www"
    www.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Handler, directory=str(www)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", www
    srv.shutdown()


@pytest.fixture
def no_proxy(monkeypatch):
    for k in ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
