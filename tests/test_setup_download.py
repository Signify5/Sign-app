"""setup.py's model download retries transient failures and never leaves a partial file (no real network).

Uses a local HTTP server. The retry wait is the real 1 s backoff, so this test takes about a second.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location("signify_setup", REPO / "setup.py")
setup_py = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup_py)

BODY = b"vosk model bytes " * 200


class _Handler(BaseHTTPRequestHandler):
    # Each request pops one step: "ok", "empty", "cut" (half the body, then hang up), or a status code.
    script: list = []
    hits = 0

    def do_GET(self):  # noqa: N802
        cls = type(self)
        cls.hits += 1
        step = cls.script.pop(0) if cls.script else "ok"
        if step == "cut":
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            self.wfile.write(BODY[: len(BODY) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        if step in ("ok", "empty"):
            body = BODY if step == "ok" else b""
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(int(step))
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):  # keep test output quiet
        pass


class _Server:
    def __init__(self, script):
        handler = type("H", (_Handler,), {"script": list(script), "hits": 0})
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.handler = handler
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/vosk-model.zip"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class SetupModelDownload(unittest.TestCase):

    def setUp(self):
        # The test server is plain http on 127.0.0.1. Production allows only https (see test_url_schemes.py).
        patcher = mock.patch("gloss_to_asl.netretry.ALLOWED_SCHEMES", ("http", "https"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_transient_503_is_retried_and_the_full_file_is_saved(self):
        with _Server(["503", "ok"]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "vosk-model.zip"
            setup_py.download(srv.url, dest)
            self.assertEqual(dest.read_bytes(), BODY)
            self.assertEqual(srv.handler.hits, 2)
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_empty_response_is_retried_and_never_saved(self):
        with _Server(["empty", "ok"]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model.zip"
            setup_py.download(srv.url, dest)
            self.assertEqual(dest.read_bytes(), BODY)
            self.assertEqual(srv.handler.hits, 2)

    def test_cut_off_download_is_retried_and_only_the_full_file_is_saved(self):
        with _Server(["cut", "ok"]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model.zip"
            setup_py.download(srv.url, dest)
            self.assertEqual(dest.read_bytes(), BODY)
            self.assertEqual(srv.handler.hits, 2)

    def test_download_that_keeps_failing_leaves_no_partial_file(self):
        with _Server(["cut", "404"]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model.zip"
            with self.assertRaises(Exception):
                setup_py.download(srv.url, dest)
            self.assertEqual(srv.handler.hits, 2)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_permanent_404_fails_at_once_and_leaves_no_file(self):
        with _Server(["404"]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model.zip"
            with self.assertRaises(Exception):
                setup_py.download(srv.url, dest)
            self.assertEqual(srv.handler.hits, 1)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())


if __name__ == "__main__":
    unittest.main()
