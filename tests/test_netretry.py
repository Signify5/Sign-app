"""Retry and timeout rules for the downloads in gloss_to_asl (see gloss_to_asl/netretry.py).

Uses a local HTTP server, so no internet access is needed. Retry waits are recorded, not slept.
"""
from __future__ import annotations

import io
import logging
import socket
import ssl
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl import netretry  # noqa: E402


class _Flaky(BaseHTTPRequestHandler):
    # Answers with the statuses in `script` in order, then 200 with the body.
    script: list = []
    body = b"model bytes"
    hits = 0

    def do_GET(self):  # noqa: N802
        type(self).hits += 1
        status = self.script.pop(0) if self.script else 200
        self.send_response(status)
        self.send_header("Content-Length", str(len(self.body) if status == 200 else 0))
        self.end_headers()
        if status == 200:
            self.wfile.write(self.body)

    def log_message(self, *args):  # keep test output quiet
        pass


class _Server:
    def __init__(self, script):
        handler = type("H", (_Flaky,), {"script": list(script), "hits": 0})
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.handler = handler
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/file.task"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _http_error(code):
    err = urllib.error.HTTPError("http://x", code, "msg", {}, io.BytesIO(b""))
    err.close()
    return err


def setUpModule():
    logging.disable(logging.WARNING)  # the retry warnings are expected here; the tests check them directly


def tearDownModule():
    logging.disable(logging.NOTSET)


class TransientRules(unittest.TestCase):

    def test_http_statuses(self):
        for code in (408, 429, 500, 502, 503, 504):
            self.assertTrue(netretry.is_transient(_http_error(code)), code)
        for code in (400, 401, 403, 404, 410):
            self.assertFalse(netretry.is_transient(_http_error(code)), code)

    def test_network_errors(self):
        self.assertTrue(netretry.is_transient(socket.timeout("timed out")))
        self.assertTrue(netretry.is_transient(TimeoutError()))
        self.assertTrue(netretry.is_transient(ConnectionResetError()))
        self.assertTrue(netretry.is_transient(urllib.error.URLError(socket.timeout("slow"))))

    def test_certificate_errors_are_not_retried(self):
        self.assertFalse(netretry.is_transient(ssl.SSLError("bad certificate")))
        self.assertFalse(netretry.is_transient(urllib.error.URLError(ssl.SSLError("bad certificate"))))

    def test_other_errors_are_not_retried(self):
        self.assertFalse(netretry.is_transient(ValueError("nope")))
        self.assertFalse(netretry.is_transient(RuntimeError("nope")))


class RetryLoop(unittest.TestCase):

    def test_backoff_doubles_and_succeeds(self):
        calls, waits = [], []

        def action():
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionResetError("reset")
            return "ok"

        self.assertEqual(netretry.retry(action, "x", sleep=waits.append), "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [1.0, 2.0])

    def test_permanent_error_is_raised_at_once(self):
        calls, waits = [], []

        def action():
            calls.append(1)
            raise _http_error(404)

        with self.assertRaises(urllib.error.HTTPError):
            netretry.retry(action, "x", sleep=waits.append)
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])

    def test_gives_up_after_the_last_try(self):
        calls, waits = [], []

        def action():
            calls.append(1)
            raise _http_error(503)

        with self.assertRaises(urllib.error.HTTPError):
            netretry.retry(action, "x", tries=3, sleep=waits.append)
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [1.0, 2.0])


class DownloadAgainstLocalServer(unittest.TestCase):

    def setUp(self):
        # The test server is plain http on 127.0.0.1. Production allows only https (see test_url_schemes.py).
        patcher = mock.patch.object(netretry, "ALLOWED_SCHEMES", ("http", "https"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_transient_503_is_retried_and_file_is_saved(self):
        waits = []
        with _Server([503, 503]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "file.task"
            netretry.download(srv.url, dest, timeout=5, sleep=waits.append)
            self.assertEqual(dest.read_bytes(), _Flaky.body)
            self.assertEqual(srv.handler.hits, 3)
            self.assertEqual(waits, [1.0, 2.0])
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_404_is_not_retried(self):
        waits = []
        with _Server([404]) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "file.task"
            with self.assertRaises(urllib.error.HTTPError) as cm:
                netretry.download(srv.url, dest, timeout=5, sleep=waits.append)
            cm.exception.close()
            self.assertEqual(srv.handler.hits, 1)
            self.assertEqual(waits, [])
            self.assertFalse(dest.exists())

    def test_fetch_bytes_retries_and_returns_the_body(self):
        waits = []
        with _Server([429]) as srv:
            self.assertEqual(netretry.fetch_bytes(srv.url, user_agent="test", timeout=5, sleep=waits.append),
                             _Flaky.body)
            self.assertEqual(waits, [1.0])


class NoRawUrllibDownloads(unittest.TestCase):

    def test_download_sites_use_the_retry_module(self):
        # Keep the download sites on the shared helpers: no bare urlretrieve, and no urlopen outside netretry.
        base = REPO / "gloss_to_asl"
        for path in base.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if path.name == "netretry.py":
                continue
            self.assertNotIn("urlretrieve(", text, path.name)
            self.assertNotIn("urlopen(", text, path.name)


if __name__ == "__main__":
    unittest.main()
