"""SHA-256 pins for the fixed-content downloads (gloss_to_asl/pins.py).

A file is used only if it matches its pin. A bad file is removed and never used or extracted. No real network:
the downloads come from a local HTTP server, so http is allowed for those tests only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl import netretry, pins  # noqa: E402
from gloss_to_asl.pins import IntegrityError  # noqa: E402

BODY = b"fixed model bytes " * 300
GOOD = hashlib.sha256(BODY).hexdigest()
BAD = hashlib.sha256(b"some other file").hexdigest()


def _module_available(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class _Handler(BaseHTTPRequestHandler):
    body = BODY
    hits = 0

    def do_GET(self):  # noqa: N802
        type(self).hits += 1
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):  # keep test output quiet
        pass


class _Server:
    def __init__(self, body=BODY):
        handler = type("H", (_Handler,), {"body": body, "hits": 0})
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.handler = handler
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model.task"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _allow_local_http(test: unittest.TestCase) -> None:
    patcher = mock.patch.object(netretry, "ALLOWED_SCHEMES", ("http", "https"))
    patcher.start()
    test.addCleanup(patcher.stop)


class PinValues(unittest.TestCase):

    def test_every_pin_is_a_full_sha256_hex_digest(self):
        self.assertEqual(len(pins.PINS), 5)
        for name, value in pins.PINS.items():
            self.assertRegex(value, r"^[0-9a-f]{64}$", name)


class VerifyTests(unittest.TestCase):

    def test_matching_file_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.task"
            path.write_bytes(BODY)
            self.assertEqual(pins.verify(path, GOOD, "model"), path)
            self.assertTrue(path.exists())

    def test_mismatching_file_is_removed_and_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.task"
            path.write_bytes(BODY)
            with self.assertRaises(IntegrityError) as cm:
                pins.verify(path, BAD, "model")
            self.assertFalse(path.exists())
            self.assertIn(f"expected {BAD}", str(cm.exception))
            self.assertIn(GOOD, str(cm.exception))


class DownloadPinnedTests(unittest.TestCase):

    def setUp(self):
        _allow_local_http(self)

    def test_download_that_matches_is_saved(self):
        with _Server() as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "m.task"
            pins.download_pinned(srv.url, dest, GOOD, "model", timeout=5, sleep=lambda s: None)
            self.assertEqual(dest.read_bytes(), BODY)
            self.assertEqual(srv.handler.hits, 1)
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_download_that_does_not_match_is_removed_and_never_used(self):
        with _Server() as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "m.task"
            with self.assertRaises(IntegrityError):
                pins.download_pinned(srv.url, dest, BAD, "model", timeout=5, sleep=lambda s: None)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_cached_file_that_matches_is_used_without_a_request(self):
        with _Server(body=b"different bytes") as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "m.task"
            dest.write_bytes(BODY)
            pins.download_pinned(srv.url, dest, GOOD, "model", timeout=5, sleep=lambda s: None)
            self.assertEqual(srv.handler.hits, 0)
            self.assertEqual(dest.read_bytes(), BODY)

    def test_cached_file_that_does_not_match_is_replaced(self):
        with _Server() as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "m.task"
            dest.write_bytes(b"left over from an earlier, partial run")
            pins.download_pinned(srv.url, dest, GOOD, "model", timeout=5, sleep=lambda s: None)
            self.assertEqual(srv.handler.hits, 1)
            self.assertEqual(dest.read_bytes(), BODY)

    def test_cached_file_that_does_not_match_and_cannot_be_replaced_is_gone(self):
        with _Server(body=b"wrong bytes from upstream") as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "m.task"
            dest.write_bytes(b"old bad copy")
            with self.assertRaises(IntegrityError):
                pins.download_pinned(srv.url, dest, GOOD, "model", timeout=5, sleep=lambda s: None)
            self.assertFalse(dest.exists())


class VoskZipTests(unittest.TestCase):
    """setup.py checks the vosk zip before it is opened for extraction."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("signify_setup", REPO / "setup.py")
        cls.setup_py = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.setup_py)

    def setUp(self):
        _allow_local_http(self)

    def test_zip_with_the_wrong_hash_is_removed_before_extraction(self):
        zip_bytes = io.BytesIO()
        with zipfile.ZipFile(zip_bytes, "w") as zf:
            zf.writestr("vosk-model-small-en-us-0.15/README", "model")
        data = zip_bytes.getvalue()
        with _Server(body=data) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model-small-en-us-0.15.zip"
            with self.assertRaises(IntegrityError):
                self.setup_py.download(srv.url, dest, BAD)
            self.assertFalse(dest.exists())

    def test_zip_with_the_right_hash_is_kept_for_extraction(self):
        zip_bytes = io.BytesIO()
        with zipfile.ZipFile(zip_bytes, "w") as zf:
            zf.writestr("vosk-model-small-en-us-0.15/README", "model")
        data = zip_bytes.getvalue()
        good = hashlib.sha256(data).hexdigest()
        with _Server(body=data) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "vosk-model-small-en-us-0.15.zip"
            self.setup_py.download(srv.url, dest, good)
            with zipfile.ZipFile(dest) as zf:
                self.assertEqual(zf.namelist(), ["vosk-model-small-en-us-0.15/README"])


@unittest.skipUnless(_module_available("cv2") and _module_available("numpy"),
                     "cv2 is not installed (signcheck imports animate, which needs OpenCV)")
class AslLexTests(unittest.TestCase):

    def test_asllex_file_that_does_not_match_is_removed_and_not_read(self):
        from gloss_to_asl import signcheck

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signdata.csv"
            path.write_text("EntryID,SignType.2.0\nBOOK,OneHanded\n", encoding="utf-8")
            with self.assertRaises(IntegrityError):
                signcheck.load_asllex(path)
            self.assertFalse(path.exists())

    def test_missing_asllex_file_gives_no_lookup(self):
        from gloss_to_asl import signcheck

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(signcheck.load_asllex(Path(tmp) / "none.csv"), {})


if __name__ == "__main__":
    unittest.main()
