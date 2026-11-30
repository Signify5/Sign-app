"""Only https URLs are fetched by netretry, including redirect targets (L2). No network is used."""
from __future__ import annotations

import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl import netretry  # noqa: E402


class SchemeRule(unittest.TestCase):

    def test_file_urls_are_refused_and_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "local_file.txt"
            source.write_bytes(b"not for download")
            dest = Path(tmp) / "copy.txt"
            with self.assertRaises(ValueError):
                netretry.fetch_bytes(source.as_uri(), sleep=lambda s: None)
            with self.assertRaises(ValueError):
                netretry.download(source.as_uri(), dest, sleep=lambda s: None)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_plain_http_is_refused_before_any_connection(self):
        # Port 9 (discard) is never contacted: the scheme check comes first.
        with self.assertRaises(ValueError):
            netretry.fetch_bytes("http://127.0.0.1:9/file.task", sleep=lambda s: None)

    def test_https_is_allowed(self):
        netretry.check_scheme("https://alphacephei.com/vosk/models/x.zip")
        netretry.check_scheme("HTTPS://storage.googleapis.com/x.task")

    def test_other_schemes_are_refused(self):
        for url in ("ftp://example.org/x", "file:///etc/passwd", "data:text/plain,hi", "gopher://example.org/"):
            with self.assertRaises(ValueError, msg=url):
                netretry.check_scheme(url)


class RedirectRule(unittest.TestCase):

    def _redirect(self, target: str):
        handler = netretry._SchemeCheckedRedirects()
        req = urllib.request.Request("https://example.org/start")
        return handler.redirect_request(req, None, 302, "Found", {}, target)

    def test_redirect_to_a_file_url_is_refused(self):
        with self.assertRaises(ValueError):
            self._redirect("file:///etc/passwd")

    def test_redirect_down_to_http_is_refused(self):
        with self.assertRaises(ValueError):
            self._redirect("http://example.org/downgraded")

    def test_redirect_to_https_is_followed(self):
        req = self._redirect("https://example.org/next")
        self.assertIsNotNone(req)
        self.assertEqual(req.full_url, "https://example.org/next")


if __name__ == "__main__":
    unittest.main()
