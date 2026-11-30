"""TLS certificates are always verified in the setup and download code (M1). No network is used.

The static checks read the source. The setup_clips checks need requests and OpenCV, so they skip in CI.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location("signify_setup", REPO / "setup.py")
setup_py = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup_py)

BYPASS_MARKERS = ("--insecure-host", "INSECURE_HOSTS", "verify=False", "disable_warnings", "CERT_NONE")


def _module_available(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class NoTlsBypassInSource(unittest.TestCase):

    def test_no_file_in_the_download_path_can_turn_verification_off(self):
        files = [REPO / "setup.py", *sorted((REPO / "gloss_to_asl").rglob("*.py"))]
        for path in files:
            text = path.read_text(encoding="utf-8")
            for marker in BYPASS_MARKERS:
                self.assertNotIn(marker, text, f"{path.relative_to(REPO)} contains {marker}")

    def test_rebuild_signs_does_not_pass_an_insecure_host_to_setup_clips(self):
        with mock.patch.object(setup_py, "run") as run, mock.patch.object(setup_py, "build_pages"):
            setup_py.rebuild_signs()
        args = [str(a) for call in run.call_args_list for a in call.args]
        self.assertIn("gloss_to_asl.setup_clips", args)
        self.assertFalse([a for a in args if "insecure" in a.lower()], args)


@unittest.skipUnless(_module_available("requests") and _module_available("cv2"),
                     "requests and OpenCV are needed to import setup_clips (not installed in CI)")
class SetupClipsTls(unittest.TestCase):

    def test_the_insecure_host_option_is_gone(self):
        from gloss_to_asl import setup_clips

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup_clips.build_parser().parse_args(["--insecure-host", "aslsignbank.haskins.yale.edu"])

    def test_every_download_asks_requests_to_verify_the_certificate(self):
        from gloss_to_asl import setup_clips

        calls = []

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"clip bytes"

        def fake_get(url, **kwargs):
            calls.append((url, kwargs))
            return _Response()

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(setup_clips.requests, "get", fake_get):
            dest = Path(tmp) / "signbank.mp4"
            setup_clips._download("https://aslsignbank.haskins.yale.edu/dictionary/glossvideo/BOOK-1.mp4", dest)
            self.assertEqual(dest.read_bytes(), b"clip bytes")
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][1]["verify"], True)


if __name__ == "__main__":
    unittest.main()
