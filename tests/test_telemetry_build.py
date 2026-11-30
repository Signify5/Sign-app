"""Tests for the TELEMETRY_URL build switch: the reports client, the privacy page, and staging.

Needs only numpy and scipy (the same as CI). Three builds run once in setUpClass, into a temp folder:
production with TELEMETRY_URL set, production with it empty, and staging with it set (staging must ignore it).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl import library  # noqa: E402

SITE_TPL = REPO / "gloss_to_asl" / "assets" / "hand" / "site_tpl.html"
TELEMETRY_JS = REPO / "gloss_to_asl" / "assets" / "hand" / "telemetry.js"
COLLECTOR = "https://signify-telemetry.example.workers.dev"
PLACEHOLDER = re.compile(r"/\*[A-Z_]+\*/")


def _build(out_dir: Path, *extra: str, telemetry: str | None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("TELEMETRY_URL", None)
    env.pop("GLOSS_API", None)
    if telemetry is not None:
        env["TELEMETRY_URL"] = telemetry
    cmd = [sys.executable, "-m", "gloss_to_asl.library", "--from-pack", *extra, "-o", str(out_dir / "library.html")]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)


class TelemetryBuildTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.on_dir = root / "on"
        cls.off_dir = root / "off"
        cls.stage_dir = root / "stage"
        cls.on = _build(cls.on_dir, "--web", str(cls.on_dir / "web"), telemetry=COLLECTOR + "/")
        cls.off = _build(cls.off_dir, "--web", str(cls.off_dir / "web"), telemetry="")
        cls.stage = _build(cls.stage_dir, "--web", str(cls.stage_dir / "staging"), "--staging", telemetry=COLLECTOR)
        cls.pages = {}
        for label, folder in [("on", cls.on_dir / "web"), ("off", cls.off_dir / "web"), ("stage", cls.stage_dir / "staging")]:
            if folder.is_dir():
                cls.pages[label] = {p.name: p.read_text(encoding="utf-8") for p in folder.glob("*.html")}
        cls.library_on = (cls.on_dir / "library.html").read_text(encoding="utf-8") if cls.on.returncode == 0 else ""

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        for name, res in [("on", self.on), ("off", self.off), ("stage", self.stage)]:
            self.assertEqual(res.returncode, 0, f"{name} build: {res.stderr[-2000:]}")

    def test_builds_succeed_and_the_collector_address_is_normalised(self):
        self.assertIn('"url":"https://signify-telemetry.example.workers.dev"', self.pages["on"]["index.html"])
        self.assertNotIn("workers.dev/\"", self.pages["on"]["index.html"], "the trailing slash is removed")

    def test_no_placeholders_are_left_in_any_page(self):
        for label, pages in self.pages.items():
            for name, html in pages.items():
                self.assertEqual(PLACEHOLDER.findall(html), [], f"{label}/{name}")

    def test_template_declares_the_telemetry_placeholder(self):
        self.assertIn("/*TELEMETRY*/", SITE_TPL.read_text(encoding="utf-8"))

    def test_collector_build_inlines_the_client_in_the_head(self):
        html = self.pages["on"]["index.html"]
        self.assertIn("window.signifyTelemetry", html)
        self.assertLess(html.index("window.SIGNIFY_TELEMETRY="), html.index("<style>"), "the client loads before the styles")
        self.assertIn("window.SIGNIFY_TELEMETRY={\"url\":", html)

    def test_site_gates_every_report_behind_the_age_pass(self):
        html = self.pages["on"]["index.html"]
        self.assertEqual(html.count("TEL.allow()"), 2, "one call on a stored pass and one on a new pass, nowhere else")
        self.assertIn("if(gateState==='pass')TEL.allow();", html)
        self.assertLess(html.index("if(gateState==='pass')TEL.allow();"), html.index("const progress="))

    def test_no_collector_build_has_no_client_and_no_collector_address(self):
        html = self.pages["off"]["index.html"]
        self.assertNotIn("SIGNIFY_TELEMETRY", html)
        self.assertNotIn("/collect", html)
        self.assertNotIn("window.signifyTelemetry = {", html)
        self.assertNotIn(COLLECTOR, html)
        self.assertIn("const TEL=window.signifyTelemetry||{allow(){}", html, "the page's calls are no-ops")

    def test_no_collector_privacy_page_says_there_is_no_analytics(self):
        privacy = self.pages["off"]["privacy.html"]
        self.assertIn("includes no analytics or advertising code", privacy)
        self.assertIn("The site has no analytics or tracking code and no advertising code.", privacy)
        self.assertNotIn("Usage and error reports", privacy)
        self.assertNotIn(COLLECTOR, privacy)

    def test_collector_privacy_page_describes_what_is_collected_and_for_how_long(self):
        privacy = self.pages["on"]["privacy.html"]
        for needle in [
            "Usage and error reports",
            f"<code>{COLLECTOR}</code>",
            "Cloudflare Workers", "Cloudflare D1", "Cloudflare receives each request, including your IP address",
            "does not store IP addresses",
            "only after you pass the age check",
            "Do Not Track", "Global Privacy Control",
            "The words themselves are not sent",
            "Never sent: the sentences you say or type",
            "kept for 30 days", "deleted by a scheduled job",
            "a random id for each page load",
            "dropped if you never pass",
        ]:
            self.assertIn(needle, privacy)
        self.assertNotIn("includes no analytics or advertising code", privacy)
        self.assertNotIn("The site has no analytics or tracking code and no advertising code.", privacy)
        self.assertIn("has no third-party analytics or advertising code", privacy)

    def test_collector_privacy_page_still_has_the_old_sections_and_the_storage_list(self):
        privacy = self.pages["on"]["privacy.html"]
        for needle in ["signify.speed", "signify-style", "signify.access", "Contacted when the page opens",
                       "How long data is kept", "29 November 2026", "Clearing stored settings"]:
            self.assertIn(needle, privacy)

    def test_staging_never_has_the_client_or_the_collector_address(self):
        for name, html in self.pages["stage"].items():
            self.assertNotIn("SIGNIFY_TELEMETRY", html, name)
            self.assertNotIn("window.signifyTelemetry = {", html, name)
            self.assertNotIn("/collect", html, name)
            self.assertNotIn(COLLECTOR, html, name)
            self.assertNotIn("Usage and error reports", html, name)

    def test_standalone_library_page_has_no_client(self):
        self.assertNotIn("SIGNIFY_TELEMETRY", self.library_on)
        self.assertNotIn("window.signifyTelemetry = {", self.library_on)
        self.assertNotIn("/collect", self.library_on)

    def test_client_file_is_ascii_and_cannot_end_a_script_tag(self):
        js = TELEMETRY_JS.read_text(encoding="utf-8")
        js.encode("ascii")
        self.assertNotIn("</script", js.lower())
        self.assertNotIn("<!--", js)

    def test_telemetry_url_rules(self):
        good = [
            "https://signify-telemetry.example.workers.dev",
            "https://signify-telemetry.example.workers.dev/",
            "http://127.0.0.1:8787",
            "http://localhost:8787/collector",
        ]
        bad = [
            "http://signify-telemetry.example.workers.dev",
            "https://evil.example/\"><script>alert(1)</script>",
            "https://x.example/a b",
            "ftp://x.example",
            "javascript:alert(1)",
            "https://x.example/'",
        ]
        for url in good:
            with mock.patch.dict(os.environ, {"TELEMETRY_URL": url}):
                self.assertTrue(library.telemetry_url(), url)
        for url in bad:
            with mock.patch.dict(os.environ, {"TELEMETRY_URL": url}):
                with self.assertRaises(SystemExit, msg=url):
                    library.telemetry_url()
        with mock.patch.dict(os.environ, {"TELEMETRY_URL": ""}):
            self.assertEqual(library.telemetry_url(), "")

    def test_a_bad_address_stops_the_build(self):
        res = _build(Path(self._tmp.name) / "bad", "--web", str(Path(self._tmp.name) / "bad" / "web"),
                     telemetry="http://evil.example")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("TELEMETRY_URL must be an https:// address", res.stderr)


if __name__ == "__main__":
    unittest.main()
