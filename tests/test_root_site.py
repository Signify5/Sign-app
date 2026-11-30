"""Checks on _root_site/, the files for the user site repository Signify5/signify5.github.io (host root).

Standard library only. The robots.txt rules are checked with urllib.robotparser.
"""
from __future__ import annotations

import sys
import unittest
import urllib.robotparser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ROOT = REPO / "_root_site"
HOST = "https://signify5.github.io"
APP = HOST + "/Sign-app/"
SITEMAP = APP + "sitemap.xml"


class RootSiteFilesTests(unittest.TestCase):

    def test_expected_files_exist(self):
        for name in ["robots.txt", "index.html", ".nojekyll", "README.md"]:
            self.assertTrue((ROOT / name).is_file(), name)

    def test_nojekyll_is_present_and_empty(self):
        self.assertEqual((ROOT / ".nojekyll").stat().st_size, 0)

    def test_files_are_ascii(self):
        for name in ["robots.txt", "index.html", "README.md"]:
            (ROOT / name).read_bytes().decode("ascii")  # raises UnicodeDecodeError if not ASCII

    def test_index_links_to_the_app_and_loads_nothing(self):
        html = (ROOT / "index.html").read_text(encoding="ascii")
        self.assertIn(f'href="{APP}"', html)
        self.assertNotIn("<script", html)
        self.assertNotIn("googletagmanager", html.lower())

    def test_no_analytics_or_tracking_in_root_files(self):
        for name in ["index.html", "robots.txt"]:
            text = (ROOT / name).read_text(encoding="ascii").lower()
            for needle in ["gtag", "google-analytics", "plausible", "matomo", "sentry", "hotjar"]:
                self.assertNotIn(needle, text, name)


class RobotsTxtTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rp = urllib.robotparser.RobotFileParser()
        cls.rp.parse((ROOT / "robots.txt").read_text(encoding="ascii").splitlines())

    def test_app_pages_may_be_crawled(self):
        for url in [APP, APP + "index.html", APP + "privacy.html", APP + "terms.html", APP + "og.png"]:
            self.assertTrue(self.rp.can_fetch("*", url), url)

    def test_staging_is_blocked(self):
        for url in [APP + "staging/", APP + "staging/index.html", APP + "staging/privacy.html"]:
            self.assertFalse(self.rp.can_fetch("*", url), url)

    def test_names_the_production_sitemap(self):
        self.assertEqual(self.rp.site_maps(), [SITEMAP])

    def test_sitemap_url_matches_the_one_the_build_writes(self):
        from gloss_to_asl.library import SITE_URL
        self.assertEqual(SITEMAP, SITE_URL + "sitemap.xml")

    def test_disallow_is_written_before_allow(self):
        # Some parsers use the first matching rule; Google uses the longest. Writing Disallow first makes both agree.
        lines = [ln.strip() for ln in (ROOT / "robots.txt").read_text(encoding="ascii").splitlines()
                 if ln.strip().startswith(("Allow:", "Disallow:"))]
        self.assertEqual(lines[0], "Disallow: /Sign-app/staging/")
        self.assertEqual(lines[1], "Allow: /Sign-app/")


if __name__ == "__main__":
    unittest.main()
