"""Tests for the staging copy of the website: python -m gloss_to_asl.library --from-pack --staging --web <dir>.

Needs only numpy and scipy (the same as CI). The builds run once in setUpClass, into a temp folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl import library  # noqa: E402
from gloss_to_asl.library import (  # noqa: E402
    ROBOTS_META, SITE_URL, STAGING_BANNER, STAGING_BASE, STAGING_TITLE, staging_html,
)

GLOSS_API_VALUE = "https://gloss.example.test/api/"
WEBSITE_FILES = {"index.html", "signs.bin", "signs-core.bin", "body.bin", "og.png", "privacy.html", "terms.html"}
PROD_URL = re.compile(r"https://signify5\.github\.io/Sign-app/(?!staging/)")
PLACEHOLDER = re.compile(r"/\*[A-Z_]+\*/")
CSP_META = re.compile(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)">')


def _connect_sources(csp: str):
    """The connect-src origins of a policy, in the form content_security_policy takes (None when there are none)."""
    tokens = next(d for d in csp.split("; ") if d.startswith("connect-src ")).split()[1:]
    if tokens == ["'none'"]:
        return None
    return [t for t in tokens if t != "'self'"]


class _AttributeScan(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found = []

    def handle_starttag(self, tag, attrs):
        for name, _value in attrs:
            if name.startswith("on") or name == "style":
                self.found.append(f"<{tag} {name}>")


def _inline_attributes(html: str) -> list:
    """Event-handler attributes (onclick and the like) and style attributes in the page's tags."""
    scan = _AttributeScan()
    scan.feed(html)
    scan.close()
    return scan.found


def _run(out_dir: Path, *extra: str, gloss_api: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("GLOSS_API", None)
    if gloss_api is not None:
        env["GLOSS_API"] = gloss_api
    cmd = [sys.executable, "-m", "gloss_to_asl.library", "--from-pack", *extra,
           "-o", str(out_dir / "library.html")]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=600)


class StagingBuildTests(unittest.TestCase):
    """One production build (no GLOSS_API) and one staging build (GLOSS_API set, which staging must ignore)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.prod_dir = root / "prod"
        cls.stage_dir = root / "stage"
        cls.prod = _run(cls.prod_dir, "--web", str(cls.prod_dir / "web"))
        cls.stage = _run(cls.stage_dir, "--web", str(cls.stage_dir / "staging"), "--staging",
                         gloss_api=GLOSS_API_VALUE)
        cls.missing_web = _run(root / "noweb", "--staging")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.prod.returncode, 0, self.prod.stderr[-2000:])
        self.assertEqual(self.stage.returncode, 0, self.stage.stderr[-2000:])

    def _read(self, folder: Path, name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    @property
    def stage_web(self) -> Path:
        return self.stage_dir / "staging"

    @property
    def prod_web(self) -> Path:
        return self.prod_dir / "web"

    def test_staging_needs_a_web_folder(self):
        self.assertEqual(self.missing_web.returncode, 2, self.missing_web.stderr[-500:])
        self.assertIn("--staging needs --web", self.missing_web.stderr)

    def test_staging_ignores_gloss_api_and_says_so(self):
        self.assertIn("GLOSS_API is ignored", self.stage.stdout)
        self.assertNotIn("GLOSS_API is ignored", self.prod.stdout)

    def test_staging_writes_only_the_website_files(self):
        names = {p.name for p in self.stage_web.iterdir()}
        self.assertEqual(names, WEBSITE_FILES)
        self.assertFalse((self.stage_dir / "library.html").exists(), "staging must not write library.html")
        for name in WEBSITE_FILES:
            self.assertGreater((self.stage_web / name).stat().st_size, 0, name)

    def test_production_still_writes_sitemap_404_and_library(self):
        names = {p.name for p in self.prod_web.iterdir()}
        self.assertTrue({"sitemap.xml", "404.html", "privacy.html", "terms.html"} <= names)
        self.assertTrue((self.prod_dir / "library.html").is_file())

    def test_every_staging_page_is_noindex_and_labelled(self):
        for name in ["index.html", "privacy.html", "terms.html"]:
            html = self._read(self.stage_web, name)
            self.assertEqual(html.count(ROBOTS_META), 1, name)
            self.assertIn("<title>STAGING - ", html, name)
            self.assertEqual(html.count('id="stagingLabel"'), 1, name)
            self.assertEqual(PLACEHOLDER.findall(html), [], name)

    def test_staging_label_is_visible_text_not_hidden(self):
        html = self._read(self.stage_web, "index.html")
        start = html.index('id="stagingLabel"')
        tag = html[start:html.index(">", start)]
        self.assertNotIn("hidden", tag)
        self.assertNotIn("display:none", tag)
        self.assertIn("STAGING: test copy of Signify, not the live site", html)

    def test_production_pages_have_no_staging_marks(self):
        for name in ["index.html", "privacy.html", "terms.html"]:
            html = self._read(self.prod_web, name)
            self.assertNotIn("noindex", html, name)
            self.assertNotIn("stagingLabel", html, name)
            self.assertNotIn("STAGING", html, name)

    def test_staging_urls_point_at_the_staging_folder(self):
        html = self._read(self.stage_web, "index.html")
        self.assertEqual(PROD_URL.findall(html), [], "a production URL is left in the staging page")
        self.assertIn(f'<meta property="og:url" content="{STAGING_BASE}">', html)
        self.assertIn(f'<meta property="og:image" content="{STAGING_BASE}og.png">', html)
        self.assertIn(f'"url":"{STAGING_BASE}"', html)  # schema.org block

    def test_staging_has_no_sitemap_or_404_and_no_production_url_in_legal_pages(self):
        self.assertFalse((self.stage_web / "sitemap.xml").exists())
        self.assertFalse((self.stage_web / "404.html").exists())
        for name in ["privacy.html", "terms.html"]:
            self.assertEqual(PROD_URL.findall(self._read(self.stage_web, name)), [], name)

    def test_staging_sends_nothing_to_a_translator(self):
        html = self._read(self.stage_web, "index.html")
        self.assertIn('const GLOSS_API="";', html)
        self.assertNotIn("gloss.example.test", html)
        privacy = self._read(self.stage_web, "privacy.html")
        self.assertNotIn("gloss.example.test", privacy)
        self.assertNotIn("translator service at", privacy)

    def test_staging_uses_its_own_storage_keys(self):
        prod = self._read(self.prod_web, "index.html")
        stage = self._read(self.stage_web, "index.html")
        self.assertIn("'signify.speed'", prod)
        self.assertIn("'signify-style'", prod)
        self.assertIn("'signify.access'", prod)
        for old in ("'signify.speed'", "'signify-style'", "'signify.access'"):
            self.assertNotIn(old, stage)
        self.assertIn("'signify-staging.speed'", stage)
        self.assertIn("'signify-staging-style'", stage)
        self.assertIn("'signify-staging.access'", stage)
        privacy = self._read(self.stage_web, "privacy.html")
        self.assertIn("<code>signify-staging.speed</code>", privacy)
        self.assertIn("<code>signify-staging-style</code>", privacy)
        self.assertIn("<code>signify-staging.access</code>", privacy)
        self.assertNotIn("<code>signify.speed</code>", privacy)
        self.assertNotIn("<code>signify.access</code>", privacy)
        # The age-gate code and the privacy page must agree on the staging key name.
        self.assertIn("const GATE_KEY='signify-staging.access'", stage)

    def test_staging_differs_from_production_only_by_the_marked_changes(self):
        # Undo every staging change and the page must match production byte for byte.
        for name in ["index.html", "privacy.html", "terms.html"]:
            stage = self._read(self.stage_web, name)
            prod = self._read(self.prod_web, name)
            stage = stage.replace(ROBOTS_META, "", 1)
            stage = stage.replace(STAGING_BANNER, "", 1)
            stage = stage.replace(STAGING_TITLE, "", 1)
            stage = stage.replace(STAGING_BASE, SITE_URL)
            stage = stage.replace("'signify-staging.speed'", "'signify.speed'")
            stage = stage.replace("'signify-staging-style'", "'signify-style'")
            stage = stage.replace("<code>signify-staging.speed</code>", "<code>signify.speed</code>")
            stage = stage.replace("<code>signify-staging-style</code>", "<code>signify-style</code>")
            stage = stage.replace("'signify-staging.access'", "'signify.access'")
            stage = stage.replace("<code>signify-staging.access</code>", "<code>signify.access</code>")
            # The staging policy must be exactly what the policy builder gives for the undone page (the staging
            # style block and the renamed storage keys change the hashes), and that must equal production's policy.
            stage = stage.replace(f"<style>{library.STAGING_CSS}</style>", "", 1)
            stage_csp = CSP_META.findall(stage)
            prod_csp = CSP_META.findall(prod)
            self.assertEqual(len(stage_csp), 1, name)
            self.assertEqual(len(prod_csp), 1, name)
            connect = _connect_sources(stage_csp[0])
            self.assertEqual(library.content_security_policy(CSP_META.sub("", stage, count=1), connect), prod_csp[0], name)
            stage = CSP_META.sub(lambda _m: f'<meta http-equiv="Content-Security-Policy" content="{prod_csp[0]}">', stage, count=1)
            self.assertEqual(stage, prod, name)

    def test_every_page_has_one_strict_policy_without_unsafe_sources(self):
        for root in (self.prod_web, self.stage_web):
            for name in self._pages(root):
                csp = self._csp(self._read(root, name), name)
                self.assertNotIn("unsafe-inline", csp, name)
                self.assertNotIn("unsafe-eval", csp, name)
                for needle in ("default-src 'none'", "base-uri 'none'", "object-src 'none'", "form-action 'none'"):
                    self.assertIn(needle, csp, name)

    def test_every_inline_block_is_allowed_by_its_own_hash_and_only_the_cdn_or_fonts_are_added(self):
        for root in (self.prod_web, self.stage_web):
            for name in self._pages(root):
                html = self._read(root, name)
                csp = self._csp(html, name)
                directives = {d.split()[0]: d.split()[1:] for d in csp.split("; ")}
                parser = library._InlineBlocks()
                parser.feed(html)
                parser.close()
                for text in parser.scripts:
                    self.assertIn(library._hash_source(text), directives["script-src"], name)
                for text in parser.styles:
                    self.assertIn(library._hash_source(text), directives["style-src"], name)
                non_hash = [t for t in directives["script-src"] if not t.startswith("'sha256-")]
                self.assertEqual(non_hash, [library.CDN_ORIGIN] if parser.scripts else ["'none'"], name)
                self.assertEqual([t for t in directives["style-src"] if not t.startswith("'sha256-")],
                                 [library.FONTS_CSS_ORIGIN], name)

    def test_no_inline_event_handler_or_style_attribute_is_left_in_any_page(self):
        for root in (self.prod_web, self.stage_web):
            for name in self._pages(root):
                bad = _inline_attributes(self._read(root, name))
                self.assertEqual(bad, [], name)

    def _pages(self, root):
        return [n for n in ("index.html", "privacy.html", "terms.html", "404.html") if (root / n).exists()]

    def _csp(self, html, name):
        found = CSP_META.findall(html)
        self.assertEqual(len(found), 1, name)
        return found[0]

    def test_staging_sign_files_match_the_page(self):
        html = self._read(self.stage_web, "index.html")
        m = re.search(r"LIB=(\{.*\}),BODYRIG=", html)
        self.assertIsNotNone(m)
        parts = json.loads(m.group(1))["parts"]
        self.assertEqual([p["url"].split("?")[0] for p in parts], ["signs-core.bin", "signs.bin"])
        for part in parts:
            name, sha8 = re.fullmatch(r"(signs(?:-core)?\.bin)\?v=([0-9a-f]{8})", part["url"]).groups()
            raw = (self.stage_web / name).read_bytes()
            self.assertEqual(hashlib.sha1(raw).hexdigest()[:8], sha8, name)
            self.assertEqual(len(raw), part["size"], name)

    def test_staging_body_file_matches_the_page(self):
        html = self._read(self.stage_web, "index.html")
        m = re.search(r'"url":"(body\.bin)\?v=([0-9a-f]{8})","size":(\d+)', html)
        self.assertIsNotNone(m)
        raw = (self.stage_web / "body.bin").read_bytes()
        self.assertEqual(hashlib.sha1(raw).hexdigest()[:8], m.group(2))
        self.assertEqual(len(raw), int(m.group(3)))


class StagingHtmlUnitTests(unittest.TestCase):
    PAGE = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<title>Signify - Speech to ASL</title>\n'
            '<meta property="og:url" content="https://signify5.github.io/Sign-app/">\n'
            "<script>localStorage.getItem('signify.speed');localStorage.getItem('signify-style')</script>\n"
            '</head><body>\n<main>x</main></body></html>\n')

    def test_adds_noindex_label_and_staging_urls(self):
        out = staging_html(self.PAGE)
        self.assertEqual(out.count(ROBOTS_META), 1)
        self.assertIn("<title>STAGING - Signify - Speech to ASL</title>", out)
        self.assertIn(STAGING_BANNER + "\n<main>", out)
        self.assertIn(f'content="{STAGING_BASE}"', out)
        self.assertNotIn("Sign-app/\"", out)

    def test_renames_both_storage_keys(self):
        out = staging_html(self.PAGE)
        self.assertIn("'signify-staging.speed'", out)
        self.assertIn("'signify-staging-style'", out)
        self.assertNotIn("'signify.speed'", out)

    def test_each_insertion_happens_once(self):
        out = staging_html(self.PAGE)
        self.assertEqual(out.count("<title>STAGING - "), 1)
        self.assertEqual(out.count(STAGING_BANNER), 1)

    def test_missing_anchor_is_an_error_not_a_silent_copy(self):
        with self.assertRaises(ValueError):
            staging_html("<html>no head or body</html>")

    def test_write_pages_refuses_staging_without_web(self):
        with self.assertRaises(ValueError):
            library.write_pages({}, None, Path("x.html"), None, staging=True)


if __name__ == "__main__":
    unittest.main()
