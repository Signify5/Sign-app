"""Tests for the website build: python -m gloss_to_asl.library --from-pack --web <dir>.

Needs only numpy and scipy (the same as CI). The page smoke check needs node and is skipped without it.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SITE_TPL = REPO / "gloss_to_asl" / "assets" / "hand" / "site_tpl.html"
PLAYER_TPL = REPO / "gloss_to_asl" / "assets" / "hand" / "player_tpl.html"
PACK = REPO / "gloss_to_asl" / "assets" / "signs.json.gz"
SITE_URL = "https://signify5.github.io/Sign-app/"

CAUTION_NO_API = ("This site does not save the sentences you say or type. Browser speech recognition may send "
                  "microphone audio to your browser vendor.")
CAUTION_API = ("Sentences you say or type are sent to the translator service to help improve the translator. "
               "Browser speech recognition may send microphone audio to your browser vendor.")
GLOSS_API_VALUE = "https://gloss.example.test/api/"

# Every placeholder the two templates are expected to contain. If a template renames one,
# the "no placeholders left" test would otherwise pass vacuously.
EXPECTED_PLACEHOLDERS = {
    SITE_TPL: {"ENGINE", "TITLE", "CAUTION_TEXT", "GLOSSAPI", "TELEMETRY"},
    PLAYER_TPL: {"TITLE", "RIG", "TIMELINE", "LIBRARY", "BODY", "GLOSS"},
}
PLACEHOLDER = re.compile(r"/\*([A-Z_]+)\*/")


def node_path():
    return shutil.which("node")


def _has(needle: str, page: str, label: str) -> bool:
    # Short failure message: unittest would otherwise print the whole page.
    return needle in page or _fail(f"{label}: expected text not found: {needle[:120]!r}")


def _fail(message: str) -> bool:
    raise AssertionError(message)


class _IdCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.title = ""
        self._in_title = False
        self.scripts_inline = 0

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            self.ids.add(d["id"])
        if tag == "title":
            self._in_title = True
        if tag == "script" and "src" not in d and d.get("type") != "application/ld+json":
            self.scripts_inline += 1

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data


def _library_json(html: str) -> dict:
    # The player script declares: const RIG=...,TL0=...,LIB=<json>,BODYRIG=...
    m = re.search(r"LIB=(\{.*\}),BODYRIG=", html)
    if not m:
        raise AssertionError("LIB json not found in page")
    return json.loads(m.group(1))


def _run_build(out_dir: Path, gloss_api: str | None):
    env = dict(os.environ)
    env.pop("GLOSS_API", None)
    if gloss_api is not None:
        env["GLOSS_API"] = gloss_api
    cmd = [sys.executable, "-m", "gloss_to_asl.library", "--from-pack",
           "--web", str(out_dir / "web"), "-o", str(out_dir / "library.html")]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=600)


class WebBuildTests(unittest.TestCase):
    """Builds the site once without GLOSS_API and once with it, into a temp folder."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.no_api_dir = root / "no_api"
        cls.api_dir = root / "api"
        cls.no_api = _run_build(cls.no_api_dir, None)
        cls.api = _run_build(cls.api_dir, GLOSS_API_VALUE)
        cls.index_html = (cls.no_api_dir / "web" / "index.html").read_text(encoding="utf-8") \
            if cls.no_api.returncode == 0 else ""
        cls.library_html = (cls.no_api_dir / "library.html").read_text(encoding="utf-8") \
            if cls.no_api.returncode == 0 else ""
        cls.api_index_html = (cls.api_dir / "web" / "index.html").read_text(encoding="utf-8") \
            if cls.api.returncode == 0 else ""

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.no_api.returncode, 0, self.no_api.stderr[-2000:])
        self.assertEqual(self.api.returncode, 0, self.api.stderr[-2000:])

    def test_build_succeeds_and_reports_sign_count(self):
        self.assertIn("using the", self.no_api.stdout)
        self.assertRegex(self.no_api.stdout, r"using the \d+ signs in signs\.json\.gz")

    def test_expected_output_files_exist_and_are_not_empty(self):
        web = self.no_api_dir / "web"
        for name in ["index.html", "signs.bin", "signs-core.bin", "body.bin", "og.png", "sitemap.xml", "404.html"]:
            path = web / name
            self.assertTrue(path.is_file(), name)
            self.assertGreater(path.stat().st_size, 0, name)
        self.assertTrue((self.no_api_dir / "library.html").is_file())

    def test_templates_declare_the_placeholders_we_check(self):
        # Guard against a vacuous "no placeholders left" test.
        for tpl, names in EXPECTED_PLACEHOLDERS.items():
            found = set(PLACEHOLDER.findall(tpl.read_text(encoding="utf-8")))
            self.assertLessEqual(names, found, tpl.name)

    def test_no_placeholders_left_in_any_built_page(self):
        pages = {
            "web/index.html": self.index_html,
            "library.html": self.library_html,
            "web/index.html (GLOSS_API set)": self.api_index_html,
        }
        for name, html in pages.items():
            self.assertTrue(html, name)
            self.assertEqual(PLACEHOLDER.findall(html), [], name)
            self.assertFalse("<!--NAV-->" in html, name)

    def test_caution_text_without_gloss_api(self):
        self.assertTrue(_has(f"<dd>{CAUTION_NO_API}</dd>", self.index_html, "index"))
        self.assertFalse("translator service" in self.index_html, "translator text leaked into no-API page")
        self.assertTrue(_has('const GLOSS_API="";', self.index_html, "index"))

    def test_caution_text_with_gloss_api(self):
        self.assertTrue(_has(f"<dd>{CAUTION_API}</dd>", self.api_index_html, "api index"))
        self.assertFalse(CAUTION_NO_API in self.api_index_html, "no-API caution leaked into API page")
        # Trailing slash is stripped from the API base.
        self.assertTrue(_has('const GLOSS_API="https://gloss.example.test/api";', self.api_index_html, "api index"))

    def test_sign_count_matches_pack_and_both_pages(self):
        with gzip.open(PACK, "rt", encoding="utf-8") as fh:
            pack_signs = json.load(fh)["signs"]
        expected = len(pack_signs)
        self.assertGreater(expected, 0)
        self.assertIn(f"using the {expected} signs", self.no_api.stdout)
        for name, html in [("index", self.index_html), ("library", self.library_html)]:
            self.assertEqual(len(_library_json(html)["signs"]), expected, name)

    def test_every_sign_has_a_valid_clip_entry(self):
        # Each sign is [offset, frame_count, hand_mask]; mask 1=left, 2=right, 3=both.
        signs = _library_json(self.index_html)["signs"]
        for gloss, entry in signs.items():
            self.assertEqual(len(entry), 3, gloss)
            offset, frames, mask = entry
            self.assertGreaterEqual(offset, 0, gloss)
            self.assertGreater(frames, 0, gloss)
            self.assertIn(mask, (1, 2, 3), gloss)

    def test_sign_parts_hash_and_size_match_files(self):
        lib = _library_json(self.index_html)
        self.assertFalse("blob" in lib, "raw blob should be split out of the page")
        self.assertFalse("layout" in lib, "sign layout belongs to each part")
        parts = lib["parts"]
        self.assertEqual([p["url"].split("?")[0] for p in parts], ["signs-core.bin", "signs.bin"])
        for part in parts:
            m = re.fullmatch(r"(signs(?:-core)?\.bin)\?v=([0-9a-f]{8})", part["url"])
            self.assertIsNotNone(m, part["url"])
            raw = (self.no_api_dir / "web" / m.group(1)).read_bytes()
            self.assertEqual(hashlib.sha1(raw).hexdigest()[:8], m.group(2), m.group(1))
            self.assertEqual(len(raw), part["size"], m.group(1))
        self.assertGreater(parts[0]["rows"], 0)
        self.assertEqual(parts[0]["rows"] + parts[1]["rows"], sum(n * bin(mask).count("1")
                                                                    for _, n, mask in lib["signs"].values()))

    def test_cdn_scripts_have_integrity_hashes(self):
        # Hashes of the exact files at these jsDelivr URLs (computed by downloading each file and hashing it).
        expected = {
            "https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js":
                "sha384-vV17nr/rMaJqmeZkFUzXLpHdQ+ME5QHKdydaqqN+3Ga39RJlNrTatJxHwGV4ml2C",
            "https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/environments/RoomEnvironment.js":
                "sha384-NG9Vjao8FDKsRPhzsQGvMRSCrkgzJlysZlYZ69P52mH1tEpkurCHq0M8jbSP7/gl",
        }
        found = {}
        for tag in re.findall(r"<script [^>]*src=\"https://cdn\.jsdelivr\.net/[^>]*>", self.index_html):
            src = re.search(r'src="([^"]+)"', tag).group(1)
            self.assertIn('crossorigin="anonymous"', tag, src)
            found[src] = re.search(r'integrity="([^"]+)"', tag).group(1)
        self.assertEqual(found, expected)

    def test_mic_consent_line_is_next_to_the_mic_and_links_privacy(self):
        mic = self.index_html.index('id="mic"')
        note = self.index_html.index('class="mic-note"')
        self.assertGreater(note, mic)
        self.assertLess(note - mic, 600, "consent line should sit right under the mic button")
        line = self.index_html[note:self.index_html.index("</p>", note)]
        self.assertIn("Speech is handled by your browser", line)
        self.assertIn("may send audio to its vendor", line)
        self.assertIn('href="privacy.html"', line)
        self.assertNotIn(" hidden", line)

    def test_privacy_page_names_storage_and_third_parties(self):
        privacy = (self.no_api_dir / "web" / "privacy.html").read_text(encoding="utf-8")
        for needle in ["signify.speed", "signify-style", "fonts.googleapis.com", "fonts.gstatic.com",
                       "cdn.jsdelivr.net", "Contacted when the page opens", "How long data is kept",
                       "29 November 2026"]:
            self.assertIn(needle, privacy)
        self.assertNotIn("translator service at", privacy, "translator text leaked into no-API privacy page")

    def test_age_check_comes_before_the_app_and_locks_it(self):
        html = self.index_html
        self.assertLess(html.index('id="gate"'), html.index('id="app"'), "the age check should come before the app")
        self.assertIn('<section id="gate" class="gate" aria-labelledby="gateTitle" hidden>', html)
        self.assertIn('<div class="app" id="app" data-state="loading">', html)
        self.assertIn("app.inert=gateState!=='pass';", html)
        for needle in ['<form id="ageForm"', '<input id="age" type="number"', '<label for="age">',
                       'id="gateErr"', 'id="gateBlock"', "const GATE_KEY='signify.access'",
                       "localStorage.setItem(GATE_KEY,gateState)", "if(gateState==='pass')enableInputs();"]:
            self.assertIn(needle, html)
        # The question itself must not hint at the 13 threshold.
        question = html[html.index('<form id="ageForm"'):html.index('<div id="gateBlock"')]
        self.assertNotIn("13", question)

    def test_age_check_keeps_only_the_access_key_in_storage(self):
        # The only new key is signify.access; the age is never written to storage.
        html = self.index_html
        self.assertEqual(html.count("localStorage.setItem("), 3, "expected: speed, style (in the player) and the access flag")
        self.assertIn("localStorage.setItem(GATE_KEY,gateState)", html)

    def test_privacy_page_states_the_age_rule_and_the_new_key(self):
        privacy = (self.no_api_dir / "web" / "privacy.html").read_text(encoding="utf-8")
        for needle in ["signify.access", "under 13", "The age itself is not saved and is not sent anywhere",
                       "three items in your browser", 'id="children"', "Age and children"]:
            self.assertIn(needle, privacy)

    def test_contact_and_mailto_on_main_page_privacy_and_terms(self):
        mailto = 'href="mailto:vedantdaga04@gmail.com"'
        terms = (self.no_api_dir / "web" / "terms.html").read_text(encoding="utf-8")
        privacy = (self.no_api_dir / "web" / "privacy.html").read_text(encoding="utf-8")
        for name, page in [("index", self.index_html), ("privacy", privacy), ("terms", terms)]:
            self.assertIn(mailto, page, name)
            self.assertIn("Vedant Daga", page, name)

    def test_terms_and_pages_do_not_call_the_code_gpl(self):
        terms = (self.no_api_dir / "web" / "terms.html").read_text(encoding="utf-8")
        self.assertIn("All rights reserved", terms)
        for name, page in [("index", self.index_html), ("privacy", (self.no_api_dir / "web" / "privacy.html").read_text(encoding="utf-8")),
                           ("terms", terms), ("library", self.library_html)]:
            self.assertNotIn("Code is GPL", page, name)
            self.assertNotIn("free software under", page, name)
            self.assertNotIn("GPL-3.0 license in LICENSE cover", page, name)

    def test_license_file_is_all_rights_reserved(self):
        text = (REPO / "LICENSE").read_text(encoding="ascii")
        self.assertTrue(text.startswith("All rights reserved"))
        self.assertIn("Copyright 2026 Vedant Daga and the Signify contributors.", text)
        self.assertIn("No permission is granted to use, run, copy, modify", text)
        self.assertNotIn("GNU GENERAL PUBLIC LICENSE", text)

    def test_landscape_phone_layout_rule_is_in_the_page(self):
        # Short landscape phones (360 to 390 px high): the input and mic must fit on the first screen.
        self.assertIn("@media (max-width:959px) and (orientation:landscape) and (max-height:500px){#view{height:170px;min-height:0}"
                      ".brand{padding:8px 16px}.controls{padding-top:10px}.input{gap:6px}}",
                      self.index_html)

    def test_signs_failure_has_its_own_error_event(self):
        # Only a failure of the hands may show "The hands could not load": the sign handler must not reuse it.
        self.assertIn("'signserror'", self.index_html)
        self.assertIn("The signs could not load", self.index_html)
        self.assertEqual(self.index_html.count("CustomEvent('playererror'"), 1)

    def test_index_page_structure_without_a_browser(self):
        parser = _IdCollector()
        parser.feed(self.index_html)
        self.assertEqual(parser.title, "Signify - Speech to ASL")
        for needed in ["mic", "text", "say", "status", "speed", "eng", "words", "note", "view", "loader"]:
            self.assertIn(needed, parser.ids)
        self.assertGreaterEqual(parser.scripts_inline, 2)

    def test_sitemap_and_404(self):
        sitemap = (self.no_api_dir / "web" / "sitemap.xml").read_text(encoding="utf-8")
        self.assertTrue(_has(f"<loc>{SITE_URL}</loc>", sitemap, "sitemap"))
        page404 = (self.no_api_dir / "web" / "404.html").read_text(encoding="utf-8")
        self.assertTrue(_has('href="/Sign-app/"', page404, "404"))


class PageSmokeTests(unittest.TestCase):
    """Runs the built page's inline scripts in node with a DOM stub, so no browser is needed."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        res = _run_build(cls.dir, None)
        cls.build_ok = res.returncode == 0
        cls.build_err = res.stderr[-2000:]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @unittest.skipUnless(node_path(), "node is not on PATH")
    def test_page_loads_and_escapes_user_text(self):
        self.assertTrue(self.build_ok, self.build_err)
        res = subprocess.run([node_path(), str(REPO / "tests" / "page_check.js"),
                              str(self.dir / "web" / "index.html")],
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertTrue(report["ok"], report)
        self.assertGreater(report["scripts"], 0)
        self.assertEqual(report["syntaxErrors"], [])
        self.assertEqual(report["runErrors"], [])
        self.assertTrue(report["engEscaped"], report["engHtml"])


if __name__ == "__main__":
    unittest.main()
