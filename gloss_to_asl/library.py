from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import webbrowser
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gloss_to_asl.aliases import DROP, resolve_aliases
from gloss_to_asl.clips import ClipIndex, ClipIndexError
from gloss_to_asl.fingerspell import ALPHABET, CHANGE_S, DOUBLE_SHIFT_M, HOLD_S, PATH_S, letter_frames, letter_pose
from gloss_to_asl.hand3d import HANDS, MIRROR, TEMPLATE_PATH, Pose, Rig, Tracks, _blob, body_json, pack_rig, rest_pose, sign_track
from gloss_to_asl.motion import FPS, TRANSITION_S, Motion, MotionError

LIB_FPS = 15.0
GAP_S = 0.1
POS_SCALE = 1e4
FAILED_FAULTS = 10
SITE_TEMPLATE = Path(__file__).resolve().parent / "assets" / "hand" / "site_tpl.html"
GLOSS_JS = Path(__file__).resolve().parent / "assets" / "hand" / "gloss.js"
NOUNS_PATH = GLOSS_JS.with_name("nouns.txt")
PACK_PATH = Path(__file__).resolve().parent / "assets" / "signs.json.gz"
SITE_URL = "https://signify5.github.io/Sign-app/"
POLICY_UPDATED = "29 November 2026"
ISSUES_URL = "https://github.com/Signify5/Sign-app/issues"
CONTACT_EMAIL = "vedantdaga04@gmail.com"
CONTACT_URL = f"mailto:{CONTACT_EMAIL}"
# The staging copy is published at /Sign-app/staging/ (see docs/staging.md).
STAGING_BASE = SITE_URL + "staging/"
STAGING_TITLE = "STAGING - "
ROBOTS_META = '<meta name="robots" content="noindex, nofollow">'
STAGING_BANNER = ('<div id="stagingLabel" class="staging-label" role="status">'
                  'STAGING: test copy of Signify, not the live site</div>')
# The banner's look is a style block, not a style attribute: the page's Content-Security-Policy allows no style attributes.
STAGING_CSS = (".staging-label{background:#B45309;color:#FFFFFF;font:600 13px/1.4 system-ui,sans-serif;"
               "padding:6px 12px;text-align:center}")
# Production and staging share one origin, so localStorage is shared. The staging copy uses its own key names.
STAGING_KEYS = (
    ("'signify.speed'", "'signify-staging.speed'"),
    ("'signify-style'", "'signify-staging-style'"),
    ("'signify.access'", "'signify-staging.access'"),
    ("<code>signify.speed</code>", "<code>signify-staging.speed</code>"),
    ("<code>signify-style</code>", "<code>signify-staging-style</code>"),
    ("<code>signify.access</code>", "<code>signify-staging.access</code>"),
)

PRESETS = [
    "HELLO NICE MEET YOU",
    "THANK YOU",
    "MY NAME VEDANT",
    "WHAT YOUR NAME",
    "I WANT LEARN SIGN LANGUAGE",
    "WHERE BATHROOM",
    "HOW YOU",
    "SEE YOU LATER",
    "GOOD MORNING",
    "PLEASE HELP ME",
    "I DON'T WANT",
    "I LOVE YOU",
]
SPELLED = {"VEDANT"}


def agent_track(rig: Rig, person: Tracks) -> Tracks:
    q = letter_pose(rig, "B").quats.copy()
    thumb = [b for b, _ in rig.chains["thumb"]]
    q[thumb] = rest_pose(rig).quats[thumb]
    return {h: None if t is None else [Pose(p.pos, np.concatenate([p.quats[:1], q[1:]])) for p in t]
            for h, t in person.items()}


def vocabulary(index: ClipIndex, keep_failed: bool = False) -> List[str]:
    return [g for g in index.glosses if (len(g) > 1 or g == "I")
            and (keep_failed or index.best(g).faults < FAILED_FAULTS)]


def failed_glosses(index: ClipIndex) -> List[str]:
    return [g for g in index.glosses if index.best(g).faults >= FAILED_FAULTS]


def _canon(q: np.ndarray) -> np.ndarray:
    return q * np.where(q[..., 3:4] < 0, -1.0, 1.0)


def _delta(a: np.ndarray) -> np.ndarray:
    return np.diff(a, axis=0, prepend=np.zeros((1, a.shape[1]), a.dtype)).astype(a.dtype)


def pack_library(rig: Rig, index: ClipIndex, glosses: Sequence[str],
                 progress: Optional[Callable[[int, int], None]] = None) -> dict:
    head: List[np.ndarray] = []
    bones: List[np.ndarray] = []
    meta: Dict[str, List[int]] = {}
    k = 0
    made: Dict[str, Tracks] = {}

    def track(gloss: str) -> Optional[Tracks]:
        if gloss == "AGENT":
            return agent_track(rig, made["PERSON"]) if "PERSON" in made else None
        clip = index.best(gloss)
        try:
            return sign_track(rig, Motion.load(clip.path), fps=LIB_FPS) if clip else None
        except MotionError:
            return None

    for i, gloss in enumerate(list(glosses) + ["AGENT"]):
        if progress:
            progress(i, len(glosses))
        tracks = track(gloss)
        if tracks is None:
            continue
        if gloss == "PERSON":
            made[gloss] = tracks
        n = max(len(t) for t in tracks.values() if t is not None)
        mask = 0
        for bit, h in enumerate(HANDS):
            if tracks[h] is None:
                continue
            mask |= 1 << bit
            q = _canon(np.stack([p.quats for p in tracks[h]]))
            pos = np.stack([p.pos for p in tracks[h]])
            head.append(_delta(np.round(np.concatenate([pos * POS_SCALE, q[:, 0] * 32767], 1)).astype("<i2")))
            bones.append(_delta(np.round(q[:, 1:, :3].reshape(n, -1) * 127).astype("i1")))
        meta[gloss] = [k, n, mask]
        k += n * bin(mask).count("1")
    layout, blob = _blob([("head", np.concatenate(head).ravel()), ("bones", np.concatenate(bones).ravel())])
    flat = lambda p: [round(float(v), 5) for v in np.concatenate([p.pos, p.quats.ravel()])]
    draw = int(round(PATH_S * FPS))
    nouns = [g for g in NOUNS_PATH.read_text(encoding="utf-8").split() if g in meta]
    alias, _, tags = resolve_aliases(meta, nouns)
    return {
        "fps": LIB_FPS, "outFps": FPS, "posScale": POS_SCALE, "nBones": len(rig.names),
        "hands": list(HANDS), "mirror": [MIRROR[h] for h in HANDS],
        "transition": TRANSITION_S, "gap": GAP_S,
        "hold": HOLD_S, "change": CHANGE_S, "doubleShift": DOUBLE_SHIFT_M,
        "rest": flat(rest_pose(rig)),
        "letters": {c: [flat(p) for p in letter_frames(rig, c, draw if ALPHABET[c].path else 1)] for c in ALPHABET},
        "signs": meta, "presets": PRESETS, "alias": alias, "drop": DROP,
        "tags": tags, "nouns": nouns,
        "layout": layout, "blob": blob,
    }


def split_blob(pack: dict, folder: Path, name: str) -> dict:
    raw = base64.b64decode(pack["blob"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(raw)
    out = {k: v for k, v in pack.items() if k != "blob"}
    out["url"] = f"{name}?v={hashlib.sha1(raw).hexdigest()[:8]}"
    out["size"] = len(raw)
    return out


CORE_PART = "signs-core.bin"
REST_PART = "signs.bin"


def sign_rows(signs: Dict[str, List[int]]) -> int:
    """Animation rows used by the signs: one per frame per hand."""
    return sum(n * bin(mask).count("1") for _, n, mask in signs.values())


def phrase_glosses() -> set:
    """Glosses named by the built-in phrase table in gloss.js (the app's own list of common phrases)."""
    m = re.search(r"const PHRASES = (\[.*?\]);", GLOSS_JS.read_text(encoding="utf-8"), re.S)
    if not m:
        raise SystemExit(f"no PHRASES table found in {GLOSS_JS.name}")
    return {g for phrase in json.loads(m.group(1)) for g in phrase["gloss"]}


def core_glosses(signs: Dict[str, List[int]]) -> List[str]:
    """Signs loaded first on the website: every word in the presets and the phrase table that has a sign."""
    wanted = phrase_glosses()
    for phrase in PRESETS:
        wanted.update(preset_match(phrase, set(signs))[0])
    return [g for g in signs if g in wanted]


def split_pack(lib: dict, core: Sequence[str], folder: Path) -> dict:
    """Splits the sign rows into two files: the core signs first, then every other sign.

    Each sign's rows are copied unchanged, so once both files are loaded the decoded data is identical
    to the single blob. Sign offsets are renumbered so the core rows come first.
    """
    signs = lib["signs"]
    layout = {name: (dtype, off, size) for name, dtype, off, size in lib["layout"]}
    raw = gzip.decompress(base64.b64decode(lib["blob"]))
    bw = (lib["nBones"] - 1) * 3

    def arr(name, cols):
        dtype, off, size = layout[name]
        return np.frombuffer(raw, dtype=np.dtype(dtype), count=size, offset=off).reshape(-1, cols)

    head, bones = arr("head", 7), arr("bones", bw)
    core_set = set(core)
    order = [[g for g in signs if g in core_set], [g for g in signs if g not in core_set]]
    new_signs, chunks, rows = {}, ([], []), [0, 0]
    k = 0
    for part, names in enumerate(order):
        for g in names:
            old, n, mask = signs[g]
            cnt = n * bin(mask).count("1")
            chunks[part].append((head[old:old + cnt], bones[old:old + cnt]))
            new_signs[g] = [k, n, mask]
            k += cnt
            rows[part] += cnt
    if not chunks[0]:
        raise SystemExit("no core signs: check PRESETS and the phrase table")
    parts = []
    for part, name in enumerate([CORE_PART, REST_PART]):
        h = [c[0] for c in chunks[part]]
        b = [c[1] for c in chunks[part]]
        h_all = np.concatenate(h) if h else np.zeros((0, 7), "<i2")
        b_all = np.concatenate(b) if b else np.zeros((0, bw), "|i1")
        layout_p, blob = _blob([("head", h_all.astype("<i2").ravel()), ("bones", b_all.astype("|i1").ravel())])
        data = base64.b64decode(blob)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
        parts.append({"url": f"{name}?v={hashlib.sha1(data).hexdigest()[:8]}", "size": len(data),
                      "rows": rows[part], "layout": layout_p})
    out = {key: val for key, val in lib.items() if key not in ("blob", "layout")}
    out["signs"] = new_signs
    out["parts"] = parts
    return out


def gloss_api_url() -> str:
    return os.environ.get("GLOSS_API", "").rstrip("/")


TELEMETRY_JS = GLOSS_JS.with_name("telemetry.js")
_TELEMETRY_URL = re.compile(
    r"https://[A-Za-z0-9.-]+(?::\d{1,5})?(?:/[A-Za-z0-9._~-]+)*"
    r"|http://(?:127\.0\.0\.1|localhost)(?::\d{1,5})?(?:/[A-Za-z0-9._~-]+)*")


def telemetry_url() -> str:
    """The collector address from TELEMETRY_URL. Empty means the website sends no reports and has no telemetry code."""
    url = os.environ.get("TELEMETRY_URL", "").strip().rstrip("/")
    if url and not _TELEMETRY_URL.fullmatch(url):
        raise SystemExit("TELEMETRY_URL must be an https:// address, for example "
                         "https://signify-telemetry.example.workers.dev (http is only accepted for 127.0.0.1 "
                         "and localhost, for local tests)")
    return url


def telemetry_block(url: str) -> str:
    """The inline script tags for the reports client. Empty when there is no collector."""
    if not url:
        return ""
    js = TELEMETRY_JS.read_text(encoding="utf-8")
    if "</script" in js.lower() or "<!--" in js:
        raise ValueError("telemetry.js must not contain a script end tag or an HTML comment")
    config = json.dumps({"url": url}, separators=(",", ":"))
    return "<script>window.SIGNIFY_TELEMETRY=" + config + ";</script>\n<script>\n" + js + "</script>"


def _insert_once(html: str, anchor: str, text: str) -> str:
    if html.count(anchor) < 1:
        raise ValueError(f"staging build: anchor {anchor!r} not found in page")
    return html.replace(anchor, anchor + text, 1)


def staging_html(html: str) -> str:
    """Turns a built page into its staging copy: noindex, a visible STAGING label, staging URLs and storage keys."""
    html = html.replace(SITE_URL, STAGING_BASE)
    for old, new in STAGING_KEYS:
        html = html.replace(old, new)
    html = _insert_once(html, '<meta charset="utf-8">', ROBOTS_META)
    html = _insert_once(html, "<title>", STAGING_TITLE)
    html = _insert_once(html, "<body>", STAGING_BANNER)
    if html.count("</head>") != 1:
        raise ValueError("staging build: expected exactly one </head> in the page")
    return html.replace("</head>", f"<style>{STAGING_CSS}</style></head>", 1)


# Content-Security-Policy for every built page. GitHub Pages cannot send headers, so the policy is a <meta> tag.
# Inline <script> and <style> blocks are allowed by hash (no 'unsafe-inline'). A <meta> policy ignores frame-ancestors,
# report-uri and sandbox, so those are not set here; docs/pentest.md records what that leaves open.
CDN_ORIGIN = "https://cdn.jsdelivr.net"
FONTS_CSS_ORIGIN = "https://fonts.googleapis.com"
FONTS_FILE_ORIGIN = "https://fonts.gstatic.com"


class _InlineBlocks(HTMLParser):
    """The inline <script> and <style> blocks with no attributes, with their exact text (as a browser sees it)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.scripts: List[str] = []
        self.styles: List[str] = []
        self._tag: Optional[str] = None
        self._text: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style") and not attrs and self._tag is None:
            self._tag = tag
            self._text = []

    def handle_data(self, data):
        if self._tag is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if self._tag is not None and tag == self._tag:
            (self.scripts if tag == "script" else self.styles).append("".join(self._text))
            self._tag = None


def _hash_source(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"


def _unique(items) -> List[str]:
    return list(dict.fromkeys(items))


def origin_of(url: str) -> str:
    """scheme://host[:port] of an address, for a connect-src entry."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def content_security_policy(html: str, connect: Optional[Sequence[str]] = None) -> str:
    """The policy for one page. connect: the origins the page may call (None: the page makes no requests)."""
    parser = _InlineBlocks()
    parser.feed(html)
    parser.close()
    scripts = _unique(_hash_source(t) for t in parser.scripts)
    styles = _unique(_hash_source(t) for t in parser.styles)
    # A page with no script (the legal pages, the 404 page) gets no script source at all, not even the CDN.
    script_src = " ".join([*scripts, CDN_ORIGIN]) if scripts else "'none'"
    connect_src = "'none'" if connect is None else " ".join(["'self'", *_unique(connect)])
    directives = [
        "default-src 'none'",
        "script-src " + script_src,
        "style-src " + " ".join([*styles, FONTS_CSS_ORIGIN]),
        f"font-src {FONTS_FILE_ORIGIN}",
        "img-src 'self' data:",
        f"connect-src {connect_src}",
        "base-uri 'none'",
        "form-action 'none'",
        "object-src 'none'",
    ]
    return "; ".join(directives)


def with_csp(html: str, connect: Optional[Sequence[str]] = None) -> str:
    """Adds the Content-Security-Policy meta tag right after the charset tag (every built page has one)."""
    meta = f'<meta http-equiv="Content-Security-Policy" content="{content_security_policy(html, connect)}">'
    return _insert_once(html, '<meta charset="utf-8">', meta)


def write_library(lib: dict, out: Path, rig: Rig, title: str = "ASL signs and alphabet",
                  template: Path = TEMPLATE_PATH, nav: str = "", split: bool = False,
                  staging: bool = False, telemetry: str = "") -> Path:
    # The staging copy never uses the translator service, so it sends nothing to it.
    gloss_api = "" if staging else gloss_api_url()
    # The staging copy never has the reports client, so it sends no reports either.
    telemetry = "" if staging else telemetry
    caution = ("Sentences you say or type are sent to the translator service to help improve the translator. "
               "Browser speech recognition may send microphone audio to your browser vendor."
               if gloss_api else
               "This site does not save the sentences you say or type. Browser speech recognition may send "
               "microphone audio to your browser vendor.")
    body = body_json()
    if split:
        lib = split_pack(lib, core_glosses(lib["signs"]), Path(out).parent)
        if body != "null":
            body = json.dumps(split_blob(json.loads(body), Path(out).parent, "body.bin"), separators=(",", ":"))
    else:
        lib = {**lib, "rows": sign_rows(lib["signs"])}
    html = template.read_text(encoding="utf-8").replace("<!--NAV-->", nav)
    if "/*ENGINE*/" in html:
        player = TEMPLATE_PATH.read_text(encoding="utf-8")
        html = html.replace("/*ENGINE*/", player[player.index("<script src="):player.rindex("</body>")])
    html = (html.replace("/*TITLE*/", title)
                .replace("/*RIG*/", json.dumps(pack_rig(rig), separators=(",", ":")))
                .replace("/*TIMELINE*/", "null")
                .replace("/*BODY*/", body)
                .replace("/*GLOSS*/", GLOSS_JS.read_text(encoding="utf-8"))
                .replace("/*GLOSSAPI*/", json.dumps(gloss_api))
                .replace("/*CAUTION_TEXT*/", caution)
                .replace("/*LIBRARY*/", json.dumps(lib, separators=(",", ":")))
                .replace("/*TELEMETRY*/", telemetry_block(telemetry)))
    if staging:
        html = staging_html(html)
    # Last, so the hashes match the final page. The page may call only its own origin and the addresses built in.
    html = with_csp(html, [origin_of(u) for u in (gloss_api, telemetry) if u])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def save_pack(lib: dict, path: Path = PACK_PATH) -> Path:
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(lib, fh, separators=(",", ":"))
    return path


def load_pack(path: Path = PACK_PATH) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lib = json.load(fh)
    lib["alias"], _, lib["tags"] = resolve_aliases(lib["signs"], lib["nouns"])
    lib["drop"] = DROP
    return lib


LEGAL_CSS = """:root{--bg:#F5F7F8;--surface:#FFFFFF;--ink:#14202B;--ink-2:#4E5B68;--rule:#DCE2E7;--accent:#2F5BD3;--sans:"Instrument Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"JetBrains Mono",ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 var(--sans);-webkit-font-smoothing:antialiased}
a{color:var(--accent);text-underline-offset:3px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.brand{padding:14px 16px;border-bottom:1px solid var(--rule)}
.brand a{font-size:19px;font-weight:600;letter-spacing:-.01em;color:var(--ink);text-decoration:none}
main{max-width:680px;margin:0 auto;padding:24px 16px 48px;overflow-wrap:anywhere}
h1{margin:0 0 8px;font-size:28px;line-height:1.25;font-weight:600;letter-spacing:-.01em}
h2{margin:32px 0 8px;font-size:19px;font-weight:600;line-height:1.3}
p{margin:0 0 12px}
ul{margin:0 0 12px;padding-left:20px}
li{margin:0 0 8px}
.meta{margin:0 0 16px;font-size:14px;color:var(--ink-2)}
code{font:14px var(--mono);background:var(--surface);border:1px solid var(--rule);border-radius:3px;padding:0 4px}
.foot{margin-top:40px;padding-top:16px;border-top:1px solid var(--rule);font-size:14px;color:var(--ink-2)}
"""


def _legal_page(title: str, description: str, body: str, other: str) -> str:
    return ("<!doctype html>\n"
            "<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
            f"<title>{title} - Signify</title>\n"
            f"<meta name=\"description\" content=\"{description}\">\n"
            "<meta name=\"color-scheme\" content=\"light\">\n"
            "<link rel=\"icon\" href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
            "%3Crect width='64' height='64' rx='12' fill='%230F2A5C'/%3E%3Ccircle cx='32' cy='32' r='14' fill='%23F2C14E'/%3E%3C/svg%3E\">\n"
            f"<style>\n{LEGAL_CSS}</style></head><body>\n"
            "<header class=\"brand\"><a href=\"./\">Signify</a></header>\n"
            f"<main>\n<h1>{title}</h1>\n<p class=\"meta\">Last updated {POLICY_UPDATED}.</p>\n{body}"
            f"<nav class=\"foot\">{other}</nav>\n"
            "</main></body></html>\n")


def on_load_exceptions(gloss_api: str, telemetry: str) -> str:
    """What the page may contact on load, besides the sites listed above. Empty when nothing else is contacted."""
    parts = []
    if gloss_api:
        parts.append("the translator service's health check, if this copy was built with one")
    if telemetry:
        parts.append("the usage-report collector, but only for a visitor who passed the age check on an earlier visit "
                     "(its one page-view report is sent a few seconds after the page opens)")
    return (" except " + ", and ".join(parts)) if parts else ""


def privacy_page(gloss_api: str, telemetry: str = "") -> str:
    if gloss_api:
        url = escape(gloss_api)
        service = (
            "<h2>Translator service</h2>\n"
            f"<p>This copy of the site was built with a translator service at <code>{url}</code>. "
            "For each sentence you say or type, the page sends that sentence "
            f"and whether it was spoken or typed to <code>{url}/analyze</code>. "
            f"When the page loads, it also sends a request to <code>{url}/health</code>. "
            "If the service fails or does not answer within 4 seconds, the page uses its built-in rules instead. "
            "How long that service keeps sentences is not described on this page.</p>\n")
    else:
        service = (
            "<h2>Translator service</h2>\n"
            "<p>This copy of the site was built without a translator service. Sentences are analyzed in your "
            "browser and are not sent to any translator service.</p>\n")
    if telemetry:
        url = escape(telemetry)
        collector = ("<li><b>Signify's usage and error reports</b>: after you pass the age check, the page sends its "
                     f"own reports to <code>{url}</code>. See <a href=\"#reports\">Usage and error reports</a> below.</li>\n")
        measure = (
            "<h2 id=\"reports\">Usage and error reports</h2>\n"
            f"<p>This copy of the site sends its own usage and error reports to <code>{url}</code>. That collector runs on "
            "Cloudflare Workers, with its database on Cloudflare D1. Cloudflare receives each request, including your IP "
            "address, and may keep its own logs under its own policies. The collector does not store IP addresses.</p>\n"
            "<p>Reports are sent only after you pass the age check. Nothing is sent if your browser has Do Not Track or "
            "Global Privacy Control turned on. Before you pass, a few reports may wait in the page's memory. They are "
            "sent after a pass, and dropped if you never pass.</p>\n"
            "<p>The reports contain:</p>\n"
            "<ul>\n"
            "<li>page views of the app;</li>\n"
            "<li>counts of sentences signed, with the number of words and signs in each. The words themselves are not sent;</li>\n"
            "<li>when the microphone is started, and the new value when the style or the speed setting is changed;</li>\n"
            "<li>timings: how long the page took to be ready, how long each sign file took to download, when the first "
            "sign was shown, and how long a sentence took to be signed;</li>\n"
            "<li>errors: the kind of error, the file and line where it happened, and a short message with web addresses "
            "and quoted text removed;</li>\n"
            "<li>short log entries with a code, for example that speech recognition reported a network error;</li>\n"
            "<li>a random id for each page load. It is kept in the page's memory only, is not saved and is not linked to "
            "any other visit.</li>\n"
            "</ul>\n"
            "<p>Never sent: the sentences you say or type, speech transcripts, your age, cookies, or any id that lasts "
            "between visits.</p>\n"
            "<p>Reports are kept for 30 days and then deleted by a scheduled job. Only the site owner can read them, "
            "through a dashboard protected by a secret token.</p>\n")
        keep = "<li>Usage and error reports: kept for 30 days, then deleted (see Usage and error reports).</li>\n"
        no_analytics = ("<li>The site's code sets no cookies. It has no third-party analytics or advertising code. "
                        "Its own usage and error reports are described under <a href=\"#reports\">Usage and error "
                        "reports</a>.</li>\n")
        cookies = ("<li>The site's code sets no cookies.</li>\n"
                   "<li>The site has no third-party analytics or advertising code. Its own usage and error reports are "
                   "described above.</li>\n")
    else:
        collector = measure = keep = ""
        no_analytics = "<li>The site's code sets no cookies and includes no analytics or advertising code.</li>\n"
        cookies = ("<li>The site's code sets no cookies.</li>\n"
                   "<li>The site has no analytics or tracking code and no advertising code.</li>\n")
    body = (
        "<h2>The short version</h2>\n"
        "<ul>\n"
        "<li>Signify has no accounts, no sign-up and no login.</li>\n"
        "<li>Before the app opens, the page asks your age. You type it yourself, it is not checked, and it is not saved "
        "or sent anywhere. Signify is not available to anyone under 13 (see <a href=\"#children\">Age and children</a>).</li>\n"
        + no_analytics +
        "<li>The site's code does not save what you say or type.</li>\n"
        "<li>The site loads a few outside services, listed below.</li>\n"
        "</ul>\n"
        "<h2>Contacted when the page opens</h2>\n"
        "<p>When the page opens, your browser contacts GitHub Pages (the page and its sign data), "
        "fonts.googleapis.com and fonts.gstatic.com (Google Fonts), and cdn.jsdelivr.net (jsDelivr, for the 3D engine). "
        "Nothing else is contacted on load"
        + on_load_exceptions(gloss_api, telemetry) +
        ".</p>\n"
        "<h2>What leaves your device</h2>\n"
        "<ul>\n"
        "<li><b>GitHub Pages</b> hosts the site. Like any web host, GitHub receives the requests your browser "
        "makes to load the pages, including your IP address, and may keep server logs. This project's code does "
        "not control those logs.</li>\n"
        "<li><b>Google Fonts</b>: the page loads fonts from fonts.googleapis.com and fonts.gstatic.com, so Google "
        "receives your IP address and browser details.</li>\n"
        "<li><b>jsDelivr</b>: the 3D engine (Three.js 0.147.0) loads from cdn.jsdelivr.net, so jsDelivr receives "
        "your IP address and browser details.</li>\n"
        "<li><b>Browser speech recognition</b>: when you press Start listening, your browser's speech recognition "
        "hears your voice. The project README says this sends your voice to Google or Microsoft to turn it into "
        "text. The site's code does not record audio. What those companies keep is up to them.</li>\n"
        + collector +
        "<li><b>Credit links</b> go to other sites only when you click them.</li>\n"
        "</ul>\n"
        + service +
        "<h2>What is stored in your browser</h2>\n"
        "<p>The site saves three items in your browser's local storage. It saves nothing else.</p>\n"
        "<ul>\n"
        "<li><code>signify.speed</code>: the signing speed slider, from 0.5 to 2.5. The page writes it each time "
        "it loads, using 1.5 unless you have moved the slider.</li>\n"
        "<li><code>signify-style</code>: whether the signer is shown as cartoon (<code>toon</code>) or realistic "
        "(<code>real</code>). It is set to <code>toon</code> on your first visit unless you choose realistic.</li>\n"
        "<li><code>signify.access</code>: the result of the age check. It is <code>pass</code> if you entered 13 or "
        "over, or <code>blocked</code> if you entered under 13. It never holds your age. Without it, the page asks "
        "your age again.</li>\n"
        "</ul>\n"
        "<p>The site's code uses no other browser storage: no cookies, no session storage and no IndexedDB.</p>\n"
        "<p>The sentences you say or type are kept in memory only while the page is open. They are not written "
        "to storage.</p>\n"
        + measure +
        "<h2>The desktop app</h2>\n"
        "<p>The desktop app runs on your own computer. It has no age check, and it sends no usage or error reports to this site. "
        "It saves microphone audio to a WAV file only if you tick <b>Save microphone audio to a WAV file</b> before you press "
        "Start. That box is off by default. Recordings go to the <code>recordings</code> folder in the project folder, and you "
        "can delete them at any time.</p>\n"
        "<h2>How long data is kept</h2>\n"
        "<ul>\n"
        "<li>The default build has no server of its own that receives what you say or type.</li>\n"
        + keep +
        "<li>Your settings and the age-check result stay in your browser until you clear them (see below).</li>\n"
        "<li>GitHub, Google, jsDelivr and your browser's speech service keep their own logs under their own "
        "policies. This page does not know how long they keep them.</li>\n"
        "</ul>\n"
        "<h2>Clearing stored settings</h2>\n"
        "<p>Clear the site data for signify5.github.io in your browser settings, or delete the three keys above "
        "(<code>signify.speed</code>, <code>signify-style</code> and <code>signify.access</code>) in the browser's "
        "developer tools. The site has no button for this. Without them, the page uses its default settings and asks "
        "your age again.</p>\n"
        "<h2>Cookies, analytics and ads</h2>\n"
        "<ul>\n"
        + cookies +
        "<li>The outside services above may set their own cookies or keep their own logs. This page cannot see "
        "those.</li>\n"
        "</ul>\n"
        "<h2 id=\"children\">Age and children</h2>\n"
        "<p>Signify is not available to anyone under 13. Before the app opens, the page asks each visitor to enter "
        "their age. A visitor who enters under 13 is blocked: the app does not open and the page says it is not "
        "available. That block is kept in your browser under <code>signify.access</code>, so the page does not ask "
        "again until that item is cleared (see below). A visitor who enters 13 or over passes, and only the pass "
        "result is kept under the same key. The age itself is not saved and is not sent anywhere.</p>\n"
        "<p>The age is typed by the visitor and is not checked, so the check cannot confirm anyone's age. It is a limit on "
        "what the website opens for, not proof of age. The desktop app has no age check.</p>\n"
        "<p>The site's own code does not save or send personal information. It does not ask for a name, an email address "
        "or other personal details. The age is used only to decide whether the app opens. The microphone button sends voice to the browser's speech recognition, as described "
        "above. A parent or guardian who is concerned about the microphone can leave the microphone button alone.</p>\n"
        "<h2>Changes</h2>\n"
        f"<p>This page was last updated on {POLICY_UPDATED}. It changes when the site's code changes.</p>\n"
        "<h2>Contact</h2>\n"
        f"<p>For questions about this page or the site, email Vedant Daga at <a href=\"{CONTACT_URL}\">{CONTACT_EMAIL}</a>, "
        f"or open an issue at <a href=\"{ISSUES_URL}\">{ISSUES_URL}</a>.</p>\n")
    return _legal_page("Privacy", "How the Signify website handles your data.", body,
                       "<a href=\"terms.html\">Terms of use</a>")


def terms_page() -> str:
    body = (
        "<h2>Code</h2>\n"
        "<p>Copyright 2026 Vedant Daga and the Signify contributors. All rights reserved. No one may use, copy, modify "
        "or distribute the code without permission from the copyright holders. See "
        "<a href=\"https://github.com/Signify5/Sign-app/blob/main/LICENSE\">LICENSE</a>. Copies that were released under "
        "the GNU General Public License version 3 before this notice keep that license for those copies.</p>\n"
        "<h2>Who may use Signify</h2>\n"
        "<p>Signify is not available to anyone under 13. The page asks each visitor's age before the app opens. The "
        "visitor types the age, and it is not checked, so this limit depends on the answer given. The privacy page explains "
        "what is kept in the browser for this check. The desktop app has no age check.</p>\n"
        "<h2>Sign data</h2>\n"
        "<p>The signs are motion data tracked from WLASL and ASL Signbank sign videos. The 3D hands are MakeHuman "
        "models (CC0).</p>\n"
        "<ul>\n"
        "<li>Sign data is for non-commercial, academic use only.</li>\n"
        "<li>If you use or share sign data, credit its sources and follow their licenses: WLASL (Li et al., "
        "\"Word-level Deep Sign Language Recognition from Video\", WACV 2020, <a href=\"https://github.com/dxli94/WLASL\">"
        "github.com/dxli94/WLASL</a>), ASL Signbank (CC BY-NC-SA 4.0, <a href=\"https://aslsignbank.com\">"
        "aslsignbank.com</a>), and MakeHuman (CC0).</li>\n"
        "<li>The project's license notes are in the README section "
        "<a href=\"https://github.com/Signify5/Sign-app#licenses-and-data-read-before-sharing\">Licenses and data</a>.</li>\n"
        "</ul>\n"
        "<h2>Not a replacement for an interpreter</h2>\n"
        "<p>Signify is not a replacement for a human ASL interpreter. The signs are machine-tracked and have not "
        "been checked by a signer. The translations are made by a rule-based program and have not been checked by a "
        "Deaf signer. Use a qualified human interpreter when accuracy matters.</p>\n"
        "<h2>Translations can be wrong</h2>\n"
        "<ul>\n"
        "<li>The word-order rules handle simple sentences. More complex ASL grammar is not supported.</li>\n"
        "<li>Words without a sign are spelled letter by letter.</li>\n"
        "<li>Speech recognition can mishear words, especially with background noise, strong accents or fast speech.</li>\n"
        "<li>The signer is a 3D model. Its face and body movements are generated by rules and may not show ASL "
        "grammar the way a Deaf signer would.</li>\n"
        "</ul>\n"
        "<h2>No warranty</h2>\n"
        "<p>The website and its code are provided \"as is\", without warranty of any kind, to the extent the law "
        "allows. You use the site at your own risk.</p>\n"
        "<h2>Links to other sites</h2>\n"
        "<p>The credit links go to other websites with their own terms. Signify does not control them.</p>\n"
        "<h2>Changes</h2>\n"
        f"<p>This page was last updated on {POLICY_UPDATED}.</p>\n"
        "<h2>Contact</h2>\n"
        f"<p>For questions or permission requests, email Vedant Daga at <a href=\"{CONTACT_URL}\">{CONTACT_EMAIL}</a>, "
        f"or open an issue at <a href=\"{ISSUES_URL}\">{ISSUES_URL}</a>.</p>\n")
    return _legal_page("Terms of use", "Terms for using the Signify website and its sign data.", body,
                       "<a href=\"privacy.html\">Privacy</a>")


def write_web_extras(web: Path, staging: bool = False) -> List[Path]:
    web.mkdir(parents=True, exist_ok=True)
    og_src = SITE_TEMPLATE.parent / "og.png"
    if not og_src.exists():
        raise FileNotFoundError(f"missing required asset: {og_src}")
    og_dst = web / "og.png"
    shutil.copy2(og_src, og_dst)

    if staging:
        # The staging copy has no sitemap and no 404 page: GitHub Pages serves the production 404 page for
        # unknown paths, and the sitemap would list production URLs. The legal pages carry noindex and the label.
        privacy = web / "privacy.html"
        privacy.write_text(with_csp(staging_html(privacy_page(""))), encoding="utf-8")
        terms = web / "terms.html"
        terms.write_text(with_csp(staging_html(terms_page())), encoding="utf-8")
        return [og_dst, privacy, terms]

    sitemap = web / "sitemap.xml"
    sitemap.write_text(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n"
        f"  <url><loc>{SITE_URL}</loc></url>\n"
        f"  <url><loc>{SITE_URL}privacy.html</loc></url>\n"
        f"  <url><loc>{SITE_URL}terms.html</loc></url>\n"
        "</urlset>\n",
        encoding="utf-8",
    )

    page_404 = web / "404.html"
    page_404.write_text(with_csp(
        "<!doctype html>\n"
        "<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        "<title>Page not found - Signify</title>\n"
        "<style>\n"
        ":root{--bg:#F5F7F8;--ink:#14202B;--accent:#2F5BD3}\n"
        "body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,\"Segoe UI\",sans-serif}\n"
        "main{max-width:680px;margin:10vh auto 0;padding:0 16px}\n"
        "a{color:var(--accent)}\n"
        "</style></head><body><main>\n"
        "<h1>Page not found</h1>\n"
        "<p>The page you requested is not in this project path.</p>\n"
        "<p><a href=\"/Sign-app/\">Back to Signify</a></p>\n"
        "</main></body></html>\n"),
        encoding="utf-8",
    )

    privacy = web / "privacy.html"
    privacy.write_text(with_csp(privacy_page(gloss_api_url(), telemetry_url())), encoding="utf-8")
    terms = web / "terms.html"
    terms.write_text(with_csp(terms_page()), encoding="utf-8")
    return [og_dst, sitemap, page_404, privacy, terms]


def write_pages(lib: dict, rig: Rig, out: Path, web: Optional[Path] = None, staging: bool = False) -> List[Path]:
    if staging and not web:
        raise ValueError("a staging build needs a web folder")
    # A staging build writes only the website: no standalone library.html.
    pages = [] if staging else [write_library(lib, out, rig)]
    if web:
        pages.append(write_library(lib, web / "index.html", rig, title="Signify", template=SITE_TEMPLATE, split=True,
                                   staging=staging, telemetry=telemetry_url()))
        pages.extend(write_web_extras(web, staging))
    return pages


def preset_match(phrase: str, vocab: set) -> Tuple[List[str], List[str]]:
    """Greedy longest match of up to 4 words, as in the sign list. Returns (glosses used, words with no sign)."""
    words = phrase.split()
    used, missing, i = [], [], 0
    while i < len(words):
        for n in range(min(4, len(words) - i), 0, -1):
            if " ".join(words[i:i + n]) in vocab:
                used.append(" ".join(words[i:i + n]))
                i += n
                break
        else:
            missing.append(words[i])
            i += 1
    return used, missing


def check_presets(glosses: Sequence[str]) -> None:
    vocab = set(glosses)
    for phrase in PRESETS:
        for word in preset_match(phrase, vocab)[1]:
            if word not in SPELLED:
                raise SystemExit(f"preset {phrase!r}: no sign for {word!r}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Bake every sign and the alphabet into one 3D player page")
    ap.add_argument("-o", "--out", type=Path, default=Path("exports") / "library.html")
    ap.add_argument("--limit", type=int, help="only the first N glosses (for a quick test build)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    ap.add_argument("--web", type=Path, help="also write the website (index.html) into this folder")
    ap.add_argument("--keep-failed", action="store_true", help="also sign glosses that fail a serious sign check")
    ap.add_argument("--from-pack", action="store_true",
                    help=f"build from the signs kept in git ({PACK_PATH.name}) even when clips/ exists")
    ap.add_argument("--staging", action="store_true",
                    help="build the staging copy of the website (needs --web): noindex, a STAGING label, "
                         "no sitemap, no translator service")
    args = ap.parse_args(argv)
    if args.staging and not args.web:
        ap.error("--staging needs --web")
    if args.staging and gloss_api_url():
        print("staging build: GLOSS_API is ignored, the staging copy calls no translator service")

    rig = Rig.load()
    try:
        index = None if args.from_pack else ClipIndex.load()
    except ClipIndexError:
        index = None
    if index is None:
        lib = load_pack()
        print(f"using the {len(lib['signs'])} signs in {PACK_PATH.name}")
        for page in write_pages(lib, rig, args.out, args.web, args.staging):
            print(f"wrote {page} ({page.stat().st_size // 1024} KB)")
        if args.open and not args.staging:
            webbrowser.open(args.out.resolve().as_uri())
        return
    glosses = vocabulary(index, args.keep_failed)
    if not args.keep_failed:
        failed = failed_glosses(index)
        print(f"left out {len(failed)} signs that failed a sign check (spelled instead):", " ".join(failed))
    check_presets(glosses)
    if args.limit:
        glosses = glosses[:args.limit]
    lib = pack_library(rig, index, glosses,
                       progress=lambda i, n: print(f"\r{i + 1}/{n}", end="", flush=True) if i % 50 == 0 else None)
    print(f"\r{len(lib['signs'])} of {len(glosses)} signs packed, {len(lib['alias'])} more words play them")
    for note in resolve_aliases(lib["signs"])[1]:
        print("alias left out:", note)
    if not args.limit:
        pack = save_pack(lib)
        print(f"saved {pack} ({pack.stat().st_size // 1024} KB) -- commit it so others skip the download")
    pages = write_pages(lib, rig, args.out, args.web, args.staging)
    for page in pages:
        print(f"wrote {page} ({page.stat().st_size // 1024} KB)")
    if args.open:
        webbrowser.open(pages[0].resolve().as_uri())


if __name__ == "__main__":
    main()
