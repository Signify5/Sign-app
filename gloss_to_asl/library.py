from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import webbrowser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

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
    return out


def write_library(lib: dict, out: Path, rig: Rig, title: str = "ASL signs and alphabet",
                  template: Path = TEMPLATE_PATH, nav: str = "", split: bool = False) -> Path:
    gloss_api = os.environ.get("GLOSS_API", "").rstrip("/")
    caution = ("Sentences you say or type are sent to the translator service to help improve the translator. "
               "Browser speech recognition may send microphone audio to your browser vendor."
               if gloss_api else
               "This site does not save the sentences you say or type. Browser speech recognition may send "
               "microphone audio to your browser vendor.")
    body = body_json()
    if split:
        lib = split_blob(lib, Path(out).parent, "signs.bin")
        if body != "null":
            body = json.dumps(split_blob(json.loads(body), Path(out).parent, "body.bin"), separators=(",", ":"))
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
                .replace("/*LIBRARY*/", json.dumps(lib, separators=(",", ":"))))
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


def write_web_extras(web: Path) -> List[Path]:
    web.mkdir(parents=True, exist_ok=True)
    og_src = SITE_TEMPLATE.parent / "og.png"
    if not og_src.exists():
        raise FileNotFoundError(f"missing required asset: {og_src}")
    og_dst = web / "og.png"
    shutil.copy2(og_src, og_dst)

    sitemap = web / "sitemap.xml"
    sitemap.write_text(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n"
        f"  <url><loc>{SITE_URL}</loc></url>\n"
        "</urlset>\n",
        encoding="utf-8",
    )

    page_404 = web / "404.html"
    page_404.write_text(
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
        "</main></body></html>\n",
        encoding="utf-8",
    )
    return [og_dst, sitemap, page_404]


def write_pages(lib: dict, rig: Rig, out: Path, web: Optional[Path] = None) -> List[Path]:
    pages = [write_library(lib, out, rig)]
    if web:
        pages.append(write_library(lib, web / "index.html", rig, title="Signify", template=SITE_TEMPLATE, split=True))
        pages.extend(write_web_extras(web))
    return pages


def check_presets(glosses: Sequence[str]) -> None:
    vocab = set(glosses)
    for phrase in PRESETS:
        words = phrase.split()
        i = 0
        while i < len(words):
            for n in range(min(4, len(words) - i), 0, -1):
                if " ".join(words[i:i + n]) in vocab:
                    i += n
                    break
            else:
                if words[i] not in SPELLED:
                    raise SystemExit(f"preset {phrase!r}: no sign for {words[i]!r}")
                i += 1


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Bake every sign and the alphabet into one 3D player page")
    ap.add_argument("-o", "--out", type=Path, default=Path("exports") / "library.html")
    ap.add_argument("--limit", type=int, help="only the first N glosses (for a quick test build)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    ap.add_argument("--web", type=Path, help="also write the website (index.html) into this folder")
    ap.add_argument("--keep-failed", action="store_true", help="also sign glosses that fail a serious sign check")
    ap.add_argument("--from-pack", action="store_true",
                    help=f"build from the signs kept in git ({PACK_PATH.name}) even when clips/ exists")
    args = ap.parse_args(argv)

    rig = Rig.load()
    try:
        index = None if args.from_pack else ClipIndex.load()
    except ClipIndexError:
        index = None
    if index is None:
        lib = load_pack()
        print(f"using the {len(lib['signs'])} signs in {PACK_PATH.name}")
        for page in write_pages(lib, rig, args.out, args.web):
            print(f"wrote {page} ({page.stat().st_size // 1024} KB)")
        if args.open:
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
    pages = write_pages(lib, rig, args.out, args.web)
    for page in pages:
        print(f"wrote {page} ({page.stat().st_size // 1024} KB)")
    if args.open:
        webbrowser.open(pages[0].resolve().as_uri())


if __name__ == "__main__":
    main()
