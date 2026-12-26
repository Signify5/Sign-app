"""Match glosses741 against Internet Archive collection asl-dictionary; optional MP4 download."""
from __future__ import annotations

import argparse
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLOSSES_PATH = HERE / "glosses741.json"
MATCHES_PATH = HERE / "ia_matches.json"
VIDEO_DIR = HERE / "../../../../datasets/ia_asl/videos"
COLLECTION = "asl-dictionary"
SEARCH_URL = "https://archive.org/advancedsearch.php"
META_URL = "https://archive.org/metadata/{identifier}"
DOWNLOAD_URL = "https://archive.org/download/{identifier}/{filename}"
UA = "dataset-fetcher"
# IA advancedsearch caps the result window near 10k; shard below that and pull each shard in one call.
ROWS = 10000
WORKERS = 4
RETRIES = 3
SPLIT_RE = re.compile(r"[,/;]")


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())


def match_title(title: str, gloss_set: set[str]) -> str | None:
    """Return the single matching gloss, or None if zero or more than one."""
    hits = set()
    for part in SPLIT_RE.split(title):
        key = normalize(part)
        if key in gloss_set:
            hits.add(key)
    if len(hits) == 1:
        return next(iter(hits))
    return None


def self_test() -> None:
    glosses = {
        "again",
        "smart",
        "dog",
        "cat",
        "cochlear implant",
        "fall in love",
    }
    assert match_title("again", glosses) == "again"
    assert match_title("AGAIN", glosses) == "again"
    assert match_title("smart,astute,intelligent", glosses) == "smart"
    assert match_title("smart/astute", glosses) == "smart"
    assert match_title("dog;cat", glosses) is None
    assert match_title("cochlear_implant", glosses) == "cochlear implant"
    assert match_title("fall-in-love", glosses) == "fall in love"
    assert match_title("boogeyman", glosses) is None
    assert match_title("dog", {"dog"}) == "dog"


def http_json(url: str, retries: int = RETRIES) -> dict:
    ctx = ssl.create_default_context()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, context=ctx, timeout=120) as resp:
                return json.load(resp)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last_err}")


def list_collection_items() -> list[dict]:
    # advancedsearch refuses past ~10k hits (HTTP 507), so shard by identifier prefix.
    total = http_json(
        SEARCH_URL
        + "?"
        + urllib.parse.urlencode(
            [
                ("q", f"collection:{COLLECTION}"),
                ("fl[]", "identifier"),
                ("rows", "0"),
                ("output", "json"),
            ]
        )
    )["response"]["numFound"]
    print(f"collection {COLLECTION}: numFound={total}", flush=True)

    seen: set[str] = set()
    items: list[dict] = []
    prefixes = [str(d) for d in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    for prefix in prefixes:
        params = [
            ("q", f"collection:{COLLECTION} AND identifier:{prefix}*"),
            ("fl[]", "identifier"),
            ("fl[]", "title"),
            ("fl[]", "subject"),
            ("fl[]", "rights"),
            ("rows", str(ROWS)),
            ("page", "1"),
            ("output", "json"),
        ]
        data = http_json(SEARCH_URL + "?" + urllib.parse.urlencode(params))
        resp = data["response"]
        shard_total = resp["numFound"]
        if shard_total == 0:
            continue
        docs = resp.get("docs") or []
        if shard_total > len(docs):
            raise RuntimeError(
                f"prefix {prefix}: numFound={shard_total} but only got {len(docs)} docs"
            )
        added = 0
        for doc in docs:
            ident = doc["identifier"]
            if ident in seen:
                continue
            seen.add(ident)
            items.append(doc)
            added += 1
        print(
            f"  prefix {prefix}: +{added} (shard {shard_total}, listed {len(items)})",
            flush=True,
        )
    if len(items) != total:
        print(
            f"warning: listed {len(items)} != numFound {total}",
            flush=True,
        )
    return items


def pick_mp4(meta: dict) -> tuple[str, int] | None:
    """Prefer original MPEG4 over .ia.mp4 derivatives."""
    candidates = []
    for f in meta.get("files") or []:
        name = f.get("name") or ""
        if not name.lower().endswith(".mp4"):
            continue
        try:
            size = int(f.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        fmt = (f.get("format") or "").lower()
        # Prefer non-IA-derivative originals.
        score = 0
        if name.lower().endswith(".ia.mp4") or "ia" in fmt.split():
            score -= 10
        if fmt == "mpeg4" or fmt == "h.264":
            score += 2
        candidates.append((score, size, name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    _score, size, name = candidates[0]
    return name, size


def resolve_mp4(identifier: str) -> tuple[str, int] | None:
    meta = http_json(META_URL.format(identifier=urllib.parse.quote(identifier)))
    return pick_mp4(meta)


def build_matches(items: list[dict], gloss_set: set[str]) -> list[dict]:
    matches: list[dict] = []
    skipped_multi = 0
    skipped_rights = 0
    for doc in items:
        rights = doc.get("rights")
        if isinstance(rights, list):
            rights = rights[0] if rights else None
        if rights != "Public Domain":
            skipped_rights += 1
            continue
        title = doc.get("title") or ""
        if isinstance(title, list):
            title = title[0] if title else ""
        gloss = match_title(str(title), gloss_set)
        if gloss is None:
            # Distinguish multi-match from no-match for logging only.
            hits = {
                normalize(p)
                for p in SPLIT_RE.split(str(title))
                if normalize(p) in gloss_set
            }
            if len(hits) > 1:
                skipped_multi += 1
            continue
        subject = doc.get("subject")
        matches.append(
            {
                "identifier": doc["identifier"],
                "title": title,
                "subject": subject,
                "rights": rights,
                "gloss": gloss,
            }
        )
    print(
        f"rights filter skipped={skipped_rights}; multi-gloss skipped={skipped_multi}",
        flush=True,
    )
    return matches


def attach_mp4_sizes(matches: list[dict]) -> list[dict]:
    out: list[dict] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(resolve_mp4, m["identifier"]): m for m in matches}
        done = 0
        for fut in as_completed(futs):
            m = dict(futs[fut])
            done += 1
            try:
                picked = fut.result()
            except Exception as exc:
                print(f"  metadata fail {m['identifier']}: {exc}", flush=True)
                picked = None
            if not picked:
                print(f"  no mp4 for {m['identifier']}", flush=True)
                continue
            name, size = picked
            m["mp4"] = name
            m["bytes"] = size
            out.append(m)
            if done % 50 == 0 or done == len(matches):
                print(f"  metadata {done}/{len(matches)}", flush=True)
    out.sort(key=lambda r: (r["gloss"], r["identifier"]))
    return out


def download_one(row: dict, dest_dir: Path) -> tuple[str, str]:
    identifier = row["identifier"]
    filename = row["mp4"]
    expected = int(row["bytes"])
    dest = dest_dir / f"{identifier}.mp4"
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == expected:
        return identifier, "exists"
    url = DOWNLOAD_URL.format(
        identifier=urllib.parse.quote(identifier),
        filename=urllib.parse.quote(filename),
    )
    ctx = ssl.create_default_context()
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": UA}
            if existing and existing < expected:
                headers["Range"] = f"bytes={existing}-"
            elif existing >= expected:
                part.unlink(missing_ok=True)
                existing = 0
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=300) as resp:
                mode = "ab" if resp.status == 206 else "wb"
                if resp.status == 200 and existing:
                    # Server ignored Range; restart.
                    mode = "wb"
                    existing = 0
                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        fh.write(chunk)
            size = part.stat().st_size
            if size != expected:
                raise IOError(f"size mismatch got={size} expected={expected}")
            part.replace(dest)
            return identifier, "ok"
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    if part.exists() and part.stat().st_size == 0:
        part.unlink(missing_ok=True)
    return identifier, f"fail:{last_err}"


def download_all(matches: list[dict]) -> None:
    dest_dir = VIDEO_DIR.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    ok = fail = exists = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(download_one, row, dest_dir) for row in matches]
        for i, fut in enumerate(as_completed(futs), 1):
            ident, status = fut.result()
            if status == "ok":
                ok += 1
            elif status == "exists":
                exists += 1
            else:
                fail += 1
                print(f"  download {ident}: {status}", flush=True)
            if i % 25 == 0 or i == len(futs):
                print(
                    f"  download progress {i}/{len(futs)} ok={ok} exists={exists} fail={fail}",
                    flush=True,
                )
    print(f"download done: ok={ok} exists={exists} fail={fail}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--download",
        action="store_true",
        help="download matched MP4s into datasets/ia_asl/videos/",
    )
    ap.add_argument(
        "--skip-metadata",
        action="store_true",
        help="write matches without resolving MP4 sizes (no byte totals)",
    )
    args = ap.parse_args()

    self_test()
    glosses = json.loads(GLOSSES_PATH.read_text(encoding="utf-8"))
    gloss_set = {normalize(g) for g in glosses}
    print(f"glosses: {len(gloss_set)}", flush=True)

    items = list_collection_items()
    matches = build_matches(items, gloss_set)
    print(f"title matches: {len(matches)}", flush=True)

    if args.skip_metadata:
        MATCHES_PATH.write_text(json.dumps(matches, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {MATCHES_PATH.name} ({len(matches)} rows; sizes skipped)", flush=True)
        return 0

    print("resolving MP4 metadata...", flush=True)
    matches = attach_mp4_sizes(matches)
    MATCHES_PATH.write_text(json.dumps(matches, indent=2) + "\n", encoding="utf-8")
    total_bytes = sum(int(m["bytes"]) for m in matches)
    by_gloss = len({m["gloss"] for m in matches})
    print(
        f"wrote {MATCHES_PATH.name}: items={len(matches)} glosses={by_gloss} "
        f"bytes={total_bytes} ({total_bytes / (1024 ** 3):.3f} GiB)",
        flush=True,
    )

    if args.download:
        download_all(matches)
    else:
        print("skipping download (pass --download to fetch MP4s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
