#!/usr/bin/env python3
"""Health and sanity check for the live Signify site.

Fetches the page, privacy.html, terms.html and every data file that index.html
references (the sign pack in its parts, such as signs-core.bin and signs.bin,
and body.bin), checks the HTTP status and the content, and checks that each data
file matches the size and SHA-1 that index.html expects. A file that index.html
references and the server does not have fails. The live site may still have the
older two-file layout (signs.bin and body.bin only); that is accepted, because
signs.bin and body.bin are required and signs-core.bin is only checked when the
page references it. Each request is retried before a check fails. Standard
library only, so it runs on the CI Python with no installs.

Exit code 0 when every check passes, 1 when any check fails.

Usage:
  python .github/scripts/site_check.py
  python .github/scripts/site_check.py --base http://localhost:8000/
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

DEFAULT_BASE = "https://signify5.github.io/Sign-app/"
USER_AGENT = "signify-site-check/1.0 (+https://github.com/Signify5/Sign-app)"
ATTEMPTS = 3
BACKOFF_S = (5, 15)  # wait before attempt 2 and before attempt 3
TIMEOUT_S = 30
MIN_INDEX_BYTES = 100_000
MIN_BLOB_BYTES = 1_000
PLACEHOLDER_RE = re.compile(r"/\*[A-Z][A-Z_]{2,}\*/")
# split_blob() and split_pack() in gloss_to_asl/library.py write url and size next to each other, in this order.
BLOB_REF_RE = re.compile(r'"url":"([A-Za-z0-9_-]+\.bin)\?v=([0-9a-f]{8})","size":(\d+)')
# Data files the page must reference in any layout. signs-core.bin is checked whenever the page references it.
REQUIRED_BLOBS = ("signs.bin", "body.bin")


@dataclass
class Result:
    name: str
    ok: bool
    detail: str
    seconds: float


@dataclass
class BlobRef:
    name: str
    sha8: str
    size: int


def get(url: str) -> Tuple[Optional[int], Dict[str, str], bytes, str]:
    """Return (status, headers, body, error). Retries on any failure."""
    status: Optional[int] = None
    headers: Dict[str, str] = {}
    body = b""
    error = ""
    for attempt in range(1, ATTEMPTS + 1):
        req = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "identity",  # compare raw bytes with the sizes in index.html
            "Cache-Control": "no-cache",
        })
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                status = resp.status
                headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read()
                error = ""
        except urllib.error.HTTPError as exc:
            status, body, error = exc.code, b"", f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError) as exc:
            status, body, error = None, b"", f"{type(exc).__name__}: {exc}"
        if status == 200 and not error:
            return status, headers, body, ""
        if attempt < ATTEMPTS:
            time.sleep(BACKOFF_S[attempt - 1])
    return status, headers, body, error or f"HTTP {status}"


def cache_bust(url: str, stamp: str) -> str:
    return f"{url}{'&' if '?' in url else '?'}health={stamp}"


def check_html(base: str, path: str, marker: str, stamp: str) -> Result:
    started = time.monotonic()
    status, headers, body, error = get(cache_bust(base + path, stamp))
    elapsed = time.monotonic() - started
    if error:
        return Result(path, False, f"request failed after {ATTEMPTS} attempts: {error}", elapsed)
    text = body.decode("utf-8", errors="replace")
    problems = []
    if "text/html" not in headers.get("content-type", ""):
        problems.append(f"content-type is {headers.get('content-type', 'missing')!r}")
    if marker not in text:
        problems.append(f"missing {marker!r}")
    leftover = PLACEHOLDER_RE.findall(text)
    if leftover:
        problems.append(f"template placeholders left in page: {sorted(set(leftover))[:5]}")
    detail = f"200, {len(body)} bytes"
    if problems:
        return Result(path, False, "; ".join(problems), elapsed)
    return Result(path, True, detail, elapsed)


def check_index(base: str, stamp: str) -> Tuple[Result, Dict[str, BlobRef]]:
    started = time.monotonic()
    status, headers, body, error = get(cache_bust(base, stamp))
    elapsed = time.monotonic() - started
    refs: Dict[str, BlobRef] = {}
    if error:
        return Result("index.html", False, f"request failed after {ATTEMPTS} attempts: {error}", elapsed), refs
    text = body.decode("utf-8", errors="replace")
    problems = []
    if "text/html" not in headers.get("content-type", ""):
        problems.append(f"content-type is {headers.get('content-type', 'missing')!r}")
    if len(body) < MIN_INDEX_BYTES:
        problems.append(f"only {len(body)} bytes (expected at least {MIN_INDEX_BYTES})")
    if "<title>Signify" not in text:
        problems.append("missing <title>Signify")
    leftover = PLACEHOLDER_RE.findall(text)
    if leftover:
        problems.append(f"template placeholders left in page: {sorted(set(leftover))[:5]}")
    for name, sha8, size in BLOB_REF_RE.findall(text):
        refs[name] = BlobRef(name, sha8, int(size))
    for name in REQUIRED_BLOBS:
        if name not in refs:
            problems.append(f"no {name} reference with size and hash")
    if problems:
        return Result("index.html", False, "; ".join(problems), elapsed), refs
    return Result("index.html", True, f"200, {len(body)} bytes, {len(refs)} data references", elapsed), refs


def check_blob(base: str, name: str, ref: Optional[BlobRef], stamp: str) -> Result:
    if ref is None:
        return Result(name, False, "index.html does not reference this file, so the expected size and hash are unknown", 0.0)
    started = time.monotonic()
    url = cache_bust(f"{base}{ref.name}?v={ref.sha8}", stamp)
    status, headers, body, error = get(url)
    elapsed = time.monotonic() - started
    if error:
        return Result(ref.name, False, f"request failed after {ATTEMPTS} attempts: {error}", elapsed)
    problems = []
    if len(body) != ref.size:
        problems.append(f"{len(body)} bytes, index.html expects {ref.size}")
    if len(body) < MIN_BLOB_BYTES:
        problems.append(f"only {len(body)} bytes")
    if body[:1] == b"<":
        problems.append("body looks like HTML, not data")
    sha8 = hashlib.sha1(body).hexdigest()[:8]
    if sha8 != ref.sha8:
        problems.append(f"sha1 starts {sha8}, index.html expects {ref.sha8}")
    if problems:
        return Result(ref.name, False, "; ".join(problems), elapsed)
    return Result(ref.name, True, f"200, {len(body)} bytes, sha1 {sha8} matches index.html", elapsed)


def write_summary(results: list) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = ["| Check | Result | Detail | Seconds |", "| --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {r.name} | {'PASS' if r.ok else 'FAIL'} | {r.detail} | {r.seconds:.2f} |")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Check the live Signify site")
    ap.add_argument("--base", default=DEFAULT_BASE, help="site root URL (default: %(default)s)")
    args = ap.parse_args(argv)
    base = args.base if args.base.endswith("/") else args.base + "/"
    stamp = str(int(time.time()))

    index_result, refs = check_index(base, stamp)
    results = [index_result]
    results.append(check_html(base, "privacy.html", "<h1>Privacy</h1>", stamp))
    results.append(check_html(base, "terms.html", "<h1>Terms of use</h1>", stamp))
    # Every data file index.html references (signs-core.bin and signs.bin in the split layout, body.bin), then
    # any required file that index.html does not reference, which fails.
    for name in list(refs) + [n for n in REQUIRED_BLOBS if n not in refs]:
        if index_result.ok or name in refs:
            results.append(check_blob(base, name, refs.get(name), stamp))
        else:
            results.append(Result(name, False, "not checked: index.html could not be read", 0.0))

    print(f"Site check for {base}")
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL'}  {r.name:<12} {r.seconds:6.2f}s  {r.detail}")
    failed = [r for r in results if not r.ok]
    print(f"{len(results) - len(failed)} of {len(results)} checks passed")
    write_summary(results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
