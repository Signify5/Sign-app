"""Enumerate local sign-language videos and write signer-disjoint manifests.

Outputs (under this directory):
  lexical_manifest.json  -- lexical gloss clips with train/val/test
  letters_manifest.json  -- single-letter fingerspell classes (separate)
  split_report.md        -- human-readable counts and coverage flags
  split_report.json      -- same numbers as JSON

Does not copy or commit videos. Deterministic split with a fixed seed.

Source adapters
---------------
Each dataset is a small adapter that yields clip records. Minimum fields:

  {
    "path": <repo-relative video path str>,
    "gloss": <str>,
    "signer_id": <str|None>,   # source-prefixed when known, e.g. "wlasl:12"
    "source": <str>,           # adapter name key
  }

Adapters may add extra keys (clip_id, motion_path, ...). Register new ones in
SOURCE_ADAPTERS. Video files are accepted only when magic-byte checks pass
(MP4 ftyp or EBML/WebM/MKV); HTML error pages named .mp4 are counted as
invalid_video_files and excluded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

WLASL_JSON = ROOT / "datasets" / "wlasl" / "WLASL_v0.3.json"
WLASL_DIR = ROOT / "datasets" / "wlasl"
SIGNBANK_DIR = ROOT / "datasets" / "signbank_videos"
CLIPS_INDEX = ROOT / "clips" / "index.json"
EXPANSION_MANIFEST = ROOT / "datasets" / "expansion" / "new_words_manifest.csv"
HF_ASL_DIR = ROOT / "datasets" / "hf_asl"
HF_ASL_CSV_NAME = "Aslense Dataset.csv"
HF_ASL_HASH_CACHE = OUT_DIR / "hf_asl_hash_cache.json"
HF_ASL_DEDUPE_REPORT = OUT_DIR / "hf_asl_dedupe_report.json"
# MS-ASL annotations live under datasets/extra/ms_asl/; trimmed clips optional.
MS_ASL_ROOT = ROOT / "datasets" / "extra" / "ms_asl"
MS_ASL_ANN = MS_ASL_ROOT / "MS-ASL"
MS_ASL_CLIPS = MS_ASL_ROOT / "clips"

# ISO BMFF / MP4: bytes 4..8 == b'ftyp'
# EBML (WebM/MKV): first 4 bytes == 0x1A45DFA3
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"

SEED = 42
# Signer fractions after a seeded shuffle of signer ids.
TEST_SIGNER_FRAC = 0.15
VAL_SIGNER_FRAC = 0.15
# Classes with fewer than this many lexical clips are flagged "too few".
MIN_CLIPS = 5

LETTER_GLOSSES = set("abcdefghijklmnopqrstuvwxyz")


# ---------------------------------------------------------------------------
# Video magic-byte gate
# ---------------------------------------------------------------------------

def is_real_video(path: Path) -> bool:
    """True if path looks like MP4 (ftyp) or WebM/MKV (EBML), not an HTML error page."""
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
    except OSError:
        return False
    if len(head) < 8:
        return False
    if head[4:8] == b"ftyp":
        return True
    if head[:4] == _EBML_MAGIC:
        return True
    return False


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _path_str(path: Path) -> str:
    """Repo-relative posix path when under ROOT, else absolute posix."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _prefix_signer(source: str, raw: Any) -> Optional[str]:
    """Make signer ids unique across sources. None stays None (train-only)."""
    if raw is None:
        return None
    return f"{source}:{raw}"


def _load_clips_index() -> Dict[str, dict]:
    """Map clip_id -> index row for motion/pose metadata."""
    if not CLIPS_INDEX.is_file():
        return {}
    data = json.loads(CLIPS_INDEX.read_text(encoding="utf-8"))
    return {c["clip_id"]: c for c in data.get("clips", [])}


def _pose_path(gloss: str, clip_id: str) -> Optional[str]:
    p = ROOT / "clips" / "pose" / gloss / f"{clip_id}.npy"
    return _rel(p) if p.is_file() else None


def _motion_path_from_index(row: Optional[dict]) -> Optional[str]:
    if not row:
        return None
    p = ROOT / "clips" / row["path"]
    return _rel(p) if p.is_file() else None


# ---------------------------------------------------------------------------
# Source adapters
# ---------------------------------------------------------------------------
# Each adapter returns (rows, invalid_video_files_count).
# rows are clip dicts with at least {path, gloss, signer_id, source}.
# Extra keys are kept for downstream (clip_id, motion_path, ...).

AdapterFn = Callable[..., Tuple[List[dict], int]]


def adapt_wlasl(clips_by_id: Dict[str, dict], **_kwargs: Any) -> Tuple[List[dict], int]:
    """WLASL local mp4s listed in WLASL_v0.3.json.

    Produces records with path/gloss/signer_id/source plus WLASL metadata.
    signer_id is source-prefixed ("wlasl:<int>") when present in the JSON.
    """
    if not WLASL_JSON.is_file():
        return [], 0
    data = json.loads(WLASL_JSON.read_text(encoding="utf-8"))
    rows: List[dict] = []
    invalid = 0
    for entry in data:
        gloss = entry["gloss"]
        for inst in entry["instances"]:
            video_id = str(inst["video_id"])
            video = WLASL_DIR / gloss / f"{video_id}.mp4"
            if not video.is_file():
                continue
            if not is_real_video(video):
                invalid += 1
                continue
            clip_id = f"wlasl-{video_id}"
            idx = clips_by_id.get(clip_id)
            raw_sid = inst.get("signer_id")
            path = _path_str(video)
            rows.append({
                "clip_id": clip_id,
                "path": path,
                "video_path": path,  # alias kept for older consumers
                "gloss": gloss,
                "source": "wlasl",
                "wlasl_source": inst.get("source"),
                "signer_id": _prefix_signer("wlasl", raw_sid),
                "wlasl_official_split": inst.get("split"),
                "motion_path": _motion_path_from_index(idx),
                "pose_path": _pose_path(gloss, clip_id),
            })
    return rows, invalid


def adapt_signbank(clips_by_id: Dict[str, dict], **_kwargs: Any) -> Tuple[List[dict], int]:
    """Signbank clips from clips/index.json whose mp4 exists.

    signer_id is always None (identity unknown) -> train-only after split.
    """
    gloss_by_cid: Dict[str, str] = {}
    if EXPANSION_MANIFEST.is_file():
        with EXPANSION_MANIFEST.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                gloss_by_cid[r["signbank_cve_id"]] = r["word"].lower()

    rows: List[dict] = []
    invalid = 0
    for clip_id, idx in clips_by_id.items():
        if not clip_id.startswith("signbank-"):
            continue
        cid = clip_id.split("-", 1)[1]
        video = SIGNBANK_DIR / f"{cid}.mp4"
        if not video.is_file():
            continue
        if not is_real_video(video):
            invalid += 1
            continue
        gloss = idx.get("gloss") or gloss_by_cid.get(cid)
        if not gloss:
            continue
        path = _path_str(video)
        rows.append({
            "clip_id": clip_id,
            "path": path,
            "video_path": path,
            "gloss": gloss,
            "source": "signbank",
            "wlasl_source": None,
            "signer_id": None,
            "wlasl_official_split": None,
            "motion_path": _motion_path_from_index(idx),
            "pose_path": _pose_path(gloss, clip_id),
        })
    return rows, invalid


def _ms_asl_youtube_id(url: str) -> Optional[str]:
    """Extract a YouTube video id from a watch URL when present."""
    if not url:
        return None
    u = url.strip()
    for key in ("v=", "youtu.be/", "youtube.com/embed/"):
        if key in u:
            part = u.split(key, 1)[1]
            return part.split("&", 1)[0].split("?", 1)[0].split("/", 1)[0] or None
    return None


def _ms_asl_clip_candidates(
    clips_dir: Path,
    *,
    yt_id: Optional[str],
    start: Any,
    end: Any,
    split: str,
    idx: int,
) -> List[Path]:
    """Possible on-disk names for one MS-ASL annotation (trimmed clip expected).

    Layout (any one match is enough):
      clips/<youtube_id>_<start>_<end>.mp4
      clips/<youtube_id>.mp4
      clips/<split>/<idx:05d>.mp4
      clips/<split>/<youtube_id>_<start>_<end>.mp4
    start/end are taken from the JSON start/end frame fields when present,
    else from start_time/end_time rounded to milliseconds.
    """
    out: List[Path] = []
    start_s = str(start).replace(".", "p")
    end_s = str(end).replace(".", "p")
    if yt_id:
        out.append(clips_dir / f"{yt_id}_{start_s}_{end_s}.mp4")
        out.append(clips_dir / f"{yt_id}.mp4")
        out.append(clips_dir / split / f"{yt_id}_{start_s}_{end_s}.mp4")
        out.append(clips_dir / split / f"{yt_id}.mp4")
    out.append(clips_dir / split / f"{idx:05d}.mp4")
    out.append(clips_dir / f"{split}_{idx:05d}.mp4")
    return out


def adapt_ms_asl(clips_by_id: Dict[str, dict], **_kwargs: Any) -> Tuple[List[dict], int]:
    """MS-ASL annotations under datasets/extra/ms_asl/MS-ASL/.

    Annotations alone are not enough: only rows whose trimmed clip exists under
    datasets/extra/ms_asl/clips/ and pass is_real_video() are yielded.
    signer_id is source-prefixed when present. Official JSON split is kept on
    the row (train/val/test) so assign_splits_per_source preserves it.
    """
    _ = clips_by_id
    ann_dir = MS_ASL_ANN if MS_ASL_ANN.is_dir() else (ROOT / "datasets" / "ms_asl")
    clips_dir = MS_ASL_CLIPS if MS_ASL_CLIPS.is_dir() else (ann_dir / "clips")
    if not ann_dir.is_dir() or not clips_dir.is_dir():
        return [], 0

    rows: List[dict] = []
    invalid = 0
    for split, fname in (
        ("train", "MSASL_train.json"),
        ("val", "MSASL_val.json"),
        ("test", "MSASL_test.json"),
    ):
        path = ann_dir / fname
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        for idx, inst in enumerate(data):
            if not isinstance(inst, dict):
                continue
            gloss_raw = inst.get("text") or inst.get("clean_text") or inst.get("org_text")
            if not gloss_raw:
                continue
            gloss = normalize_gloss(str(gloss_raw))
            yt_id = _ms_asl_youtube_id(str(inst.get("url") or ""))
            start = inst.get("start", inst.get("start_time"))
            end = inst.get("end", inst.get("end_time"))
            video: Optional[Path] = None
            for cand in _ms_asl_clip_candidates(
                clips_dir, yt_id=yt_id, start=start, end=end, split=split, idx=idx
            ):
                if cand.is_file():
                    video = cand
                    break
            if video is None:
                continue
            if not is_real_video(video):
                invalid += 1
                continue
            raw_sid = inst.get("signer_id")
            if raw_sid is None:
                raw_sid = inst.get("signer")
            clip_id = f"ms_asl-{split}-{idx:05d}"
            if yt_id:
                clip_id = f"ms_asl-{yt_id}-{start}-{end}"
            rel = _path_str(video)
            rows.append({
                "clip_id": clip_id,
                "path": rel,
                "video_path": rel,
                "gloss": gloss,
                "source": "ms_asl",
                "wlasl_source": None,
                "signer_id": _prefix_signer("ms_asl", raw_sid),
                "wlasl_official_split": None,
                "split": split,
                "motion_path": None,
                "pose_path": None,
                "ms_asl_url": inst.get("url"),
                "ms_asl_label": inst.get("label"),
            })
    return rows, invalid


def normalize_gloss(word: str) -> str:
    """Match WLASL/Signbank adapter gloss form: strip + lowercase.

    Speech->sign aliases in gloss_to_asl/aliases.py are NOT applied here; those
    adapters also do not rewrite glosses through SAME_SIGN / ALIASES.
    """
    return word.strip().lower()


def _find_hf_asl_csv(root: Path) -> Optional[Path]:
    direct = root / HF_ASL_CSV_NAME
    if direct.is_file():
        return direct
    # Tolerate slight filename variation.
    for p in sorted(root.glob("*.csv")):
        if "aslense" in p.name.lower() or "dataset" in p.name.lower():
            return p
    return None


def build_hf_asl_basename_index(
    root: Path,
) -> Tuple[Dict[str, Path], List[Dict[str, str]], int]:
    """Map lowercased basename -> path under part_*/.

    Returns (index, ambiguous_entries, file_count).
    Ambiguous: same basename (casefold) appears in more than one part folder;
    the first path in sorted part order is kept in the index.
    """
    buckets: Dict[str, List[Path]] = defaultdict(list)
    for part in sorted(p for p in root.glob("part_*") if p.is_dir()):
        for f in sorted(part.glob("*.mp4")):
            buckets[f.name.casefold()].append(f)
    index: Dict[str, Path] = {}
    ambiguous: List[Dict[str, str]] = []
    for key, paths in sorted(buckets.items()):
        index[key] = paths[0]
        if len(paths) > 1:
            ambiguous.append({
                "basename": paths[0].name,
                "paths": [_path_str(p) for p in paths],
            })
    return index, ambiguous, sum(len(v) for v in buckets.values())


def adapt_hf_asl(
    clips_by_id: Dict[str, dict],
    *,
    hf_asl_root: Optional[Path] = None,
    **_kwargs: Any,
) -> Tuple[List[dict], int]:
    """Hugging Face / Aslense ASL clips under datasets/hf_asl/.

    CSV columns: word, videos (bare filename like a_7.mp4).
    signer_id always None -> train-only after split (like Signbank).
    clip_id: hf-<part_dir>-<stem>, unique per resolved file.
    """
    _ = clips_by_id
    root = Path(hf_asl_root) if hf_asl_root is not None else HF_ASL_DIR
    if not root.is_dir():
        return [], 0
    csv_path = _find_hf_asl_csv(root)
    if csv_path is None:
        return [], 0

    basename_index, ambiguous, files_on_disk = build_hf_asl_basename_index(root)
    rows: List[dict] = []
    invalid = 0
    missing_rows: List[Dict[str, str]] = []
    seen_clip_ids: Set[str] = set()
    # One accepted row per clip_id (CSV may list the same file under one word).
    accepted_by_clip: Dict[str, dict] = {}

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            word = (raw.get("word") or "").strip()
            video_name = (raw.get("videos") or "").strip()
            if not word or not video_name:
                missing_rows.append({
                    "word": word,
                    "videos": video_name,
                    "reason": "empty_word_or_videos",
                })
                continue
            gloss = normalize_gloss(word)
            key = Path(video_name).name.casefold()
            video = basename_index.get(key)
            if video is None:
                missing_rows.append({
                    "word": word,
                    "videos": video_name,
                    "reason": "file_not_found",
                })
                continue
            if not is_real_video(video):
                invalid += 1
                continue
            part_name = video.parent.name  # e.g. part_1
            stem = video.stem
            clip_id = f"hf-{part_name}-{stem}"
            if clip_id in accepted_by_clip:
                # Duplicate CSV rows for the same resolved file: keep first gloss.
                continue
            path = _path_str(video)
            row = {
                "clip_id": clip_id,
                "path": path,
                "video_path": path,
                "gloss": gloss,
                "source": "hf_asl",
                "wlasl_source": None,
                "signer_id": None,
                "wlasl_official_split": None,
                "split": "train",
                "motion_path": None,
                "pose_path": None,
                "hf_part": part_name,
                "hf_basename": video.name,
            }
            accepted_by_clip[clip_id] = row
            seen_clip_ids.add(clip_id)

    rows = list(accepted_by_clip.values())
    # Stash adapter stats on a module-level side channel for the report writer.
    # main() reads and clears this after collect.
    adapt_hf_asl.last_stats = {  # type: ignore[attr-defined]
        "csv_path": _path_str(csv_path),
        "root": _path_str(root),
        "files_on_disk": files_on_disk,
        "csv_rows_resolved": len(rows),
        "invalid_video_files": invalid,
        "missing_or_unmatched_rows": len(missing_rows),
        "missing_sample": missing_rows[:20],
        "ambiguous_basenames": len(ambiguous),
        "ambiguous_sample": ambiguous[:20],
        "unique_clip_ids": len(seen_clip_ids),
    }
    return rows, invalid


adapt_hf_asl.last_stats = {}  # type: ignore[attr-defined]


# Active adapters run in this order. Stubs are registered but return empty.
# To add a source: implement adapt_<name>(clips_by_id, **kwargs) -> (rows, invalid)
# returning clip dicts with path/gloss/signer_id/source, then register it here.
SOURCE_ADAPTERS: Dict[str, AdapterFn] = {
    "wlasl": adapt_wlasl,
    "signbank": adapt_signbank,
    "ms_asl": adapt_ms_asl,
    "hf_asl": adapt_hf_asl,
}


def collect_from_adapters(
    clips_by_id: Dict[str, dict],
    enabled: Optional[Sequence[str]] = None,
    **adapter_kwargs: Any,
) -> Tuple[List[dict], Dict[str, int]]:
    """Run adapters; return (all_rows, invalid_counts_by_source)."""
    names = list(enabled) if enabled is not None else list(SOURCE_ADAPTERS)
    all_rows: List[dict] = []
    invalid_by_source: Dict[str, int] = {}
    for name in names:
        fn = SOURCE_ADAPTERS[name]
        rows, invalid = fn(clips_by_id, **adapter_kwargs)
        all_rows.extend(rows)
        invalid_by_source[name] = invalid
    return all_rows, invalid_by_source


# Backwards-compatible names used by older call sites / tests.
def enumerate_wlasl(clips_by_id: Dict[str, dict]) -> List[dict]:
    rows, _ = adapt_wlasl(clips_by_id)
    return rows


def enumerate_signbank(clips_by_id: Dict[str, dict]) -> List[dict]:
    rows, _ = adapt_signbank(clips_by_id)
    return rows


# ---------------------------------------------------------------------------
# Signer-disjoint split
# ---------------------------------------------------------------------------

def assign_signer_splits(
    signer_ids: Sequence[Any],
    seed: int,
    test_frac: float,
    val_frac: float,
) -> Dict[Any, str]:
    """Map each signer_id to train/val/test. Deterministic given seed.

    signer_ids are opaque (typically source-prefixed strings like "wlasl:12").
    """
    ids = sorted(set(signer_ids), key=lambda x: str(x))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = max(1, int(round(n * test_frac))) if n else 0
    n_val = max(1, int(round(n * val_frac))) if n else 0
    if n_test + n_val >= n and n > 2:
        # Leave at least one train signer when possible.
        overflow = n_test + n_val - (n - 1)
        # Prefer shrinking val first.
        shrink_val = min(overflow, n_val - 1) if n_val > 1 else 0
        n_val -= shrink_val
        overflow -= shrink_val
        if overflow > 0 and n_test > 1:
            n_test -= overflow
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test:n_test + n_val])
    out: Dict[Any, str] = {}
    for s in ids:
        if s in test_ids:
            out[s] = "test"
        elif s in val_ids:
            out[s] = "val"
        else:
            out[s] = "train"
    return out


def apply_splits(rows: Iterable[dict], signer_split: Dict[Any, str]) -> List[dict]:
    """Assign split. Unknown/null signer_id -> train only."""
    out: List[dict] = []
    for r in rows:
        row = dict(r)
        sid = row.get("signer_id")
        if sid is None:
            row["split"] = "train"
        else:
            row["split"] = signer_split[sid]
        out.append(row)
    return out


def assign_splits_per_source(
    rows: Sequence[dict],
    seed: int,
    test_frac: float,
    val_frac: float,
) -> Tuple[List[dict], Dict[Any, str]]:
    """Signer-disjoint split independently per source.

    Sources that already set split on every row keep those values.
    Other sources shuffle their own signer ids with the given seed so a
    WLASL-only rebuild stays identical to the previous global split.
    """
    by_source: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)

    out: List[dict] = []
    combined: Dict[Any, str] = {}
    for source in sorted(by_source):
        src_rows = by_source[source]
        preassigned = all(
            r.get("split") in ("train", "val", "test") for r in src_rows
        )
        if preassigned:
            for r in src_rows:
                row = dict(r)
                out.append(row)
                sid = row.get("signer_id")
                if sid is not None:
                    combined[sid] = row["split"]
            continue
        signer_ids = sorted(
            {r["signer_id"] for r in src_rows if r.get("signer_id") is not None},
            key=str,
        )
        signer_split = assign_signer_splits(signer_ids, seed, test_frac, val_frac)
        combined.update(signer_split)
        out.extend(apply_splits(src_rows, signer_split))
    return out, combined


def mark_gate_set(rows: Sequence[dict]) -> List[dict]:
    """95% gate set = held-out WLASL test-signer clips only."""
    out: List[dict] = []
    for r in rows:
        row = dict(r)
        row["gate_set"] = bool(
            row.get("source") == "wlasl" and row.get("split") == "test"
        )
        out.append(row)
    return out


def partition_lexical_letters(rows: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """Single-letter glosses from WLASL/hf_asl go to letters; everything else lexical."""
    letter_sources = {"wlasl", "hf_asl"}
    lexical: List[dict] = []
    letters: List[dict] = []
    for r in rows:
        if (
            r["source"] in letter_sources
            and r["gloss"] in LETTER_GLOSSES
            and len(r["gloss"]) == 1
        ):
            letters.append(r)
        else:
            lexical.append(r)
    return lexical, letters


# ---------------------------------------------------------------------------
# Exact-content dedupe (sha1) for hf_asl leakage / double-counting
# ---------------------------------------------------------------------------

def file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_hash_cache(cache_path: Path) -> Dict[str, str]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    hashes = data.get("hashes")
    return dict(hashes) if isinstance(hashes, dict) else {}


def _save_hash_cache(cache_path: Path, hashes: Dict[str, str]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "algo": "sha1",
        "num_entries": len(hashes),
        "hashes": dict(sorted(hashes.items())),
    }
    cache_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def resolve_video_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    alt = ROOT / path_str
    return alt


def hash_paths(
    path_strs: Sequence[str],
    cache: Dict[str, str],
    *,
    workers: int = 8,
) -> Dict[str, str]:
    """Return path_str -> sha1, updating cache in place. Keys are the input path strings."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out: Dict[str, str] = {}
    missing: List[str] = []
    for ps in path_strs:
        if ps in cache:
            out[ps] = cache[ps]
        else:
            missing.append(ps)

    def _one(ps: str) -> Tuple[str, Optional[str], Optional[str]]:
        path = resolve_video_path(ps)
        if not path.is_file():
            return ps, None, None
        return ps, file_sha1(path), _path_str(path)

    if missing:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_one, ps) for ps in missing]
            for fut in as_completed(futs):
                ps, digest, resolved = fut.result()
                if digest is None:
                    continue
                cache[ps] = digest
                if resolved:
                    cache[resolved] = digest
                out[ps] = digest
    return out


def load_drop_list(path: Path) -> Set[str]:
    """Load clip_ids to drop from a near-dup (or manual) drop-list JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data.get("dropped_clip_ids") or data.get("drop_clip_ids") or []
    return {str(x) for x in ids}


def exact_dedupe_hf_asl(
    rows: Sequence[dict],
    *,
    cache_path: Path,
    report_path: Path,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Drop hf_asl clips whose file bytes match WLASL or Signbank clips.

    Guards:
      - any WLASL clip (avoid double counting train copies)
      - any Signbank clip
      - WLASL val/test clips specifically called out in the report (leakage)

    Hashes are sha1 of full file bytes, cached under cache_path (gitignored).
    """
    by_source: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)

    hf_rows = by_source.get("hf_asl", [])
    if not hf_rows:
        report = {
            "version": 1,
            "dropped": [],
            "num_dropped": 0,
            "num_hf_asl_before": 0,
            "num_hf_asl_after": 0,
            "note": "no hf_asl rows",
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return list(rows), report

    cache = _load_hash_cache(cache_path)

    wlasl_rows = by_source.get("wlasl", [])
    signbank_rows = by_source.get("signbank", [])
    wlasl_val_test = [
        r for r in wlasl_rows if r.get("split") in ("val", "test")
    ]

    wlasl_hashes = hash_paths([r["path"] for r in wlasl_rows], cache)
    signbank_hashes = hash_paths([r["path"] for r in signbank_rows], cache)
    val_test_hashes = hash_paths([r["path"] for r in wlasl_val_test], cache)
    hf_hashes = hash_paths([r["path"] for r in hf_rows], cache)

    _save_hash_cache(cache_path, cache)

    wlasl_digest_set = set(wlasl_hashes.values())
    signbank_digest_set = set(signbank_hashes.values())
    val_test_digest_set = set(val_test_hashes.values())

    dropped: List[Dict[str, Any]] = []
    keep_hf: List[dict] = []
    for r in hf_rows:
        digest = hf_hashes.get(r["path"])
        if digest is None:
            dropped.append({
                "clip_id": r["clip_id"],
                "path": r["path"],
                "gloss": r["gloss"],
                "reasons": ["hash_failed"],
                "sha1": None,
            })
            continue
        reasons: List[str] = []
        if digest in val_test_digest_set:
            reasons.append("exact_wlasl_val_or_test")
        if digest in wlasl_digest_set:
            reasons.append("exact_wlasl")
        if digest in signbank_digest_set:
            reasons.append("exact_signbank")
        if reasons:
            dropped.append({
                "clip_id": r["clip_id"],
                "path": r["path"],
                "gloss": r["gloss"],
                "reasons": reasons,
                "sha1": digest,
            })
        else:
            keep_hf.append(r)

    kept: List[dict] = []
    for r in rows:
        if r["source"] != "hf_asl":
            kept.append(r)
    kept.extend(keep_hf)

    report = {
        "version": 1,
        "algo": "sha1",
        "cache_path": _path_str(cache_path) if cache_path.is_file() else str(cache_path),
        "num_wlasl_hashed": len(wlasl_hashes),
        "num_signbank_hashed": len(signbank_hashes),
        "num_wlasl_val_test_hashed": len(val_test_hashes),
        "num_hf_asl_hashed": len(hf_hashes),
        "num_hf_asl_before": len(hf_rows),
        "num_hf_asl_after": len(keep_hf),
        "num_dropped": len(dropped),
        "dropped_reason_counts": dict(Counter(
            reason for d in dropped for reason in d["reasons"]
        )),
        "dropped": dropped,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return kept, report


def _breakdown_by_source_split(rows: Sequence[dict]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """clip / class / signer counts keyed by source then split."""
    clips: Dict[str, Dict[str, int]] = defaultdict(Counter)
    classes: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    signers: Dict[str, Dict[str, Set[Any]]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        src = r["source"]
        sp = r["split"]
        clips[src][sp] += 1
        classes[src][sp].add(r["gloss"])
        signers[src][sp].add(row_signer_key(r))
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for src in sorted(set(clips) | set(classes) | set(signers)):
        splits = sorted(
            set(clips.get(src, {}))
            | set(classes.get(src, {}))
            | set(signers.get(src, {}))
        )
        out[src] = {}
        for sp in splits:
            out[src][sp] = {
                "clips": int(clips.get(src, {}).get(sp, 0)),
                "classes": len(classes.get(src, {}).get(sp, set())),
                "signers": len(signers.get(src, {}).get(sp, set())),
            }
    return out


def _clips_per_class(rows: Sequence[dict]) -> Dict[str, int]:
    return dict(Counter(r["gloss"] for r in rows))


def _signer_counts(rows: Sequence[dict]) -> Dict[str, int]:
    """Distinct signers per split (null signer counted as one 'null' bucket for train)."""
    by_split: Dict[str, Set[Any]] = defaultdict(set)
    for r in rows:
        sid = row_signer_key(r)
        by_split[r["split"]].add(sid)
    return {sp: len(ids) for sp, ids in sorted(by_split.items())}


def row_signer_key(r: dict) -> Any:
    sid = r.get("signer_id")
    return "null" if sid is None else sid


def build_report(
    lexical: Sequence[dict],
    letters: Sequence[dict],
    signer_split: Dict[Any, str],
    seed: int,
    min_clips: int,
    invalid_by_source: Dict[str, int],
) -> Dict[str, Any]:
    per_class = _clips_per_class(lexical)
    too_few = sorted(g for g, n in per_class.items() if n < min_clips)

    by_split = Counter(r["split"] for r in lexical)
    by_source = Counter(r["source"] for r in lexical)

    test_classes = {r["gloss"] for r in lexical if r["split"] == "test"}
    all_classes = set(per_class)
    no_held_out = sorted(all_classes - test_classes)

    gate_rows = [r for r in lexical if r.get("gate_set")]
    gate_classes = {r["gloss"] for r in gate_rows}

    letter_per_class = _clips_per_class(letters)
    letter_by_split = Counter(r["split"] for r in letters)

    split_signer_sets: Dict[str, Set[Any]] = defaultdict(set)
    for sid, sp in signer_split.items():
        split_signer_sets[sp].add(sid)

    invalid_total = int(sum(invalid_by_source.values()))
    by_source_split = _breakdown_by_source_split(lexical)

    report: Dict[str, Any] = {
        "seed": seed,
        "test_signer_frac": TEST_SIGNER_FRAC,
        "val_signer_frac": VAL_SIGNER_FRAC,
        "min_clips": min_clips,
        "invalid_video_files": invalid_total,
        "invalid_video_files_by_source": dict(sorted(invalid_by_source.items())),
        "lexical": {
            "num_clips": len(lexical),
            "num_classes": len(per_class),
            "clips_per_split": dict(by_split),
            "clips_per_source": dict(by_source),
            "by_source_split": by_source_split,
            "signer_counts_per_split": {
                sp: len(ids) for sp, ids in sorted(split_signer_sets.items())
            },
            "signbank_train_clips": sum(
                1 for r in lexical if r["source"] == "signbank"
            ),
            "clips_per_class": dict(sorted(per_class.items())),
            "classes_too_few_clips": too_few,
            "num_classes_too_few": len(too_few),
            "classes_no_held_out_signer_coverage": no_held_out,
            "num_classes_no_held_out": len(no_held_out),
            "wlasl_videos_present": sum(1 for r in lexical if r["source"] == "wlasl"),
            "gate_set_clips": len(gate_rows),
            "gate_set_classes": len(gate_classes),
            "gate_set_note": (
                "gate_set=true marks WLASL test-split clips (held-out signers); "
                "this is the 95% accuracy gate set."
            ),
        },
        "letters": {
            "num_clips": len(letters),
            "num_classes": len(letter_per_class),
            "classes_present": sorted(letter_per_class),
            "classes_missing_a_to_z": sorted(LETTER_GLOSSES - set(letter_per_class)),
            "clips_per_class": dict(sorted(letter_per_class.items())),
            "clips_per_split": dict(letter_by_split),
            "signer_counts_per_split": _signer_counts(letters),
        },
        "signer_split": {
            "train": sorted(split_signer_sets.get("train", []), key=str),
            "val": sorted(split_signer_sets.get("val", []), key=str),
            "test": sorted(split_signer_sets.get("test", []), key=str),
        },
        "notes": [
            "Split is signer-disjoint PER SOURCE over source-prefixed signer_id values.",
            "Signbank and hf_asl clips have signer_id null and are train-only.",
            "Single-letter WLASL/hf_asl glosses are excluded from the lexical manifest "
            "and listed only in letters_manifest.json.",
            "Only clips whose local file passes video magic-byte checks are indexed.",
            f"invalid_video_files={invalid_total} "
            f"(HTML error pages or non-video bytes named like videos).",
            f"Held-out WLASL test signers are the 95% gate set (seed={seed}); "
            "see gate_set on each clip.",
            "hf_asl exact byte duplicates of any WLASL or Signbank clip are dropped "
            "(see hf_asl_dedupe_report.json). Near-dup landmark drops use --drop-list.",
            "Adapters registered: " + ", ".join(SOURCE_ADAPTERS.keys()) + ".",
        ],
    }
    return report


def render_report_md(report: Dict[str, Any]) -> str:
    lex = report["lexical"]
    let = report["letters"]
    lines = [
        "# Sign-to-speech dataset split report",
        "",
        f"Seed: {report['seed']}. "
        f"Test signer frac: {report['test_signer_frac']}. "
        f"Val signer frac: {report['val_signer_frac']}. "
        f"Too-few threshold: < {report['min_clips']} clips.",
        "",
        f"Invalid video files excluded: {report['invalid_video_files']} "
        f"({report['invalid_video_files_by_source']})",
        "",
        "## Lexical",
        "",
        f"- Classes: {lex['num_classes']}",
        f"- Clips: {lex['num_clips']}",
        f"- Clips per split: {lex['clips_per_split']}",
        f"- Clips per source: {lex['clips_per_source']}",
        f"- Distinct signers per split: {lex['signer_counts_per_split']}",
        f"- Signbank train-only clips: {lex['signbank_train_clips']}",
        f"- Gate-set clips (WLASL test signers): {lex['gate_set_clips']} "
        f"across {lex['gate_set_classes']} classes",
        f"- Classes with too few clips (< {report['min_clips']}): "
        f"{lex['num_classes_too_few']}",
        f"- Classes with no held-out (test) signer coverage: "
        f"{lex['num_classes_no_held_out']}",
        "",
        "### Counts by source and split",
        "",
    ]
    for src, splits in sorted(lex.get("by_source_split", {}).items()):
        lines.append(f"- **{src}**")
        for sp, counts in sorted(splits.items()):
            lines.append(
                f"  - {sp}: clips={counts['clips']}, "
                f"classes={counts['classes']}, signers={counts['signers']}"
            )

    max_show = 80
    lines += [
        "",
        "### Classes with too few clips",
        "",
    ]
    if lex["classes_too_few_clips"]:
        shown = lex["classes_too_few_clips"]
        for g in shown[:max_show]:
            lines.append(f"- {g}: {lex['clips_per_class'][g]}")
        if len(shown) > max_show:
            lines.append(
                f"- ... and {len(shown) - max_show} more "
                f"(full list in split_report.json)"
            )
    else:
        lines.append("- (none)")
    lines += [
        "",
        "### Classes with no held-out signer coverage",
        "",
        "These classes have zero clips in the test split under the signer-disjoint "
        "assignment (cannot contribute to the held-out 95% gate as written).",
        "",
    ]
    if lex["classes_no_held_out_signer_coverage"]:
        shown = lex["classes_no_held_out_signer_coverage"]
        for g in shown[:max_show]:
            lines.append(f"- {g} ({lex['clips_per_class'][g]} clips)")
        if len(shown) > max_show:
            lines.append(
                f"- ... and {len(shown) - max_show} more "
                f"(full list in split_report.json)"
            )
    else:
        lines.append("- (none)")

    lines += [
        "",
        "## Fingerspell letters (separate manifest)",
        "",
        f"- Letter classes present: {let['num_classes']} "
        f"({', '.join(let['classes_present'])})",
        f"- Missing A-Z: {', '.join(let['classes_missing_a_to_z']) or '(none)'}",
        f"- Clips: {let['num_clips']}",
        f"- Clips per split: {let['clips_per_split']}",
        f"- Signers per split: {let['signer_counts_per_split']}",
        f"- Clips per class: {let['clips_per_class']}",
        "",
        "## Notes",
        "",
    ]
    for n in report["notes"]:
        lines.append(f"- {n}")
    lines.append("")
    return "\n".join(lines)


def write_manifest(path: Path, rows: Sequence[dict], kind: str) -> None:
    payload = {
        "version": 1,
        "kind": kind,
        "seed": SEED,
        "num_clips": len(rows),
        "clips": sorted(rows, key=lambda r: (r["gloss"], r["clip_id"])),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _hf_asl_class_overlap_stats(
    hf_rows: Sequence[dict],
    existing_glosses: Set[str],
) -> Dict[str, Any]:
    hf_glosses = {r["gloss"] for r in hf_rows}
    overlap = sorted(hf_glosses & existing_glosses)
    new_classes = sorted(hf_glosses - existing_glosses)
    return {
        "hf_asl_clips": len(hf_rows),
        "hf_asl_classes": len(hf_glosses),
        "classes_overlapping_existing": len(overlap),
        "new_classes": len(new_classes),
        "overlap_sample": overlap[:40],
        "new_class_sample": new_classes[:40],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-clips", type=int, default=MIN_CLIPS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Adapter names to run (default: all registered).",
    )
    ap.add_argument(
        "--hf-asl-root",
        type=Path,
        default=HF_ASL_DIR,
        help="Root of the Hugging Face / Aslense ASL download "
        f"(default: {HF_ASL_DIR.as_posix()}).",
    )
    ap.add_argument(
        "--drop-list",
        type=Path,
        default=None,
        help="JSON with dropped_clip_ids (from dedupe_landmarks.py); "
        "those clip_ids are excluded from manifests.",
    )
    ap.add_argument(
        "--hash-cache",
        type=Path,
        default=HF_ASL_HASH_CACHE,
        help="Gitignored sha1 cache for exact video dedupe.",
    )
    ap.add_argument(
        "--skip-exact-dedupe",
        action="store_true",
        help="Skip sha1 exact-dedupe of hf_asl against WLASL/Signbank.",
    )
    args = ap.parse_args()

    clips_by_id = _load_clips_index()
    all_rows, invalid_by_source = collect_from_adapters(
        clips_by_id,
        args.sources,
        hf_asl_root=args.hf_asl_root,
    )
    hf_adapter_stats = dict(getattr(adapt_hf_asl, "last_stats", {}) or {})

    # Existing class inventory BEFORE hf_asl (for overlap reporting).
    existing_glosses = {
        r["gloss"] for r in all_rows if r["source"] != "hf_asl"
    }
    hf_before = [r for r in all_rows if r["source"] == "hf_asl"]
    overlap_stats = _hf_asl_class_overlap_stats(hf_before, existing_glosses)

    # Signer-disjoint per source (hf_asl preassigns split=train).
    all_split, signer_split = assign_splits_per_source(
        all_rows, args.seed, TEST_SIGNER_FRAC, VAL_SIGNER_FRAC
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dedupe_report_path = out_dir / "hf_asl_dedupe_report.json"
    # Hash cache stays next to production dataset dir by default (gitignored),
    # even when --out-dir is a temp folder, unless the caller overrides.
    hash_cache_path: Path = args.hash_cache

    dedupe_report: Dict[str, Any]
    if args.skip_exact_dedupe:
        dedupe_report = {
            "version": 1,
            "skipped": True,
            "num_dropped": 0,
            "dropped": [],
        }
        dedupe_report_path.write_text(
            json.dumps(dedupe_report, indent=2) + "\n", encoding="utf-8"
        )
    else:
        all_split, dedupe_report = exact_dedupe_hf_asl(
            all_split,
            cache_path=hash_cache_path,
            report_path=dedupe_report_path,
        )

    drop_ids: Set[str] = set()
    if args.drop_list is not None:
        drop_ids = load_drop_list(args.drop_list)
        before = len(all_split)
        all_split = [r for r in all_split if r["clip_id"] not in drop_ids]
        dedupe_report["near_dup_drop_list"] = str(args.drop_list)
        dedupe_report["near_dup_drop_ids"] = len(drop_ids)
        dedupe_report["near_dup_rows_removed"] = before - len(all_split)
        dedupe_report_path.write_text(
            json.dumps(dedupe_report, indent=2) + "\n", encoding="utf-8"
        )

    all_split = mark_gate_set(all_split)
    lexical, letters = partition_lexical_letters(all_split)

    write_manifest(out_dir / "lexical_manifest.json", lexical, "lexical")
    write_manifest(out_dir / "letters_manifest.json", letters, "letters")

    report = build_report(
        lexical,
        letters,
        signer_split,
        args.seed,
        args.min_clips,
        invalid_by_source,
    )
    hf_after = [r for r in all_split if r["source"] == "hf_asl"]
    report["hf_asl"] = {
        **hf_adapter_stats,
        **overlap_stats,
        "hf_asl_clips_after_exact_dedupe": len(hf_after),
        "exact_dedupe_dropped": int(dedupe_report.get("num_dropped", 0)),
        "exact_dedupe_reason_counts": dedupe_report.get("dropped_reason_counts", {}),
        "drop_list_ids": len(drop_ids),
    }
    (out_dir / "split_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "split_report.md").write_text(
        render_report_md(report), encoding="utf-8"
    )

    print(
        f"lexical: {len(lexical)} clips, {report['lexical']['num_classes']} classes; "
        f"letters: {len(letters)} clips, {report['letters']['num_classes']} classes; "
        f"signers train/val/test="
        f"{report['lexical']['signer_counts_per_split']}; "
        f"invalid_video_files={report['invalid_video_files']}; "
        f"gate_set_clips={report['lexical']['gate_set_clips']}"
    )
    print(f"by_source_split: {report['lexical']['by_source_split']}")
    hf = report.get("hf_asl", {})
    print(
        "hf_asl: files_on_disk={files_on_disk} resolved={csv_rows_resolved} "
        "invalid={invalid_video_files} missing_rows={missing_or_unmatched_rows} "
        "classes={hf_asl_classes} overlap={classes_overlapping_existing} "
        "new={new_classes} after_dedupe={hf_asl_clips_after_exact_dedupe} "
        "exact_dropped={exact_dedupe_dropped}".format(
            files_on_disk=hf.get("files_on_disk", 0),
            csv_rows_resolved=hf.get("csv_rows_resolved", 0),
            invalid_video_files=hf.get("invalid_video_files", 0),
            missing_or_unmatched_rows=hf.get("missing_or_unmatched_rows", 0),
            hf_asl_classes=hf.get("hf_asl_classes", 0),
            classes_overlapping_existing=hf.get("classes_overlapping_existing", 0),
            new_classes=hf.get("new_classes", 0),
            hf_asl_clips_after_exact_dedupe=hf.get(
                "hf_asl_clips_after_exact_dedupe", 0
            ),
            exact_dedupe_dropped=hf.get("exact_dedupe_dropped", 0),
        )
    )
    print(f"wrote under {out_dir}")


if __name__ == "__main__":
    main()
