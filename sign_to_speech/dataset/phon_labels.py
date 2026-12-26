"""Build phonological auxiliary labels from ASL-LEX 2.0 (CC BY 4.0).

Maps our gloss inventory to categorical labels for:
  handshape, selected_fingers, flexion, major_location, minor_location,
  movement, sign_type, contact

Gloss matching reuses make_common_subset._norm_key / EntryID / LemmaID.
Sparse categories (< 5 glosses) merge into \"other\". Missing gloss -> -1.

Writes sign_to_speech/dataset/phon_labels.json

  venv/Scripts/python.exe -m sign_to_speech.dataset.phon_labels
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.dataset.make_common_subset import (  # noqa: E402
    ASL_LEX_CSV,
    _norm_key,
)

# Prefer task path; fall back to datasets/extra/asl_lex.
ASLLEX_CANDIDATES = (
    ROOT / "datasets" / "asllex" / "signdata.csv",
    ROOT / "datasets" / "extra" / "asl_lex" / "signdata.csv",
    ASL_LEX_CSV,
)

ATTR_COLS = {
    "handshape": "Handshape.2.0",
    "selected_fingers": "SelectedFingers.2.0",
    "flexion": "Flexion.2.0",
    "major_location": "MajorLocation.2.0",
    "minor_location": "MinorLocation.2.0",
    "movement": "Movement.2.0",
    "sign_type": "SignType.2.0",
    "contact": "Contact.2.0",
}

DEFAULT_OUT = ROOT / "sign_to_speech" / "dataset" / "phon_labels.json"
COMMON_GLOSSES = ROOT / "sign_to_speech" / "dataset" / "common" / "glosses.json"
LEXICAL_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"
SPARSE_MIN = 5


def resolve_asl_lex(path: Optional[Path] = None) -> Path:
    if path is not None and path.is_file():
        return path
    for p in ASLLEX_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "ASL-LEX signdata.csv not found under datasets/asllex/ or datasets/extra/asl_lex/"
    )


def _clean_val(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    v = str(raw).strip()
    if not v or v.upper() == "NA":
        return None
    return v


def load_asl_phon_rows(path: Path) -> Dict[str, Dict[str, str]]:
    """gloss_key -> {attr: raw_value} using EntryID and LemmaID keys."""
    by_key: Dict[str, Dict[str, str]] = {}
    with path.open(encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entry = (row.get("EntryID") or "").strip()
            lemma = (row.get("LemmaID") or entry).strip()
            if not entry:
                continue
            attrs: Dict[str, str] = {}
            for attr, col in ATTR_COLS.items():
                v = _clean_val(row.get(col))
                if v is not None:
                    attrs[attr] = v
            if not attrs:
                continue
            for raw in (entry, lemma):
                for key in (_norm_key(raw), raw.lower(), raw.lower().replace(" ", "")):
                    if not key:
                        continue
                    # Prefer denser attr dicts if colliding.
                    prev = by_key.get(key)
                    if prev is None or len(attrs) >= len(prev):
                        by_key[key] = dict(attrs)
    return by_key


def lookup_attrs(gloss: str, table: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    g = gloss.strip().lower()
    for key in (g, _norm_key(g), g.replace(" ", ""), g.replace("-", "")):
        if key in table:
            return dict(table[key])
    return {}


def merge_sparse(
    gloss_to_attrs: Dict[str, Dict[str, str]],
    *,
    min_count: int = SPARSE_MIN,
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    """Replace rare category strings with 'other'. Return (updated, merges)."""
    counts: Dict[str, Counter] = {a: Counter() for a in ATTR_COLS}
    for attrs in gloss_to_attrs.values():
        for a, v in attrs.items():
            counts[a][v] += 1
    merges: Dict[str, Dict[str, str]] = {}
    rare: Dict[str, set] = {}
    for a, ctr in counts.items():
        rare[a] = {v for v, n in ctr.items() if n < min_count}
        merges[a] = {v: "other" for v in rare[a]}
    out: Dict[str, Dict[str, str]] = {}
    for g, attrs in gloss_to_attrs.items():
        row = {}
        for a, v in attrs.items():
            row[a] = "other" if v in rare[a] else v
        out[g] = row
    return out, merges


def build_vocab(gloss_to_attrs: Dict[str, Dict[str, str]]) -> Dict[str, List[str]]:
    vocabs: Dict[str, set] = {a: set() for a in ATTR_COLS}
    for attrs in gloss_to_attrs.values():
        for a, v in attrs.items():
            vocabs[a].add(v)
    # Ensure 'other' is present if used.
    return {a: sorted(vs) for a, vs in vocabs.items()}


def encode(
    gloss_to_attrs: Dict[str, Dict[str, str]],
    vocabs: Dict[str, List[str]],
    all_glosses: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    idx = {a: {v: i for i, v in enumerate(vocabs[a])} for a in ATTR_COLS}
    out: Dict[str, Dict[str, int]] = {}
    for g in all_glosses:
        attrs = gloss_to_attrs.get(g) or {}
        row = {}
        for a in ATTR_COLS:
            if a in attrs and attrs[a] in idx[a]:
                row[a] = int(idx[a][attrs[a]])
            else:
                row[a] = -1
        out[g] = row
    return out


def coverage_report(
    labels: Dict[str, Dict[str, int]],
    glosses: Sequence[str],
) -> Dict[str, Any]:
    n = len(glosses)
    per_attr: Dict[str, Any] = {}
    for a in ATTR_COLS:
        known = sum(1 for g in glosses if labels.get(g, {}).get(a, -1) >= 0)
        per_attr[a] = {
            "known": known,
            "total": n,
            "coverage": (known / n) if n else 0.0,
        }
    return {"num_glosses": n, "per_attr": per_attr}


def load_gloss_list_from_manifest(path: Path) -> List[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted({c["gloss"] for c in data.get("clips", [])})


def build(
    *,
    asl_path: Optional[Path] = None,
    lexical_manifest: Path = LEXICAL_MANIFEST,
    common_glosses_path: Path = COMMON_GLOSSES,
    out_path: Path = DEFAULT_OUT,
    sparse_min: int = SPARSE_MIN,
) -> Dict[str, Any]:
    csv_path = resolve_asl_lex(asl_path)
    table = load_asl_phon_rows(csv_path)
    all_glosses = load_gloss_list_from_manifest(lexical_manifest)
    common: List[str] = []
    if common_glosses_path.is_file():
        common = list(json.loads(common_glosses_path.read_text(encoding="utf-8")))

    raw_map: Dict[str, Dict[str, str]] = {}
    for g in all_glosses:
        attrs = lookup_attrs(g, table)
        if attrs:
            raw_map[g] = attrs

    merged, merges = merge_sparse(raw_map, min_count=sparse_min)
    vocabs = build_vocab(merged)
    # Guarantee vocab non-empty for training heads.
    for a in ATTR_COLS:
        if not vocabs[a]:
            vocabs[a] = ["other"]
    labels = encode(merged, vocabs, all_glosses)

    doc: Dict[str, Any] = {
        "version": 1,
        "source": str(csv_path.as_posix()),
        "license": "ASL-LEX 2.0 CC BY 4.0",
        "attrs": list(ATTR_COLS.keys()),
        "columns": dict(ATTR_COLS),
        "sparse_min": sparse_min,
        "vocabs": vocabs,
        "num_classes": {a: len(vocabs[a]) for a in ATTR_COLS},
        "merges_to_other": {a: sorted(merges[a].keys()) for a in ATTR_COLS},
        "labels": labels,
        "coverage_full": coverage_report(labels, all_glosses),
        "coverage_common300": coverage_report(labels, common) if common else None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def load_phon_labels(path: Path = DEFAULT_OUT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asl-lex", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=LEXICAL_MANIFEST)
    ap.add_argument("--common-glosses", type=Path, default=COMMON_GLOSSES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sparse-min", type=int, default=SPARSE_MIN)
    args = ap.parse_args(list(argv) if argv is not None else None)
    doc = build(
        asl_path=args.asl_lex,
        lexical_manifest=args.manifest,
        common_glosses_path=args.common_glosses,
        out_path=args.out,
        sparse_min=args.sparse_min,
    )
    print("wrote", args.out)
    print("num_classes", doc["num_classes"])
    cf = doc["coverage_full"]["per_attr"]
    print("full coverage:", {a: round(cf[a]["coverage"], 3) for a in cf})
    if doc.get("coverage_common300"):
        cc = doc["coverage_common300"]["per_attr"]
        print("common-300 coverage:", {a: round(cc[a]["coverage"], 3) for a in cc})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
