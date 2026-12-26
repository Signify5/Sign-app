"""Build a 'common words' subset of everyday signs for the common-words model.

Default (v2) ranks by combined English zipf + ASL-LEX subjective frequency,
applies a zipf floor, min train clips / distinct signers, an extended STOP list,
and collapses near-duplicate lemmas. Legacy zipf-only ranking is kept behind
--legacy so earlier runs stay reproducible.

Writes:
  sign_to_speech/dataset/common/{lexical_common,synth_common,glosses}.json
  sign_to_speech/dataset/common/selection_report.{json,md}
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[2]

# Function / filler words: frequent English != everyday standalone ASL sign.
STOP_BASE = set(
    "a an the to of and in that is it for on with as at by be this are was or "
    "from but not have has had do does did i you he she we they me my your his "
    "her its our their them us if so than then there here which who whom whose "
    "what when where how why can will would should could may might must shall "
    "am been being were up out into over about no yes also just only very too "
    "more most some any each other such own same both few many much".split()
)
STOP_EXTRA = set(
    "because these those however although therefore thus hence whereas whether "
    "nor either neither unto onto among whilst awhile anyway anyhow somehow "
    "something someone somehow somewhere somehow else etc etcetera via per "
    "vs versus ie eg aka oh ah um uh hmm okay ok yeah yep nope nah "
    "himself herself itself myself yourself yourselves ourselves themselves "
    "being having doing getting going coming looking".split()
)
MONTHS = set(
    "jan feb mar apr may jun jul aug sep sept oct nov dec "
    "january february march april june july august september october "
    "november december".split()
)
WEEKDAYS = set(
    "mon tue tues wed thu thur thurs fri sat sun "
    "monday tuesday wednesday thursday friday saturday sunday".split()
)
STOP = STOP_BASE | STOP_EXTRA | MONTHS | WEEKDAYS

ASL_LEX_CSV = ROOT / "datasets" / "extra" / "asl_lex" / "signdata.csv"
# SignFrequency(M): 1=very infrequent .. 7=very frequent (ASL-LEX key).
ASL_FREQ_COL = "SignFrequency(M)"
ENTRY_COL = "EntryID"
LEMMA_COL = "LemmaID"

_VARIANT_SUFFIX = re.compile(r"_(?:\d+)$")
_DIGIT_RE = re.compile(r"^\d+$")


def _norm_key(text: str) -> str:
    t = text.strip().lower().replace("-", " ").replace("'", "")
    t = _VARIANT_SUFFIX.sub("", t)
    return t.replace(" ", "")


def load_asl_lex(path: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Return (gloss_key -> max SignFrequency(M), gloss_key -> lemma_key).

    Keys are lowercased EntryID / LemmaID text with trailing _N stripped and
    spaces/hyphens removed so 'hearing_aid' and 'hearing aid' can match.
    """
    freq: Dict[str, float] = {}
    lemma_of: Dict[str, str] = {}
    if not path.is_file():
        return freq, lemma_of
    with path.open(encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entry_raw = (row.get(ENTRY_COL) or "").strip()
            lemma_raw = (row.get(LEMMA_COL) or entry_raw).strip()
            if not entry_raw:
                continue
            try:
                m = float(row.get(ASL_FREQ_COL) or "")
            except ValueError:
                m = None
            entry_k = _norm_key(entry_raw)
            lemma_k = _norm_key(lemma_raw) if lemma_raw else entry_k
            lemma_of[entry_k] = lemma_k
            lemma_of.setdefault(lemma_k, lemma_k)
            if m is None:
                continue
            for key in {entry_k, lemma_k, entry_raw.lower(), lemma_raw.lower()}:
                if not key:
                    continue
                prev = freq.get(key)
                if prev is None or m > prev:
                    freq[key] = m
    return freq, lemma_of


def asl_score_for(gloss: str, asl_freq: Dict[str, float]) -> Optional[float]:
    g = gloss.strip().lower()
    for key in (g, _norm_key(g), g.replace(" ", ""), g.replace("-", "")):
        if key in asl_freq:
            return float(asl_freq[key])
    return None


def lemma_key_for(
    gloss: str,
    asl_lemma: Dict[str, str],
) -> str:
    """Collapse near-duplicates: ASL-LEX lemma when known, else simple inflection rules."""
    g = gloss.strip().lower()
    nk = _norm_key(g)
    if nk in asl_lemma:
        return asl_lemma[nk]
    if g in asl_lemma:
        return asl_lemma[g]
    # Simple English inflection strip (order matters).
    for suf in ("ings", "ies", "ing", "ied", "ed", "es", "s"):
        if len(g) > len(suf) + 2 and g.endswith(suf):
            stem = g[: -len(suf)]
            if suf == "ies":
                stem = stem + "y"
            elif suf == "ied":
                stem = stem + "y"
            return _norm_key(stem)
    return nk


def is_stopped(gloss: str, stop: Set[str]) -> bool:
    g = gloss.strip().lower()
    if g in stop:
        return True
    if len(g) == 1 and g.isalpha():
        return True
    if _DIGIT_RE.match(g):
        return True
    return False


def count_train_signers(train_clips: Sequence[dict]) -> int:
    """Distinct train signers. Null signer_id -> one signer per source."""
    known: Set[str] = set()
    null_sources: Set[str] = set()
    for c in train_clips:
        sid = c.get("signer_id")
        src = str(c.get("source") or "unknown")
        if sid is None or sid == "":
            null_sources.add(src)
        else:
            known.add(f"{src}:{sid}")
    return len(known) + len(null_sources)


def combined_score(zipf: float, asl: Optional[float]) -> float:
    """Blend English zipf with ASL-LEX SignFrequency(M) when available."""
    if asl is None:
        return float(zipf)
    # Both scales are roughly 1..7; equal weight.
    return 0.5 * float(zipf) + 0.5 * float(asl)


def read_gloss_file(path: Optional[Path]) -> List[str]:
    if path is None:
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    for line in lines:
        g = line.strip().lower()
        if not g or g.startswith("#"):
            continue
        out.append(g)
    return out


def select_legacy(
    train_counts: Dict[str, int],
    *,
    n: int,
    min_train: int,
    stop: Set[str],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    cand: List[Tuple[float, str]] = []
    dropped: List[Dict[str, Any]] = []
    for g, n_tr in train_counts.items():
        zipf = zipf_frequency(g, "en")
        if n_tr < min_train:
            dropped.append({"gloss": g, "reason": "min_train", "zipf": zipf, "train_clips": n_tr})
            continue
        if not g.isalpha():
            dropped.append({"gloss": g, "reason": "not_alpha", "zipf": zipf, "train_clips": n_tr})
            continue
        if g in stop:
            dropped.append({"gloss": g, "reason": "stop", "zipf": zipf, "train_clips": n_tr})
            continue
        cand.append((zipf, g))
    cand.sort(reverse=True)
    kept = [g for _, g in cand[:n]]
    keep_set = set(kept)
    for zipf, g in cand[n:]:
        dropped.append(
            {
                "gloss": g,
                "reason": "over_n",
                "zipf": zipf,
                "train_clips": train_counts[g],
            }
        )
    # Prefer high-zipf drops first in the report.
    dropped.sort(key=lambda r: (-float(r.get("zipf") or 0), r["gloss"]))
    return kept, dropped


def select_v2(
    train_by_gloss: Dict[str, List[dict]],
    asl_freq: Dict[str, float],
    asl_lemma: Dict[str, str],
    *,
    n: int,
    min_train: int,
    min_signers: int,
    min_zipf: float,
    stop: Set[str],
    exclude: Set[str],
    include: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (kept rows sorted by score desc, dropped candidate rows)."""
    dropped: List[Dict[str, Any]] = []
    eligible: List[Dict[str, Any]] = []

    for g, clips in train_by_gloss.items():
        n_tr = len(clips)
        zipf = float(zipf_frequency(g, "en"))
        asl = asl_score_for(g, asl_freq)
        signers = count_train_signers(clips)
        score = combined_score(zipf, asl)
        row = {
            "gloss": g,
            "zipf": zipf,
            "asl_lex": asl,
            "score": score,
            "train_clips": n_tr,
            "signers": signers,
            "lemma": lemma_key_for(g, asl_lemma),
        }
        if g in exclude:
            dropped.append({**row, "reason": "exclude_file"})
            continue
        if is_stopped(g, stop):
            dropped.append({**row, "reason": "stop"})
            continue
        if not g.replace("'", "").isalpha():
            # Allow apostrophes already stripped conceptually; require letters only.
            if not g.isalpha():
                dropped.append({**row, "reason": "not_alpha"})
                continue
        if zipf < min_zipf:
            dropped.append({**row, "reason": "min_zipf"})
            continue
        if n_tr < min_train:
            dropped.append({**row, "reason": "min_train"})
            continue
        if signers < min_signers:
            dropped.append({**row, "reason": "min_signers"})
            continue
        eligible.append(row)

    # Collapse near-duplicates by lemma: keep the gloss with more train clips.
    by_lemma: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in eligible:
        by_lemma[row["lemma"]].append(row)
    collapsed: List[Dict[str, Any]] = []
    for lemma, rows in by_lemma.items():
        rows.sort(key=lambda r: (-int(r["train_clips"]), -float(r["score"]), r["gloss"]))
        winner = rows[0]
        collapsed.append(winner)
        for loser in rows[1:]:
            dropped.append(
                {
                    **loser,
                    "reason": "lemma_duplicate",
                    "kept_gloss": winner["gloss"],
                }
            )

    collapsed.sort(key=lambda r: (-float(r["score"]), -int(r["train_clips"]), r["gloss"]))
    kept = collapsed[:n]
    keep_set = {r["gloss"] for r in kept}
    for row in collapsed[n:]:
        dropped.append({**row, "reason": "over_n"})

    # Force-include glosses that exist in train (may push past n; then trim lowest score non-includes).
    force: List[Dict[str, Any]] = []
    for g in include:
        if g in keep_set:
            continue
        clips = train_by_gloss.get(g)
        if not clips:
            dropped.append(
                {
                    "gloss": g,
                    "reason": "include_missing",
                    "zipf": float(zipf_frequency(g, "en")),
                    "asl_lex": asl_score_for(g, asl_freq),
                    "train_clips": 0,
                    "signers": 0,
                }
            )
            continue
        zipf = float(zipf_frequency(g, "en"))
        asl = asl_score_for(g, asl_freq)
        row = {
            "gloss": g,
            "zipf": zipf,
            "asl_lex": asl,
            "score": combined_score(zipf, asl),
            "train_clips": len(clips),
            "signers": count_train_signers(clips),
            "lemma": lemma_key_for(g, asl_lemma),
            "forced_include": True,
        }
        force.append(row)
        keep_set.add(g)
        # Remove from dropped if present.
        dropped = [d for d in dropped if d.get("gloss") != g]

    if force:
        kept = kept + force
        kept.sort(key=lambda r: (-float(r["score"]), -int(r["train_clips"]), r["gloss"]))
        if len(kept) > n:
            forced_set = {r["gloss"] for r in force}
            extras = [r for r in kept if r["gloss"] not in forced_set]
            must = [r for r in kept if r["gloss"] in forced_set]
            room = max(0, n - len(must))
            trimmed = extras[room:]
            kept = must + extras[:room]
            kept.sort(key=lambda r: (-float(r["score"]), -int(r["train_clips"]), r["gloss"]))
            for row in trimmed:
                dropped.append({**row, "reason": "over_n_after_include"})

    dropped.sort(
        key=lambda r: (
            0 if r.get("reason") in ("min_zipf", "stop", "lemma_duplicate", "over_n") else 1,
            -float(r.get("score") or r.get("zipf") or 0),
            r.get("gloss") or "",
        )
    )
    return kept, dropped


def write_reports(
    out: Path,
    kept: List[Dict[str, Any]],
    dropped: List[Dict[str, Any]],
    *,
    args_dict: Dict[str, Any],
) -> None:
    report = {
        "version": 2,
        "args": args_dict,
        "num_kept": len(kept),
        "kept": kept,
        "dropped_preview": dropped[:150],
        "num_dropped_total": len(dropped),
    }
    (out / "selection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines: List[str] = []
    lines.append("# Common-words vocabulary selection report")
    lines.append("")
    lines.append(f"Kept **{len(kept)}** glosses (n={args_dict.get('n')}).")
    lines.append("")
    lines.append("## Kept")
    lines.append("")
    lines.append("| gloss | zipf | ASL-LEX | score | train clips | signers |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in kept:
        asl = r.get("asl_lex")
        asl_s = f"{asl:.3f}" if isinstance(asl, (int, float)) else "-"
        lines.append(
            f"| {r['gloss']} | {r['zipf']:.3f} | {asl_s} | {r['score']:.3f} | "
            f"{r['train_clips']} | {r['signers']} |"
        )
    lines.append("")
    lines.append("## Dropped candidates (first 150)")
    lines.append("")
    lines.append("| gloss | reason | zipf | ASL-LEX | train clips | signers |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for r in dropped[:150]:
        asl = r.get("asl_lex")
        asl_s = f"{asl:.3f}" if isinstance(asl, (int, float)) else "-"
        zipf = r.get("zipf")
        zipf_s = f"{float(zipf):.3f}" if zipf is not None else "-"
        lines.append(
            f"| {r.get('gloss')} | {r.get('reason')} | {zipf_s} | {asl_s} | "
            f"{r.get('train_clips', '-')} | {r.get('signers', '-')} |"
        )
    lines.append("")
    (out / "selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Ambiguous / function-like glosses often not a single clear ASL citation form.
AMBIGUOUS_GLOSSES = {
    "category",
    "since",
    "former",
    "average",
    "cannot",
    "technology",
    "will",
    "would",
    "could",
    "should",
    "about",
    "around",
    "just",
    "even",
    "still",
    "only",
    "also",
    "very",
    "really",
    "quite",
}


def _load_asl_ambiguity(path: Path) -> Dict[str, Dict[str, Any]]:
    """gloss_key -> flags from ASL-LEX (initialized / fingerspelled / multi-entry)."""
    if not path.is_file():
        return {}
    by_lemma: Dict[str, List[str]] = collections.defaultdict(list)
    flags: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="latin-1", newline="") as f:
        for row in csv.DictReader(f):
            entry = (row.get(ENTRY_COL) or "").strip()
            lemma = (row.get(LEMMA_COL) or entry).strip()
            if not entry:
                continue
            ek = _norm_key(entry)
            lk = _norm_key(lemma)
            by_lemma[lk].append(entry)
            init = str(row.get("Initialized.2.0") or "0").strip() in ("1", "1.0", "True", "true")
            fs = str(row.get("FingerspelledLoanSign.2.0") or "0").strip() in (
                "1",
                "1.0",
                "True",
                "true",
            )
            flags[ek] = {
                "initialized": init,
                "fingerspelled_loan": fs,
                "lemma": lk,
            }
            flags.setdefault(lk, flags[ek])
    for lk, entries in by_lemma.items():
        if len(set(_norm_key(e) for e in entries)) >= 2:
            for e in entries:
                flags.setdefault(_norm_key(e), {})["multi_sign_lemma"] = True
            flags.setdefault(lk, {})["multi_sign_lemma"] = True
    return flags


def write_prune_candidates(
    *,
    out_dir: Path,
    evidence_runs: Sequence[Path],
    lexical_clips: Sequence[dict],
    ranked_path: Path,
    asl_lex_path: Path,
) -> int:
    """Rank current common glosses by held-out evidence; propose removals.

    Does NOT rewrite glosses.json / lexical_common.json.
    """
    glosses_path = out_dir / "glosses.json"
    if not glosses_path.is_file():
        print(f"missing {glosses_path}; build the common subset first", file=sys.stderr)
        return 2
    glosses = list(json.loads(glosses_path.read_text(encoding="utf-8")))
    keep = set(glosses)

    # Aggregate per-class accuracy from evidence runs (val+test when present).
    acc: Dict[str, List[float]] = collections.defaultdict(list)
    for rd in evidence_runs:
        for name in ("per_class_accuracy.json", "selective_eval.json"):
            p = Path(rd) / name
            if not p.is_file():
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            rows = doc.get("classes") or doc.get("per_class") or []
            if isinstance(rows, dict):
                # train.py per_class_doc format may nest differently.
                rows = rows.get("rows") or []
            if not rows and "test" in doc:
                rows = doc["test"].get("per_class_answered") or []
            for r in rows:
                g = r.get("gloss")
                if not g:
                    continue
                # n=0 rows carry accuracy 0.0 but mean "no held-out clips": skip.
                if r.get("n") is not None and int(r["n"]) == 0:
                    continue
                # Prefer top1 / recall / accuracy fields.
                for key in ("top1", "accuracy", "recall", "accuracy_answered"):
                    if r.get(key) is not None:
                        try:
                            acc[g].append(float(r[key]))
                        except (TypeError, ValueError):
                            pass
                        break

    train_by: Dict[str, List[dict]] = collections.defaultdict(list)
    for c in lexical_clips:
        if c.get("split") == "train" and c["gloss"] in keep:
            train_by[c["gloss"]].append(c)

    asl_flags = _load_asl_ambiguity(asl_lex_path)
    ranked: List[str] = []
    if ranked_path.is_file():
        raw = json.loads(ranked_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            ranked = [str(x.get("gloss") if isinstance(x, dict) else x) for x in raw]
        elif isinstance(raw, dict) and "glosses" in raw:
            ranked = list(raw["glosses"])

    proposals: List[Dict[str, Any]] = []
    for g in glosses:
        mean_acc = float(np_mean(acc.get(g, []))) if acc.get(g) else None
        n_signers = count_train_signers(train_by.get(g, []))
        reasons: List[str] = []
        if g in AMBIGUOUS_GLOSSES or g in STOP:
            reasons.append("function_or_ambiguous_gloss")
        fk = asl_flags.get(_norm_key(g)) or asl_flags.get(g.lower()) or {}
        if fk.get("initialized"):
            reasons.append("initialized_loan")
        if fk.get("fingerspelled_loan"):
            reasons.append("fingerspelled_loan")
        if fk.get("multi_sign_lemma"):
            reasons.append("multiple_asllex_signs_for_lemma")
        if mean_acc is not None and mean_acc < 0.25:
            reasons.append(f"low_heldout_acc={mean_acc:.3f}")
        if n_signers < 3:
            reasons.append(f"few_train_signers={n_signers}")
        if not reasons:
            continue
        proposals.append(
            {
                "gloss": g,
                "reasons": reasons,
                "heldout_acc_mean": mean_acc,
                "train_signers": n_signers,
                "train_clips": len(train_by.get(g, [])),
            }
        )

    proposals.sort(
        key=lambda r: (
            r["heldout_acc_mean"] if r["heldout_acc_mean"] is not None else 1.0,
            r["train_signers"],
        )
    )
    # Next replacements: next ranked glosses not in keep.
    replacements = [g for g in ranked if g not in keep][: max(20, len(proposals))]
    doc = {
        "version": 1,
        "note": (
            "Proposed removals only. Does not rewrite the active word list. "
            "Review then pass prune_exclude.txt via --exclude-file on a rebuild."
        ),
        "evidence_runs": [str(p) for p in evidence_runs],
        "num_proposals": len(proposals),
        "proposals": proposals,
        "replacement_candidates": replacements,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prune_candidates.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    excl = out_dir / "prune_exclude.txt"
    excl.write_text(
        "# Review before use with make_common_subset --exclude-file\n"
        + "\n".join(r["gloss"] for r in proposals)
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Prune candidates (common-300)",
        "",
        doc["note"],
        "",
        f"Evidence runs: {', '.join(str(p) for p in evidence_runs)}",
        "",
        "| gloss | heldout_acc | signers | reasons |",
        "| --- | ---: | ---: | --- |",
    ]
    for r in proposals:
        a = "-" if r["heldout_acc_mean"] is None else f"{r['heldout_acc_mean']:.3f}"
        lines.append(
            f"| {r['gloss']} | {a} | {r['train_signers']} | {', '.join(r['reasons'])} |"
        )
    lines.append("")
    lines.append("## Suggested replacements (from common_glosses_ranked.json)")
    lines.append("")
    for g in replacements[:40]:
        lines.append(f"- {g}")
    lines.append("")
    (out_dir / "prune_candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out_dir / "prune_candidates.md")
    print("wrote", out_dir / "prune_candidates.json")
    print("wrote", excl)
    print(f"proposals={len(proposals)} replacements={len(replacements)}")
    return 0


def np_mean(vals: Sequence[float]) -> float:
    if not vals:
        return float("nan")
    return float(sum(vals) / len(vals))


def write_manifests(
    out: Path,
    man: dict,
    synth_path: Path,
    keep: Set[str],
    glosses: List[str],
) -> Dict[str, int]:
    clips = man["clips"]
    sub = dict(man)
    sub["clips"] = [c for c in clips if c["gloss"] in keep]
    (out / "lexical_common.json").write_text(json.dumps(sub), encoding="utf-8")
    sm = json.loads(synth_path.read_text(encoding="utf-8"))
    ss = dict(sm)
    ss["clips"] = [c for c in sm["clips"] if c["gloss"] in keep]
    (out / "synth_common.json").write_text(json.dumps(ss), encoding="utf-8")
    (out / "glosses.json").write_text(json.dumps(glosses), encoding="utf-8")
    return dict(collections.Counter(c["split"] for c in sub["clips"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-train", type=int, default=8)
    ap.add_argument("--min-signers", type=int, default=3)
    ap.add_argument("--min-zipf", type=float, default=3.3)
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="Old zipf-only ranking (no ASL-LEX, no signer floor, original STOP).",
    )
    ap.add_argument("--synth", default="sign_to_speech/synth/synth_manifest_v2.json")
    ap.add_argument("--out-dir", default="sign_to_speech/dataset/common")
    ap.add_argument("--asl-lex", type=Path, default=ASL_LEX_CSV)
    ap.add_argument("--exclude-file", type=Path, default=None)
    ap.add_argument("--include-file", type=Path, default=None)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json",
    )
    ap.add_argument(
        "--evidence-run",
        type=Path,
        nargs="+",
        default=None,
        help="Run dir(s) with per_class_accuracy.json for prune ranking (does not rewrite glosses).",
    )
    ap.add_argument(
        "--prune-report",
        action="store_true",
        help="Write prune_candidates.{md,json} + exclude-file text; requires --evidence-run.",
    )
    ap.add_argument(
        "--ranked-glosses",
        type=Path,
        default=ROOT / "sign_to_speech" / "dataset" / "common_glosses_ranked.json",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    clips = man["clips"]
    train_clips = [c for c in clips if c.get("split") == "train"]
    train_by_gloss: Dict[str, List[dict]] = collections.defaultdict(list)
    for c in train_clips:
        train_by_gloss[c["gloss"]].append(c)
    train_counts = {g: len(v) for g, v in train_by_gloss.items()}

    out = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exclude = set(read_gloss_file(args.exclude_file))
    include = read_gloss_file(args.include_file)
    synth_path = ROOT / args.synth if not Path(args.synth).is_absolute() else Path(args.synth)

    # Prune-report-only path: do not rewrite the active word list.
    if args.prune_report:
        if not args.evidence_run:
            print("--prune-report requires --evidence-run", file=sys.stderr)
            return 2
        return write_prune_candidates(
            out_dir=out,
            evidence_runs=[Path(p) for p in args.evidence_run],
            lexical_clips=clips,
            ranked_path=Path(args.ranked_glosses),
            asl_lex_path=Path(args.asl_lex),
        )

    args_dict = {
        "n": args.n,
        "min_train": args.min_train,
        "min_signers": args.min_signers,
        "min_zipf": args.min_zipf,
        "legacy": bool(args.legacy),
        "exclude_file": str(args.exclude_file) if args.exclude_file else None,
        "include_file": str(args.include_file) if args.include_file else None,
        "asl_lex": str(args.asl_lex),
    }

    if args.legacy:
        stop = set(STOP_BASE)
        glosses, dropped = select_legacy(
            train_counts, n=args.n, min_train=args.min_train, stop=stop
        )
        # Filter exclude/include lightly for legacy reproducibility of ranking;
        # still honor exclude/include files when provided.
        glosses = [g for g in glosses if g not in exclude]
        for g in include:
            if g not in glosses and g in train_counts:
                glosses.append(g)
        glosses = glosses[: args.n]
        kept_rows = [
            {
                "gloss": g,
                "zipf": float(zipf_frequency(g, "en")),
                "asl_lex": None,
                "score": float(zipf_frequency(g, "en")),
                "train_clips": train_counts[g],
                "signers": count_train_signers(train_by_gloss[g]),
            }
            for g in glosses
        ]
        write_reports(out, kept_rows, dropped, args_dict=args_dict)
    else:
        asl_freq, asl_lemma = load_asl_lex(Path(args.asl_lex))
        kept_rows, dropped = select_v2(
            train_by_gloss,
            asl_freq,
            asl_lemma,
            n=args.n,
            min_train=args.min_train,
            min_signers=args.min_signers,
            min_zipf=args.min_zipf,
            stop=STOP,
            exclude=exclude,
            include=include,
        )
        glosses = [r["gloss"] for r in kept_rows]
        write_reports(out, kept_rows, dropped, args_dict=args_dict)

    keep = set(glosses)
    by = write_manifests(out, man, synth_path, keep, glosses)
    synth_n = len(json.loads((out / "synth_common.json").read_text(encoding="utf-8"))["clips"])
    print(len(glosses), "glosses; clips by split", by, "synth", synth_n)
    print(glosses[:40])
    print("wrote", out / "selection_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
