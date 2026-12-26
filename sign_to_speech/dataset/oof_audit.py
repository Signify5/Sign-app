"""Proper out-of-fold label audit (signer-/cluster-disjoint folds).

Trains K fold models via sign_to_speech.train.train_fast subprocesses and scores
each TRAIN clip only with the fold that never saw its group. Candidates only;
never auto-applied.

  venv/Scripts/python.exe -m sign_to_speech.dataset.oof_audit ^
    --manifest sign_to_speech/dataset/common741/lexical_741_holdout.json ^
    --extra-manifest sign_to_speech/dataset/common741/extra_kaggle_aslctrain_741.json ^
    --extra-features-dir sign_to_speech/landmarks/features_kaggle ^
    --synth-manifest sign_to_speech/dataset/common741/synth_common741.json ^
    --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    filter_clips_with_features,
    load_manifest,
    merge_extra_train_only,
    merge_synth_train_only,
    split_clips,
)
from sign_to_speech.train.eval_selective import load_run  # noqa: E402
from sign_to_speech.train.features_extra import expand_features  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parent / "oof_audit"
DEFAULT_LOOKALIKE = (
    Path(__file__).resolve().parent / "common741" / "lookalike_pairs.json"
)
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent / "common741" / "lexical_741_holdout.json"
)


# ---------------------------------------------------------------------------
# Group keys / folds
# ---------------------------------------------------------------------------


def _mean_feature_hash(path: str, decimals: int = 2) -> str:
    try:
        arr = np.load(path).astype(np.float32)
    except Exception:
        return "missing"
    flat = np.round(arr.mean(axis=0), decimals=decimals)
    blob = flat.tobytes()
    return hashlib.sha1(blob).hexdigest()[:12]


def group_key_for_clip(clip: dict, *, hash_decimals: int = 2) -> str:
    """Signer-disjoint key; hf_asl (null signer) uses near-dup hash cluster."""
    source = str(clip.get("source") or "unknown")
    sid = clip.get("signer_id")
    if sid is not None and str(sid).strip() not in ("", "None", "null"):
        return f"signer:{source}:{sid}"
    # Null signer: (source, gloss, rounded mean-feature hash).
    gloss = str(clip.get("gloss") or "")
    fp = str(clip.get("feature_path") or "")
    h = _mean_feature_hash(fp, decimals=hash_decimals) if fp else "nofeat"
    return f"cluster:{source}:{gloss}:{h}"


def build_groups(
    clips: Sequence[dict],
    *,
    hash_decimals: int = 2,
) -> Dict[str, List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for c in clips:
        groups[group_key_for_clip(c, hash_decimals=hash_decimals)].append(c)
    return dict(groups)


def assign_groups_to_folds(
    groups: Dict[str, List[dict]],
    k: int,
    *,
    seed: int = 42,
) -> List[List[str]]:
    """Assign groups to K folds; try to cover every class in every fold.

    Greedy: process groups largest-first; place each into the fold that most
    needs its rarest classes (or the smallest fold on ties).
    """
    k = max(1, int(k))
    rng = np.random.default_rng(seed)
    keys = list(groups.keys())
    rng.shuffle(keys)
    keys.sort(key=lambda g: -len(groups[g]))

    fold_keys: List[List[str]] = [[] for _ in range(k)]
    fold_n = [0] * k
    fold_class_counts: List[Counter] = [Counter() for _ in range(k)]
    all_classes = sorted({c["gloss"] for clips in groups.values() for c in clips})

    for gkey in keys:
        clips = groups[gkey]
        glosses = [c["gloss"] for c in clips]
        gcount = Counter(glosses)
        best_f = 0
        best_score = None
        for fi in range(k):
            # Prefer folds missing any of this group's classes.
            missing = sum(
                1 for gl in gcount if fold_class_counts[fi][gl] == 0
            )
            # Secondary: balance size.
            score = (-missing, fold_n[fi], rng.random())
            if best_score is None or score < best_score:
                best_score = score
                best_f = fi
        fold_keys[best_f].append(gkey)
        fold_n[best_f] += len(clips)
        fold_class_counts[best_f].update(glosses)

    # Coverage report helper stored as attribute for dry-run.
    assign_groups_to_folds.last_coverage = [  # type: ignore[attr-defined]
        {
            "fold": i,
            "n_groups": len(fold_keys[i]),
            "n_clips": fold_n[i],
            "n_classes": len(fold_class_counts[i]),
            "missing_classes": sorted(
                set(all_classes) - set(fold_class_counts[i].keys())
            ),
        }
        for i in range(k)
    ]
    return fold_keys


def folds_disjoint_by_group(
    fold_keys: Sequence[Sequence[str]],
) -> bool:
    seen: Set[str] = set()
    for keys in fold_keys:
        for k in keys:
            if k in seen:
                return False
            seen.add(k)
    return True


# ---------------------------------------------------------------------------
# Scoring / candidates
# ---------------------------------------------------------------------------


def _score_clips(
    model: torch.nn.Module,
    scaler,
    clips: Sequence[dict],
    class_to_idx: Dict[str, int],
    classes: Sequence[str],
    device: torch.device,
    feature_set: str,
    *,
    batch_size: int = 64,
    fold_id: int = 0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        batch_x: List[np.ndarray] = []
        batch_meta: List[dict] = []

        def flush() -> None:
            nonlocal batch_x, batch_meta
            if not batch_x:
                return
            x = torch.from_numpy(np.stack(batch_x, 0)).to(device)
            logits, _ = model(x)
            logits = scaler(logits)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            for i, meta in enumerate(batch_meta):
                p = probs[i]
                gloss = meta["gloss"]
                if gloss not in class_to_idx:
                    continue
                yi = class_to_idx[gloss]
                order = np.argsort(-p)
                pred = int(order[0])
                second = int(order[1]) if len(order) > 1 else pred
                top3 = [
                    {"gloss": classes[int(j)], "p": float(p[int(j)])}
                    for j in order[:3]
                ]
                rows.append(
                    {
                        "clip_id": meta["clip_id"],
                        "gloss": gloss,
                        "source": str(meta.get("source") or "unknown"),
                        "signer_id": meta.get("signer_id"),
                        "group_key": meta.get("_group_key"),
                        "fold": fold_id,
                        "y": yi,
                        "pred": pred,
                        "pred_gloss": classes[pred],
                        "p_true": float(p[yi]),
                        "p_pred": float(p[pred]),
                        "margin": float(p[pred] - p[second]),
                        "top3": top3,
                    }
                )
            batch_x, batch_meta = [], []

        for c in clips:
            if c["gloss"] not in class_to_idx:
                continue
            feats = np.load(c["feature_path"]).astype(np.float32)
            feats = expand_features(feats, feature_set)
            batch_x.append(feats)
            batch_meta.append(c)
            if len(batch_x) >= batch_size:
                flush()
        flush()
    return rows


def _load_lookalike_set(path: Path) -> Set[Tuple[str, str]]:
    if not path.is_file():
        return set()
    doc = json.loads(path.read_text(encoding="utf-8"))
    pairs: Set[Tuple[str, str]] = set()
    for p in doc.get("pairs", []):
        a, b = str(p.get("a") or ""), str(p.get("b") or "")
        if a and b:
            pairs.add((a, b) if a <= b else (b, a))
    return pairs


def _is_lookalike(a: str, b: str, pairs: Set[Tuple[str, str]]) -> bool:
    key = (a, b) if a <= b else (b, a)
    return key in pairs


def flag_candidates(
    scored: Sequence[Dict[str, Any]],
    *,
    p_true_max: float = 0.05,
    p_other_min: float = 0.5,
    lookalike_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> List[Dict[str, Any]]:
    lookalike_pairs = lookalike_pairs or set()
    # Per-gloss per-source accuracy for cross-source disagreement.
    by_gloss_src: Dict[str, Dict[str, List[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in scored:
        ok = r["pred"] == r["y"]
        by_gloss_src[r["gloss"]][r["source"]].append(ok)

    src_acc: Dict[str, Dict[str, float]] = {}
    for gloss, smap in by_gloss_src.items():
        src_acc[gloss] = {
            s: (sum(v) / len(v) if v else 0.0) for s, v in smap.items()
        }

    flags: List[Dict[str, Any]] = []
    for r in scored:
        reasons: List[str] = []
        if r["p_true"] < p_true_max and r["p_pred"] > p_other_min and r["pred"] != r["y"]:
            reasons.append("low_true_high_other")
        # Cross-source: this source's accuracy on the gloss is much worse than
        # the best other source, and this clip is wrong with high conf.
        acc_map = src_acc.get(r["gloss"], {})
        if len(acc_map) >= 2 and r["pred"] != r["y"] and r["p_pred"] > 0.5:
            this_acc = acc_map.get(r["source"], 0.0)
            other_best = max(
                (a for s, a in acc_map.items() if s != r["source"]), default=0.0
            )
            if other_best - this_acc >= 0.25 and this_acc < 0.5:
                reasons.append("cross_source_disagreement")
        if not reasons:
            continue
        lookalike = _is_lookalike(r["gloss"], r["pred_gloss"], lookalike_pairs)
        if lookalike:
            reasons.append("lookalike")
        flags.append(
            {
                "clip_id": r["clip_id"],
                "gloss": r["gloss"],
                "predicted_gloss": r["pred_gloss"],
                "source": r["source"],
                "signer_id": r.get("signer_id"),
                "p_true": r["p_true"],
                "p_pred": r["p_pred"],
                "margin": r["margin"],
                "reason": "+".join(reasons),
                "lookalike": lookalike,
                "status": "CANDIDATE",
                "fold": r.get("fold"),
            }
        )
    return flags


def build_summary(
    scored: Sequence[Dict[str, Any]],
    flags: Sequence[Dict[str, Any]],
    *,
    lookalike_pairs: Set[Tuple[str, str]],
) -> str:
    n = len(scored)
    by_src = Counter(r["source"] for r in scored)
    flag_by_src = Counter(f["source"] for f in flags)
    flag_by_gloss = Counter(f["gloss"] for f in flags)
    lookalike_n = sum(1 for f in flags if f.get("lookalike"))
    lines = [
        "# OOF label audit summary",
        "",
        f"Scored train clips: {n}",
        f"Candidates: {len(flags)} (lookalike-tagged: {lookalike_n})",
        "",
        "## Per-source flag rate",
        "",
        "| source | scored | flagged | rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for src in sorted(by_src):
        s = by_src[src]
        f = flag_by_src.get(src, 0)
        rate = f / s if s else 0.0
        lines.append(f"| {src} | {s} | {f} | {rate:.4f} |")
    lines.extend(["", "## Top flagged glosses", "", "| gloss | flags |", "| --- | ---: |"])
    for gloss, cnt in flag_by_gloss.most_common(40):
        lines.append(f"| {gloss} | {cnt} |")
    # Look-alike pair breakdown.
    pair_counts: Counter = Counter()
    for f in flags:
        if not f.get("lookalike"):
            continue
        a, b = f["gloss"], f["predicted_gloss"]
        key = f"{a}|{b}" if a <= b else f"{b}|{a}"
        pair_counts[key] += 1
    lines.extend(
        [
            "",
            "## Look-alike pair breakdown",
            "",
            "Flags whose predicted gloss is a known look-alike are usually",
            "hard-but-correct, not mislabels.",
            "",
            "| pair | flags |",
            "| --- | ---: |",
        ]
    )
    for pair, cnt in pair_counts.most_common(40):
        lines.append(f"| {pair} | {cnt} |")
    if not pair_counts:
        lines.append("| (none) | 0 |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fold train command
# ---------------------------------------------------------------------------


def build_fold_train_cmd(
    *,
    python: str,
    fold_manifest: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> List[str]:
    cmd = [
        python,
        "-m",
        "sign_to_speech.train.train_fast",
        "--manifest",
        str(fold_manifest),
        "--out-dir",
        str(out_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--arch",
        str(args.arch),
        "--feature-set",
        str(args.feature_set),
        "--aug-level",
        str(args.aug_level),
        "--seed",
        str(args.seed),
        "--device",
        str(args.device),
        "--skip-onnx",
    ]
    if args.two_stage:
        cmd.append("--two-stage")
    if args.source_balance:
        cmd.append("--source-balance")
    if args.synth_manifest is not None:
        cmd.extend(
            ["--synth-manifest", str(args.synth_manifest), "--synth-weight", str(args.synth_weight)]
        )
    # Extra manifests already merged into fold_manifest with feature_path set.
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def write_fold_manifest(
    path: Path,
    *,
    train_clips: Sequence[dict],
    val_clips: Sequence[dict],
    test_clips: Sequence[dict],
) -> None:
    """Write a manifest train_fast can load; preserves explicit feature_path."""
    clips = []
    for c in train_clips:
        row = dict(c)
        row["split"] = "train"
        clips.append(row)
    for c in val_clips:
        row = dict(c)
        row["split"] = "val"
        clips.append(row)
    for c in test_clips:
        row = dict(c)
        row["split"] = "test"
        clips.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "kind": "oof_fold", "clips": clips}, indent=2) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--extra-manifest",
        type=Path,
        nargs="*",
        default=None,
        help="Zero or more extra train-only manifests (list).",
    )
    ap.add_argument("--extra-features-dir", type=Path, default=None)
    ap.add_argument("--synth-manifest", type=Path, default=None)
    ap.add_argument("--synth-weight", type=float, default=0.5)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25, help="Epochs per fold.")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--arch", type=str, default="gru_large")
    ap.add_argument("--feature-set", type=str, default="vel_geo")
    ap.add_argument("--aug-level", type=int, default=1)
    ap.add_argument("--two-stage", action="store_true", default=True)
    ap.add_argument("--no-two-stage", action="store_false", dest="two_stage")
    ap.add_argument("--source-balance", action="store_true", default=True)
    ap.add_argument("--no-source-balance", action="store_false", dest="source_balance")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="Smoke cap on train clips.")
    ap.add_argument("--lookalike-pairs", type=Path, default=DEFAULT_LOOKALIKE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-batch-size", type=int, default=64)
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    clips_all = load_manifest(args.manifest)
    clips = filter_clips_with_features(clips_all, args.features_dir)
    by = split_clips(clips)
    train_main = list(by.get("train", []))
    val_clips = list(by.get("val", []))
    test_clips = list(by.get("test", []))

    extras: List[dict] = []
    extra_paths = list(args.extra_manifest or [])
    for em in extra_paths:
        extra_all = load_manifest(em)
        feat_dir = (
            args.extra_features_dir
            if args.extra_features_dir is not None
            else args.features_dir
        )
        extras.extend(filter_clips_with_features(extra_all, feat_dir))

    synth: List[dict] = []
    if args.synth_manifest is not None:
        synth_all = load_manifest(args.synth_manifest)
        synth = filter_clips_with_features(synth_all, args.features_dir)

    # Pool of train clips that participate in folds (main + extras). Synth is
    # always added to every fold train set and never OOF-scored.
    fold_pool = list(train_main) + [
        {**c, "split": "train"} for c in extras
    ]
    if args.limit is not None and args.limit < len(fold_pool):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(fold_pool), size=int(args.limit), replace=False)
        fold_pool = [fold_pool[i] for i in sorted(idx.tolist())]

    groups = build_groups(fold_pool)
    fold_keys = assign_groups_to_folds(groups, args.k, seed=args.seed)
    coverage = getattr(assign_groups_to_folds, "last_coverage", [])

    group_of = {}
    for gkey, gclips in groups.items():
        for c in gclips:
            c["_group_key"] = gkey
            group_of[c["clip_id"]] = gkey

    # Clips to score: main-manifest train only (still in fold_pool after limit).
    main_ids = {c["clip_id"] for c in train_main}
    score_pool = [c for c in fold_pool if c["clip_id"] in main_ids]

    if args.dry_run:
        print(f"manifest={args.manifest}")
        print(f"train_main={len(train_main)} extras={len(extras)} synth={len(synth)}")
        print(f"fold_pool={len(fold_pool)} groups={len(groups)} k={args.k}")
        print(f"score_pool={len(score_pool)} val={len(val_clips)} test={len(test_clips)}")
        for row in coverage:
            miss = row["missing_classes"]
            print(
                f"  fold {row['fold']}: groups={row['n_groups']} clips={row['n_clips']} "
                f"classes={row['n_classes']} missing={len(miss)}"
            )
        for fi, keys in enumerate(fold_keys):
            held = [c for c in fold_pool if c.get("_group_key") in set(keys)]
            train_f = [c for c in fold_pool if c.get("_group_key") not in set(keys)]
            train_f = train_f + [{**c, "split": "train"} for c in synth]
            fold_out = out_dir / f"fold{fi}"
            man = fold_out / "fold_manifest.json"
            cmd = build_fold_train_cmd(
                python=sys.executable,
                fold_manifest=man,
                out_dir=fold_out,
                args=args,
            )
            print(f"fold{fi}: holdout_clips={len(held)} train_clips={len(train_f)}")
            print(" ", subprocess.list2cmdline(cmd))
        return 0

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )

    all_scored: List[Dict[str, Any]] = []
    for fi, keys in enumerate(fold_keys):
        held_set = set(keys)
        held_clips = [c for c in score_pool if c.get("_group_key") in held_set]
        train_clips = [
            c for c in fold_pool if c.get("_group_key") not in held_set
        ]
        # Synth into every fold train.
        train_clips = merge_synth_train_only(train_clips, synth) if synth else train_clips

        fold_out = out_dir / f"fold{fi}"
        fold_out.mkdir(parents=True, exist_ok=True)
        model_pt = fold_out / "model.pt"
        man_path = fold_out / "fold_manifest.json"

        if not model_pt.is_file():
            write_fold_manifest(
                man_path,
                train_clips=train_clips,
                val_clips=val_clips,
                test_clips=test_clips,
            )
            cmd = build_fold_train_cmd(
                python=sys.executable,
                fold_manifest=man_path,
                out_dir=fold_out,
                args=args,
            )
            print("fold train:", subprocess.list2cmdline(cmd), flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT), env=env)
            if r.returncode != 0:
                print(f"fold {fi} failed rc={r.returncode}", file=sys.stderr)
                return int(r.returncode)
        else:
            print(f"fold {fi}: resume skip (found {model_pt})", flush=True)

        if not held_clips:
            continue
        model, scaler, classes, payload = load_run(fold_out, device)
        feature_set = str(payload.get("_feature_set") or args.feature_set)
        class_to_idx = {g: i for i, g in enumerate(classes)}
        scored = _score_clips(
            model,
            scaler,
            held_clips,
            class_to_idx,
            classes,
            device,
            feature_set,
            batch_size=args.score_batch_size,
            fold_id=fi,
        )
        all_scored.extend(scored)
        # Free GPU.
        del model, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    lookalike = _load_lookalike_set(Path(args.lookalike_pairs))
    flags = flag_candidates(all_scored, lookalike_pairs=lookalike)
    summary_md = build_summary(all_scored, flags, lookalike_pairs=lookalike)

    scores_path = out_dir / "oof_scores.json"
    cand_path = out_dir / "oof_candidates.json"
    summary_path = out_dir / "oof_summary.md"
    drop_path = out_dir / "oof_drop_candidates.json"

    scores_path.write_text(
        json.dumps(
            {
                "version": 1,
                "k": args.k,
                "manifest": str(args.manifest),
                "num_scored": len(all_scored),
                "clips": all_scored,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    cand_path.write_text(
        json.dumps(
            {
                "version": 1,
                "status": "CANDIDATES_ONLY",
                "note": "Review required. Do not auto-drop.",
                "num_candidates": len(flags),
                "candidates": flags,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(summary_md, encoding="utf-8")

    drop_ids = sorted({f["clip_id"] for f in flags if not f.get("lookalike")})
    drop_doc = {
        "version": 1,
        "status": "REVIEW_REQUIRED",
        "header": (
            "OOF drop CANDIDATES only. NEVER applied automatically. "
            "Human review of contact sheets required before union with "
            "hf_drop_list.json / any --drop-list."
        ),
        "threshold": None,
        "threshold_source": "oof_audit_candidates",
        "distance": "oof_p_true_and_cross_source",
        "num_dropped": len(drop_ids),
        "dropped_clip_ids": drop_ids,
        "source_audit": str(cand_path),
        "note": (
            "Lookalike-tagged flags excluded from this preview list; they are "
            "usually hard-but-correct. Full candidate list is oof_candidates.json."
        ),
    }
    drop_path.write_text(json.dumps(drop_doc, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {scores_path}")
    print(f"wrote {cand_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {drop_path}")
    print(f"scored={len(all_scored)} candidates={len(flags)} drop_preview={len(drop_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
