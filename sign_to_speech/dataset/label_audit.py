"""Score TRAIN clips for likely mislabels (CANDIDATES only; never auto-drop).

Given finished run dirs, score common-300 TRAIN clips and list cases where the
given label has low probability while another label is high-confidence, plus
near-duplicates of a different class. Default mode uses models that SAW the
clip (unsafe for auto-drop) and labels every flag as CANDIDATE.

--k-fold N: train N small fold models (signer-disjoint) via subprocess and
score each clip only with the fold that did not train on its signer.

Also writes per-class cross-source centroid disagreement (WLASL / MS-ASL / HF).

  venv/Scripts/python.exe -m sign_to_speech.dataset.label_audit \\
    --run-dir sign_to_speech/train/runs/some_run \\
    --out sign_to_speech/dataset/label_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    split_clips,
)
from sign_to_speech.train.eval_selective import load_run  # noqa: E402
from sign_to_speech.train.features_extra import expand_features  # noqa: E402

DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"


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
            logits, emb = model(x)
            logits = scaler(logits)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            emb_np = emb.cpu().numpy()
            for i, meta in enumerate(batch_meta):
                p = probs[i]
                yi = class_to_idx[meta["gloss"]]
                pred = int(p.argmax())
                rows.append(
                    {
                        "clip_id": meta["clip_id"],
                        "gloss": meta["gloss"],
                        "source": str(meta.get("source") or "unknown"),
                        "signer_id": meta.get("signer_id"),
                        "y": yi,
                        "pred": pred,
                        "pred_gloss": classes[pred],
                        "p_true": float(p[yi]),
                        "p_pred": float(p[pred]),
                        "embedding": emb_np[i].astype(np.float32),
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


def _flag_candidates(
    scored: Sequence[Dict[str, Any]],
    *,
    p_true_max: float = 0.05,
    p_pred_min: float = 0.5,
    dup_cosine: float = 0.97,
) -> List[Dict[str, Any]]:
    flags: List[Dict[str, Any]] = []
    by_id = {r["clip_id"]: r for r in scored}
    # Low true / high other.
    for r in scored:
        if r["p_true"] <= p_true_max and r["p_pred"] >= p_pred_min and r["pred"] != r["y"]:
            flags.append(
                {
                    "clip_id": r["clip_id"],
                    "gloss": r["gloss"],
                    "source": r["source"],
                    "reason": "low_true_high_other",
                    "p_true": r["p_true"],
                    "pred_gloss": r["pred_gloss"],
                    "p_pred": r["p_pred"],
                    "status": "CANDIDATE",
                    "note": (
                        "Scored by a model that may have trained on this clip; "
                        "do not auto-drop. Prefer --k-fold for safer candidates."
                    ),
                }
            )
    # Near-duplicates of a different class (embedding cosine).
    embs = np.stack([r["embedding"] for r in scored], 0)
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-8)
    embs_n = embs / norms
    # Sample pairwise within gloss groups is cheaper; do global top collisions lightly.
    # Compare each to nearest neighbor of a different class among a random subset.
    rng = np.random.default_rng(0)
    n = len(scored)
    if n >= 2:
        for i in range(n):
            # Compare to up to 256 random others.
            idx = rng.choice(n, size=min(256, n), replace=False)
            sims = embs_n[i] @ embs_n[idx].T
            order = np.argsort(-sims)
            for j in order[:5]:
                k = int(idx[j])
                if k == i:
                    continue
                if scored[k]["y"] == scored[i]["y"]:
                    continue
                if float(sims[j]) >= dup_cosine:
                    flags.append(
                        {
                            "clip_id": scored[i]["clip_id"],
                            "gloss": scored[i]["gloss"],
                            "source": scored[i]["source"],
                            "reason": "near_duplicate_other_class",
                            "other_clip_id": scored[k]["clip_id"],
                            "other_gloss": scored[k]["gloss"],
                            "cosine": float(sims[j]),
                            "status": "CANDIDATE",
                            "note": (
                                "Scored by a model that may have trained on this clip; "
                                "do not auto-drop."
                            ),
                        }
                    )
                    break
    return flags


def _cross_source_centroids(
    scored: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Per-class embedding centroid distance between sources."""
    by: Dict[str, Dict[str, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for r in scored:
        by[r["gloss"]][r["source"]].append(r["embedding"])
    out: Dict[str, Any] = {}
    for gloss, src_map in by.items():
        cents = {}
        for src, embs in src_map.items():
            if len(embs) < 2:
                continue
            m = np.mean(np.stack(embs, 0), 0)
            m = m / (np.linalg.norm(m) + 1e-8)
            cents[src] = m
        if len(cents) < 2:
            continue
        keys = sorted(cents)
        pairs = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                dist = float(1.0 - float(np.dot(cents[a], cents[b])))
                pairs.append({"a": a, "b": b, "cosine_distance": dist})
        out[gloss] = {
            "sources": {s: len(src_map[s]) for s in src_map},
            "pairs": pairs,
            "max_cosine_distance": max(p["cosine_distance"] for p in pairs),
        }
    return out


def _signer_folds(clips: Sequence[dict], k: int, seed: int = 42) -> List[List[str]]:
    """Return k lists of signer keys for held-out folds."""
    signers = sorted(
        {
            f"{c.get('source')}:{c.get('signer_id')}"
            for c in clips
            if c.get("split") == "train"
        }
    )
    rng = np.random.default_rng(seed)
    order = list(signers)
    rng.shuffle(order)
    folds = [[] for _ in range(k)]
    for i, s in enumerate(order):
        folds[i % k].append(s)
    return folds


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out", type=Path, default=ROOT / "sign_to_speech" / "dataset" / "label_audit.json")
    ap.add_argument("--drop-list-out", type=Path, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--k-fold", type=int, default=0, help="If >0, train fold models and OOF-score.")
    ap.add_argument("--fold-epochs", type=int, default=2)
    ap.add_argument("--fold-limit", type=int, default=200, help="Smoke-sized fold trains by default.")
    ap.add_argument("--all-words", action="store_true", help="Audit full manifest vocab (not only common).")
    args = ap.parse_args(list(argv) if argv is not None else None)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    clips_all = load_manifest(args.manifest)
    clips = filter_clips_with_features(clips_all, args.features_dir)
    train = [c for c in clips if c.get("split") == "train"]

    # Use first run for class inventory / feature_set.
    model, scaler, classes, payload = load_run(Path(args.run_dir[0]), device)
    feature_set = str(payload.get("_feature_set") or "base")
    class_to_idx = {g: i for i, g in enumerate(classes)}
    train = [c for c in train if c["gloss"] in class_to_idx]

    mode = "in_sample_CANDIDATE"
    fold_note = (
        "IMPORTANT: scores come from a model trained including these clips. "
        "All flags are CANDIDATES only."
    )
    scored: List[Dict[str, Any]] = []

    if int(args.k_fold) > 0:
        mode = "k_fold_oof"
        fold_note = (
            f"Each clip scored by a fold model that excluded its signer "
            f"(k={args.k_fold}). Still review before dropping."
        )
        folds = _signer_folds(train, int(args.k_fold))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        for fi, held in enumerate(folds):
            held_set = set(held)
            fold_train = [
                c
                for c in train
                if f"{c.get('source')}:{c.get('signer_id')}" not in held_set
            ]
            fold_score = [
                c
                for c in train
                if f"{c.get('source')}:{c.get('signer_id')}" in held_set
            ]
            if not fold_score or not fold_train:
                continue
            out_dir = ROOT / "sign_to_speech" / "train" / "runs" / f"label_audit_fold{fi}"
            # Write a tiny temporary manifest for the fold train (not modifying lexical manifests).
            man_path = out_dir / "fold_manifest.json"
            out_dir.mkdir(parents=True, exist_ok=True)
            # Keep val/test from original for the trainer; replace train with fold_train.
            by = split_clips(clips)
            fold_clips = fold_train + by.get("val", []) + by.get("test", [])
            man_path.write_text(
                json.dumps({"version": 1, "clips": fold_clips}), encoding="utf-8"
            )
            cmd = [
                sys.executable,
                "-m",
                "sign_to_speech.train.train",
                "--manifest",
                str(man_path),
                "--out-dir",
                str(out_dir),
                "--epochs",
                str(args.fold_epochs),
                "--limit",
                str(args.fold_limit),
                "--device",
                "cpu",
                "--num-workers",
                "0",
                "--skip-onnx",
                "--feature-set",
                feature_set,
            ]
            print("fold train:", subprocess.list2cmdline(cmd), flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT), env=env)
            if r.returncode != 0:
                print(f"fold {fi} failed", file=sys.stderr)
                return int(r.returncode)
            fm, fs, fc, fp = load_run(out_dir, device)
            scored.extend(
                _score_clips(
                    fm, fs, fold_score, {g: i for i, g in enumerate(fc)}, fc, device, feature_set
                )
            )
    else:
        # Ensemble mean of provided runs (still in-sample).
        all_rows: List[List[Dict[str, Any]]] = []
        for rd in args.run_dir:
            m, s, c, p = load_run(Path(rd), device)
            fs = str(p.get("_feature_set") or "base")
            all_rows.append(
                _score_clips(m, s, train, class_to_idx, classes, device, fs)
            )
        # Average p_true / embeddings across runs when multiple.
        by_clip: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rows in all_rows:
            for r in rows:
                by_clip[r["clip_id"]].append(r)
        for cid, rs in by_clip.items():
            emb = np.mean([r["embedding"] for r in rs], 0)
            scored.append(
                {
                    **{k: rs[0][k] for k in ("clip_id", "gloss", "source", "signer_id", "y", "pred", "pred_gloss")},
                    "p_true": float(np.mean([r["p_true"] for r in rs])),
                    "p_pred": float(np.mean([r["p_pred"] for r in rs])),
                    "embedding": emb.astype(np.float32),
                }
            )

    flags = _flag_candidates(scored)
    cross = _cross_source_centroids(scored)
    # Strip embeddings from saved scored (keep summary only).
    scored_slim = [
        {k: v for k, v in r.items() if k != "embedding"} for r in scored
    ]
    drop_ids = sorted({f["clip_id"] for f in flags})
    doc = {
        "version": 1,
        "mode": mode,
        "note": fold_note,
        "run_dirs": [str(p) for p in args.run_dir],
        "manifest": str(args.manifest),
        "num_train_scored": len(scored_slim),
        "num_candidates": len(flags),
        "candidates": flags,
        "cross_source_centroid_disagreement": cross,
        "drop_list_preview": drop_ids,
        "warning": (
            "Do not drop automatically. Pass reviewed ids to train.py --drop-list "
            "(train only)."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    drop_out = args.drop_list_out or args.out.with_name("label_audit_drop_list.json")
    drop_out.write_text(
        json.dumps(
            {
                "version": 1,
                "status": "CANDIDATES_ONLY",
                "dropped_clip_ids": drop_ids,
                "source_audit": str(args.out),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote", args.out)
    print("wrote", drop_out)
    print(f"candidates={len(flags)} scored={len(scored_slim)} mode={mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
