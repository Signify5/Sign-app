"""Near-duplicate guard for hf_asl landmark features vs val/test.

Run AFTER landmark extraction. For each hf_asl feature (64, 92), find the
nearest val/test feature by cosine distance on the flattened vector (torch,
GPU when available, batched). Mark near-duplicates under a threshold chosen
from the distribution of nearest distances between known-different TRAIN
clips (default: 1st percentile of that distribution).

Writes:
  --out-drop-list   JSON honored by build_index.py --drop-list
  --out-report      short stats (markdown + json sibling)

Does not modify videos or feature files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "lexical_manifest.json"
DEFAULT_FEATURES = ROOT / "sign_to_speech" / "landmarks" / "features"
DEFAULT_DROP = Path(__file__).resolve().parent / "hf_asl_near_dup_drop_list.json"
DEFAULT_REPORT = Path(__file__).resolve().parent / "hf_asl_near_dup_report.json"

FEAT_FLAT = 64 * 92  # sts_landmarks_v1


def _load_manifest(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("clips", []))


def _feature_path(clip: dict, features_dir: Path) -> Optional[Path]:
    raw = clip.get("feature_path")
    if raw:
        p = Path(str(raw))
        if p.is_file():
            return p
        alt = ROOT / str(raw)
        if alt.is_file():
            return alt
    p = features_dir / f"{clip['clip_id']}.npy"
    return p if p.is_file() else None


def _load_feature(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.shape != (64, 92):
        raise ValueError(f"expected (64, 92), got {arr.shape} at {path}")
    flat = arr.astype(np.float32).reshape(-1)
    # Cosine distance needs a non-zero norm; keep zeros as zeros.
    return flat


def _stack_features(
    clips: Sequence[dict],
    features_dir: Path,
) -> Tuple[List[dict], np.ndarray]:
    kept: List[dict] = []
    vecs: List[np.ndarray] = []
    for c in clips:
        fp = _feature_path(c, features_dir)
        if fp is None:
            continue
        try:
            vecs.append(_load_feature(fp))
        except (OSError, ValueError):
            continue
        kept.append(c)
    if not vecs:
        return [], np.zeros((0, FEAT_FLAT), dtype=np.float32)
    return kept, np.stack(vecs, axis=0)


def _l2_normalize(x: "torch.Tensor", eps: float = 1e-8) -> "torch.Tensor":
    import torch

    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(eps)
    return x / norms


def pairwise_min_cosine_distance(
    query: np.ndarray,
    gallery: np.ndarray,
    *,
    batch_size: int = 512,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each query row, min cosine distance to gallery and argmin index.

    cosine_distance = 1 - cosine_similarity.
    """
    import torch

    if query.size == 0 or gallery.size == 0:
        n = query.shape[0]
        return (
            np.full(n, np.nan, dtype=np.float32),
            np.full(n, -1, dtype=np.int64),
        )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    g = torch.from_numpy(gallery).to(device=device, dtype=torch.float32)
    g = _l2_normalize(g)

    min_dist = np.empty(query.shape[0], dtype=np.float32)
    min_idx = np.empty(query.shape[0], dtype=np.int64)

    for start in range(0, query.shape[0], batch_size):
        end = min(start + batch_size, query.shape[0])
        q = torch.from_numpy(query[start:end]).to(device=device, dtype=torch.float32)
        q = _l2_normalize(q)
        # (bq, g)
        sim = q @ g.T
        dist = 1.0 - sim
        vals, idxs = torch.min(dist, dim=1)
        min_dist[start:end] = vals.detach().cpu().numpy()
        min_idx[start:end] = idxs.detach().cpu().numpy()

    return min_dist, min_idx


def known_different_nn_distances(
    train_clips: Sequence[dict],
    train_feats: np.ndarray,
    *,
    max_queries: int = 2000,
    batch_size: int = 256,
    seed: int = 42,
    device: Optional[str] = None,
) -> np.ndarray:
    """Nearest cosine distance from each sampled train clip to a DIFFERENT gloss."""
    import torch

    n = len(train_clips)
    if n < 2:
        return np.array([], dtype=np.float32)

    glosses = np.array([c["gloss"] for c in train_clips], dtype=object)
    rng = np.random.RandomState(seed)
    order = np.arange(n)
    rng.shuffle(order)
    order = order[: min(max_queries, n)]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    g = torch.from_numpy(train_feats).to(device=device, dtype=torch.float32)
    g = _l2_normalize(g)

    out: List[float] = []
    for start in range(0, len(order), batch_size):
        batch_ids = order[start:start + batch_size]
        q = g[torch.as_tensor(batch_ids, device=device)]
        sim = q @ g.T
        dist = 1.0 - sim
        # Mask same index and same gloss.
        for row, qi in enumerate(batch_ids):
            drow = dist[row].detach().cpu().numpy()
            same = glosses == glosses[qi]
            drow = drow.copy()
            drow[same] = np.inf
            drow[qi] = np.inf
            m = float(np.min(drow))
            if math.isfinite(m):
                out.append(m)
    return np.asarray(out, dtype=np.float32)


def choose_threshold(nn_dists: np.ndarray, percentile: float = 1.0) -> float:
    """Default threshold: low percentile of known-different train NN distances.

    hf_asl clips closer to a val/test feature than this are treated as
    near-duplicates (suspicious leakage). Documented in the report.
    """
    if nn_dists.size == 0:
        # Conservative fallback when calibration is impossible.
        return 0.02
    return float(np.percentile(nn_dists, percentile))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-drop-list", type=Path, default=DEFAULT_DROP)
    ap.add_argument("--out-report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Cosine-distance cutoff. Default: 1st percentile of known-"
        "different train nearest-neighbor distances.",
    )
    ap.add_argument("--percentile", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--calib-max-queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="torch device (default: cuda if available else cpu).",
    )
    args = ap.parse_args()

    clips = _load_manifest(args.manifest)
    hf = [c for c in clips if c.get("source") == "hf_asl"]
    val_test = [c for c in clips if c.get("split") in ("val", "test")]
    train = [c for c in clips if c.get("split") == "train" and c.get("source") != "hf_asl"]

    hf_kept, hf_feats = _stack_features(hf, args.features_dir)
    vt_kept, vt_feats = _stack_features(val_test, args.features_dir)
    tr_kept, tr_feats = _stack_features(train, args.features_dir)

    report: Dict[str, Any] = {
        "version": 1,
        "manifest": str(args.manifest),
        "features_dir": str(args.features_dir),
        "hf_asl_clips_in_manifest": len(hf),
        "hf_asl_with_features": len(hf_kept),
        "val_test_clips_in_manifest": len(val_test),
        "val_test_with_features": len(vt_kept),
        "train_non_hf_with_features": len(tr_kept),
    }

    if not hf_kept:
        report["status"] = "no_hf_asl_features"
        report["note"] = (
            "No hf_asl (64,92) features found. Run landmark extraction first, "
            "then re-run this script."
        )
        drop_payload = {
            "version": 1,
            "threshold": None,
            "dropped_clip_ids": [],
            "details": [],
            "note": report["note"],
        }
        args.out_drop_list.write_text(
            json.dumps(drop_payload, indent=2) + "\n", encoding="utf-8"
        )
        args.out_report.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(report["note"])
        print(f"wrote empty drop list {args.out_drop_list}")
        return

    if not vt_kept:
        report["status"] = "no_val_test_features"
        report["note"] = "No val/test features available; nothing to compare against."
        drop_payload = {
            "version": 1,
            "threshold": None,
            "dropped_clip_ids": [],
            "details": [],
            "note": report["note"],
        }
        args.out_drop_list.write_text(
            json.dumps(drop_payload, indent=2) + "\n", encoding="utf-8"
        )
        args.out_report.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(report["note"])
        return

    calib = known_different_nn_distances(
        tr_kept,
        tr_feats,
        max_queries=args.calib_max_queries,
        batch_size=min(args.batch_size, 256),
        seed=args.seed,
        device=args.device,
    )
    if args.threshold is not None:
        threshold = float(args.threshold)
        threshold_source = "cli"
    else:
        threshold = choose_threshold(calib, percentile=args.percentile)
        threshold_source = (
            f"percentile_{args.percentile}_of_known_different_train_nn"
        )

    min_dist, min_idx = pairwise_min_cosine_distance(
        hf_feats,
        vt_feats,
        batch_size=args.batch_size,
        device=args.device,
    )

    details: List[Dict[str, Any]] = []
    dropped_ids: List[str] = []
    for i, clip in enumerate(hf_kept):
        d = float(min_dist[i])
        j = int(min_idx[i])
        match = vt_kept[j] if 0 <= j < len(vt_kept) else None
        is_dup = bool(d < threshold)
        row = {
            "clip_id": clip["clip_id"],
            "gloss": clip["gloss"],
            "nearest_val_test_clip_id": match["clip_id"] if match else None,
            "nearest_val_test_gloss": match["gloss"] if match else None,
            "nearest_val_test_split": match["split"] if match else None,
            "cosine_distance": d,
            "near_duplicate": is_dup,
        }
        details.append(row)
        if is_dup:
            dropped_ids.append(clip["clip_id"])

    drop_payload = {
        "version": 1,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "distance": "cosine_distance_on_flattened_64x92",
        "num_dropped": len(dropped_ids),
        "dropped_clip_ids": sorted(dropped_ids),
        "details": [d for d in details if d["near_duplicate"]],
    }
    args.out_drop_list.parent.mkdir(parents=True, exist_ok=True)
    args.out_drop_list.write_text(
        json.dumps(drop_payload, indent=2) + "\n", encoding="utf-8"
    )

    report.update({
        "status": "ok",
        "threshold": threshold,
        "threshold_source": threshold_source,
        "calib_nn_count": int(calib.size),
        "calib_nn_min": float(calib.min()) if calib.size else None,
        "calib_nn_p1": float(np.percentile(calib, 1)) if calib.size else None,
        "calib_nn_p5": float(np.percentile(calib, 5)) if calib.size else None,
        "calib_nn_median": float(np.median(calib)) if calib.size else None,
        "hf_to_val_test_dist_min": float(np.nanmin(min_dist)),
        "hf_to_val_test_dist_median": float(np.nanmedian(min_dist)),
        "num_near_duplicates": len(dropped_ids),
        "drop_list_path": str(args.out_drop_list),
        "threshold_choice_note": (
            "Threshold defaults to the "
            f"{args.percentile}th percentile of nearest cosine distances "
            "between train clips of different glosses. An hf_asl clip whose "
            "nearest val/test distance is below that is marked near-duplicate "
            "(closer than almost all known-different train pairs)."
        ),
    })
    args.out_report.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    md_path = args.out_report.with_suffix(".md")
    md_lines = [
        "# hf_asl near-duplicate landmark report",
        "",
        f"- hf_asl with features: {report['hf_asl_with_features']} / "
        f"{report['hf_asl_clips_in_manifest']}",
        f"- val/test with features: {report['val_test_with_features']}",
        f"- threshold: {threshold:.6f} ({threshold_source})",
        f"- near-duplicates dropped: {len(dropped_ids)}",
        f"- calib known-different NN median: {report.get('calib_nn_median')}",
        "",
        report["threshold_choice_note"],
        "",
        f"Drop list: `{args.out_drop_list.as_posix()}` "
        "(pass to `build_index.py --drop-list`).",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(
        f"hf_asl features={len(hf_kept)} val/test={len(vt_kept)} "
        f"threshold={threshold:.6f} near_dups={len(dropped_ids)} "
        f"device={args.device or ('cuda' if __import__('torch').cuda.is_available() else 'cpu')}"
    )
    print(f"wrote {args.out_drop_list}")
    print(f"wrote {args.out_report}")


if __name__ == "__main__":
    main()
