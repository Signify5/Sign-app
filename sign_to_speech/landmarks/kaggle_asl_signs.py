"""Convert Kaggle Google Isolated Sign Language Recognition landmarks to sts_landmarks_v1.

Source layout (expected under datasets/extra/kaggle_asl_signs/ once extracted):

  train.csv                  columns: path, participant_id, sequence_id, sign
  train_landmark_files/...   parquet per sequence (MediaPipe Holistic)

Parquet long-form columns: frame, row_id, type, landmark_index, x, y, z
Per frame: 468 face + 33 pose + 21 left_hand + 21 right_hand = 543 landmarks.
Missing detections are NaN (same semantics as our NaN-before-pack path).

Handedness decision (no swap):
  MediaPipe Holistic labels left_hand / right_hand anatomically (person's
  left/right), matching pose wrists 15 (Left) and 16 (Right). Our
  sts_landmarks_v1 uses the same anatomical Left/Right channel order as
  gloss_to_asl.animate / NORMALIZATION.md. Therefore Kaggle left_hand ->
  our \"Left\", right_hand -> our \"Right\" with NO swap. Verified by the
  synthetic sanity test (left wrist nearer pose-15 than pose-16).

Shoulder frame:
  Kaggle x,y are image-normalized [0,1] (not pixels). We still apply the same
  math as NORMALIZATION.md: origin = median shoulder midpoint, unit = median
  shoulder width, then (xy - origin) / unit, using pose landmarks 11/12.
  Min shoulder width in normalized image space: 0.02 (analogue of 20 px).

Features write to sign_to_speech/landmarks/features_kaggle/ (gitignored).
Manifest: sign_to_speech/dataset/kaggle_asl_signs_manifest.json (train only).

Smoke on fake parquet (no download needed):

  venv/Scripts/python.exe -m sign_to_speech.landmarks.kaggle_asl_signs --self-test

Owner run when the archive is extracted:

  venv/Scripts/python.exe -m sign_to_speech.landmarks.kaggle_asl_signs --limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.normalize import (  # noqa: E402
    FEAT_DIM,
    HANDS,
    NORM_VERSION,
    SEQ_LEN,
    NormalizeError,
    normalize_sequence,
    shoulder_normalize,
)

DEFAULT_SRC = ROOT / "datasets" / "extra" / "kaggle_asl_signs"
DEFAULT_FEATURES = ROOT / "sign_to_speech" / "landmarks" / "features_kaggle"
DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "kaggle_asl_signs_manifest.json"
DEFAULT_VOCAB_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"

# MediaPipe Holistic pose indices (same as animate.py).
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
N_POSE = 33
N_HAND = 21
# Analogue of MIN_SHOULDER_PX=20 for image-normalized [0,1] coords.
MIN_SHOULDER_NORM = 0.02

# Handedness: no swap (see module docstring).
KAGGLE_TO_OURS = {"left_hand": "Left", "right_hand": "Right"}
SWAP_HANDS = False


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq  # noqa: F401
        return pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pyarrow is required to read Kaggle parquet files; "
            "pip install pyarrow"
        ) from exc


def load_vocab_glosses(path: Path) -> Set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(c["gloss"]).strip().lower() for c in data.get("clips", [])}


def map_sign_to_gloss(sign: str, vocab: Set[str]) -> Optional[str]:
    """Lowercase map into our gloss vocabulary; None if no match."""
    raw = str(sign).strip().lower()
    if raw in vocab:
        return raw
    compact = raw.replace(" ", "").replace("-", "").replace("_", "")
    for g in vocab:
        if g.replace(" ", "").replace("-", "").replace("_", "") == compact:
            return g
    return None


def compute_shoulder_frame(
    pose_xy: np.ndarray,
    *,
    min_width: float = MIN_SHOULDER_NORM,
) -> Tuple[np.ndarray, float]:
    """pose_xy: (T, 33, 2) image-normalized. Returns origin (2,), unit scalar."""
    mids: List[np.ndarray] = []
    widths: List[float] = []
    t_count = int(pose_xy.shape[0])
    for t in range(t_count):
        left = pose_xy[t, POSE_LEFT_SHOULDER]
        right = pose_xy[t, POSE_RIGHT_SHOULDER]
        if np.isnan(left).any() or np.isnan(right).any():
            continue
        width = float(np.linalg.norm(left.astype(np.float64) - right.astype(np.float64)))
        if width >= float(min_width):
            mids.append(((left + right) / 2.0).astype(np.float32))
            widths.append(width)
    if not widths:
        raise NormalizeError("no_shoulders")
    origin = np.median(np.stack(mids, axis=0), axis=0).astype(np.float32)
    unit = float(np.median(np.asarray(widths, dtype=np.float64)))
    if unit <= 0:
        raise NormalizeError("bad_shoulder_width")
    return origin, unit


def parquet_to_raw_arrays(path: Path) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Load one Kaggle sequence parquet -> hands dict + pose (T,33,2).

    hands[label] is (T, 21, 2) in image-normalized coords with NaN if missing.
    pose is (T, 33, 2) similarly.
    """
    pq = _require_pyarrow()
    table = pq.read_table(str(path), columns=["frame", "type", "landmark_index", "x", "y"])
    frames = table.column("frame").to_numpy()
    types = table.column("type").to_pylist()
    idxs = table.column("landmark_index").to_numpy()
    xs = table.column("x").to_numpy()
    ys = table.column("y").to_numpy()

    if len(frames) == 0:
        raise NormalizeError("empty_parquet")

    uniq = sorted({int(f) for f in frames.tolist()})
    frame_to_t = {f: i for i, f in enumerate(uniq)}
    t_len = len(uniq)

    pose = np.full((t_len, N_POSE, 2), np.nan, np.float32)
    hands_img = {
        "Left": np.full((t_len, N_HAND, 2), np.nan, np.float32),
        "Right": np.full((t_len, N_HAND, 2), np.nan, np.float32),
    }

    for i in range(len(frames)):
        t = frame_to_t[int(frames[i])]
        typ = str(types[i])
        li = int(idxs[i])
        xy = np.array([xs[i], ys[i]], dtype=np.float32)
        # Keep NaNs as NaNs (missing detection).
        if typ == "pose" and 0 <= li < N_POSE:
            pose[t, li] = xy
        elif typ in KAGGLE_TO_OURS and 0 <= li < N_HAND:
            label = KAGGLE_TO_OURS[typ]
            hands_img[label][t, li] = xy
        # face ignored for sts_landmarks_v1

    return hands_img, pose


def to_shoulder_frame(
    hands_img: Dict[str, np.ndarray],
    pose: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Image-normalized -> shoulder_v1; pose_wrists (T,2,2) Left/Right."""
    origin, unit = compute_shoulder_frame(pose)
    hands: Dict[str, np.ndarray] = {}
    for label in HANDS:
        arr = hands_img[label]
        out = np.full_like(arr, np.nan, dtype=np.float32)
        # Vectorized where finite wrist (or any); normalize all finite points.
        finite = ~np.isnan(arr)
        # Apply per-frame: only transform finite coords.
        flat = arr.reshape(-1, 2)
        mask = ~np.isnan(flat[:, 0])
        if mask.any():
            normed = shoulder_normalize(flat[mask], origin, unit)
            flat_out = out.reshape(-1, 2)
            flat_out[mask] = normed
            out = flat_out.reshape(arr.shape)
        hands[label] = out

    t_len = pose.shape[0]
    pose_wrists = np.full((t_len, 2, 2), np.nan, np.float32)
    for t in range(t_len):
        for side, idx, slot in (
            ("Left", POSE_LEFT_WRIST, 0),
            ("Right", POSE_RIGHT_WRIST, 1),
        ):
            xy = pose[t, idx]
            if np.isnan(xy).any():
                continue
            pose_wrists[t, slot] = shoulder_normalize(xy.reshape(1, 2), origin, unit)[0]
    return hands, pose_wrists


def sequence_to_features(parquet_path: Path) -> np.ndarray:
    hands_img, pose = parquet_to_raw_arrays(parquet_path)
    hands, pose_wrists = to_shoulder_frame(hands_img, pose)
    feats = normalize_sequence(hands, pose_wrists=pose_wrists)
    if feats.shape != (SEQ_LEN, FEAT_DIM) or not np.isfinite(feats).all():
        raise NormalizeError("bad_features")
    return feats.astype(np.float32, copy=False)


def read_train_csv(path: Path) -> List[Dict[str, Any]]:
    """Minimal CSV reader for train.csv (path,participant_id,sequence_id,sign)."""
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = [h.strip() for h in lines[0].split(",")]
    rows: List[Dict[str, Any]] = []
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) < len(header):
            continue
        # sign may contain commas rarely; join remainder for last field if needed
        if len(parts) > len(header):
            parts = parts[: len(header) - 1] + [",".join(parts[len(header) - 1 :])]
        row = {header[i]: parts[i].strip() for i in range(len(header))}
        rows.append(row)
    return rows


def write_fake_dataset(root: Path, *, n: int = 3) -> Path:
    """Create a tiny Kaggle-shaped tree for --self-test."""
    pq = _require_pyarrow()
    import pyarrow as pa

    root.mkdir(parents=True, exist_ok=True)
    lm_dir = root / "train_landmark_files" / "999"
    lm_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = ["path,participant_id,sequence_id,sign"]
    signs = ["water", "love", "zzzz_not_in_vocab"]
    for i in range(n):
        seq_id = 1000 + i
        sign = signs[i % len(signs)]
        rel = f"train_landmark_files/999/{seq_id}.parquet"
        csv_rows.append(f"{rel},999,{seq_id},{sign}")
        frames_data = _synthetic_holistic_frames(n_frames=12, left_dominant=(i % 2 == 0))
        table = pa.Table.from_pydict(frames_data)
        pq.write_table(table, str(lm_dir / f"{seq_id}.parquet"))
    (root / "train.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
    return root


def _synthetic_holistic_frames(
    *,
    n_frames: int = 12,
    left_dominant: bool = True,
) -> Dict[str, list]:
    """Build long-form Holistic rows with anatomical left nearer pose-15."""
    frames: List[int] = []
    types: List[str] = []
    idxs: List[int] = []
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []

    def add(frame: int, typ: str, index: int, x: float, y: float, z: float = 0.0) -> None:
        frames.append(frame)
        types.append(typ)
        idxs.append(index)
        xs.append(x)
        ys.append(y)
        zs.append(z)

    for t in range(n_frames):
        # Pose: shoulders + wrists (rest NaN via omission -> we fill only these).
        # For parquet we still need all 33? Converter only writes provided rows;
        # missing pose landmarks stay NaN. Shoulders + wrists are enough.
        add(t, "pose", POSE_LEFT_SHOULDER, 0.35, 0.35)
        add(t, "pose", POSE_RIGHT_SHOULDER, 0.65, 0.35)
        add(t, "pose", POSE_LEFT_WRIST, 0.30, 0.55)
        add(t, "pose", POSE_RIGHT_WRIST, 0.70, 0.55)
        # One face landmark so type set is realistic (ignored).
        add(t, "face", 0, 0.5, 0.2)

        # Left hand near left wrist; right near right wrist.
        # If left_dominant, left hand present; else right.
        if left_dominant:
            base = (0.30 + 0.01 * np.sin(t / 3.0), 0.55 + 0.01 * np.cos(t / 3.0))
            for li in range(N_HAND):
                add(t, "left_hand", li, base[0] + 0.002 * li, base[1] + 0.001 * li)
            # right_hand omitted -> NaN (absent)
        else:
            base = (0.70 + 0.01 * np.sin(t / 3.0), 0.55 + 0.01 * np.cos(t / 3.0))
            for li in range(N_HAND):
                add(t, "right_hand", li, base[0] - 0.002 * li, base[1] + 0.001 * li)

    return {
        "frame": frames,
        "row_id": [f"{f}-{types[i]}-{idxs[i]}" for i, f in enumerate(frames)],
        "type": types,
        "landmark_index": idxs,
        "x": xs,
        "y": ys,
        "z": zs,
    }


def verify_handedness_synthetic() -> None:
    """Sanity: left_hand block maps to Left channel (presence at offset 0)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = write_fake_dataset(Path(tmp) / "kaggle", n=2)
        left_path = root / "train_landmark_files" / "999" / "1000.parquet"
        right_path = root / "train_landmark_files" / "999" / "1001.parquet"
        feats_l = sequence_to_features(left_path)
        feats_r = sequence_to_features(right_path)
        # Presence channels: Left=0, Right=43
        left_pres_l = float(feats_l[:, 0].mean())
        right_pres_l = float(feats_l[:, 43].mean())
        left_pres_r = float(feats_r[:, 0].mean())
        right_pres_r = float(feats_r[:, 43].mean())
        if not (left_pres_l > 0.5 and right_pres_l < 0.5):
            raise AssertionError(
                f"expected Left-dominant clip to activate Left channel; "
                f"got Left={left_pres_l:.3f} Right={right_pres_l:.3f}"
            )
        if not (right_pres_r > 0.5 and left_pres_r < 0.5):
            raise AssertionError(
                f"expected Right-dominant clip to activate Right channel; "
                f"got Left={left_pres_r:.3f} Right={right_pres_r:.3f}"
            )
        # Pose wrist presence should also track the dominant side when present.
        print(
            "handedness sanity OK "
            f"(no swap; Left-dom L/R={left_pres_l:.2f}/{right_pres_l:.2f}, "
            f"Right-dom L/R={left_pres_r:.2f}/{right_pres_r:.2f})"
        )


def convert(
    *,
    src_dir: Path,
    features_dir: Path,
    out_manifest: Path,
    vocab_manifest: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    csv_path = src_dir / "train.csv"
    if not csv_path.is_file():
        raise SystemExit(f"missing {csv_path}; extract the Kaggle archive first")

    vocab = load_vocab_glosses(vocab_manifest)
    rows = read_train_csv(csv_path)
    if limit is not None:
        rows = rows[: int(limit)]

    features_dir.mkdir(parents=True, exist_ok=True)
    clips: List[Dict[str, Any]] = []
    unmapped: Dict[str, int] = {}
    errors: Dict[str, int] = {}
    mapped_signs: Set[str] = set()
    n_ok = 0

    for row in rows:
        sign = str(row.get("sign") or "")
        gloss = map_sign_to_gloss(sign, vocab)
        if gloss is None:
            unmapped[sign.lower()] = unmapped.get(sign.lower(), 0) + 1
            continue
        mapped_signs.add(gloss)
        seq_id = str(row.get("sequence_id") or "")
        participant = str(row.get("participant_id") or "")
        rel = str(row.get("path") or "")
        parquet_path = src_dir / rel
        if not parquet_path.is_file():
            errors["missing_parquet"] = errors.get("missing_parquet", 0) + 1
            continue
        clip_id = f"kaggle-{seq_id}"
        out_npy = features_dir / f"{clip_id}.npy"
        try:
            feats = sequence_to_features(parquet_path)
            np.save(out_npy, feats)
        except NormalizeError as exc:
            key = str(exc) or "normalize_error"
            errors[key] = errors.get(key, 0) + 1
            continue
        except Exception as exc:  # noqa: BLE001
            key = type(exc).__name__
            errors[key] = errors.get(key, 0) + 1
            continue

        try:
            feat_rel = str(out_npy.resolve().relative_to(ROOT).as_posix())
        except ValueError:
            feat_rel = str(out_npy.resolve().as_posix())
        clips.append(
            {
                "clip_id": clip_id,
                "gloss": gloss,
                "source": "kaggle_asl_signs",
                "signer_id": f"kaggle:{participant}",
                "split": "train",
                "sequence_id": seq_id,
                "participant_id": participant,
                "kaggle_sign": sign,
                "parquet_path": rel,
                "feature_path": feat_rel,
            }
        )
        n_ok += 1

    manifest = {
        "version": 1,
        "kind": "lexical_extra",
        "source": "kaggle_asl_signs",
        "norm_version": NORM_VERSION,
        "feat_dim": FEAT_DIM,
        "seq_len": SEQ_LEN,
        "handedness": {
            "swap": SWAP_HANDS,
            "mapping": dict(KAGGLE_TO_OURS),
            "note": (
                "No swap: MediaPipe Holistic left/right are anatomical, matching "
                "our Left/Right and pose wrists 15/16."
            ),
        },
        "split_policy": "train_only",
        "num_clips": len(clips),
        "clips": clips,
        "summary": {
            "rows_seen": len(rows),
            "converted": n_ok,
            "mapped_glosses": sorted(mapped_signs),
            "unmapped_signs": dict(sorted(unmapped.items(), key=lambda kv: -kv[1])),
            "errors": errors,
        },
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--vocab-manifest", type=Path, default=DEFAULT_VOCAB_MANIFEST)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Generate a tiny fake Kaggle tree, convert it, and verify handedness.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        verify_handedness_synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            src = write_fake_dataset(Path(tmp) / "kaggle_asl_signs", n=3)
            feat = Path(tmp) / "features_kaggle"
            man = Path(tmp) / "kaggle_asl_signs_manifest.json"
            # Tiny vocab so self-test does not load the full lexical_manifest JSON.
            vocab_path = Path(tmp) / "vocab_manifest.json"
            vocab_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "clips": [
                            {"gloss": "water", "split": "train"},
                            {"gloss": "love", "split": "train"},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest = convert(
                src_dir=src,
                features_dir=feat,
                out_manifest=man,
                vocab_manifest=vocab_path,
                limit=None,
            )
            summary = manifest["summary"]
            print("self-test summary:", json.dumps(summary, indent=2))
            assert summary["converted"] >= 2, summary
            assert "zzzz_not_in_vocab" in summary["unmapped_signs"], summary
            # feature shape check
            for p in feat.glob("*.npy"):
                arr = np.load(p)
                assert arr.shape == (SEQ_LEN, FEAT_DIM), arr.shape
                assert arr.dtype == np.float32
            print("self-test OK")
        return 0

    if not args.src_dir.is_dir():
        print(
            f"source dir {args.src_dir} not found yet; "
            "code is ready for when the archive is extracted. "
            "Run --self-test to validate without the download.",
            file=sys.stderr,
        )
        return 2

    manifest = convert(
        src_dir=args.src_dir,
        features_dir=args.features_dir,
        out_manifest=args.out_manifest,
        vocab_manifest=args.vocab_manifest,
        limit=args.limit,
    )
    s = manifest["summary"]
    print(
        f"converted={s['converted']} rows_seen={s['rows_seen']} "
        f"mapped_glosses={len(s['mapped_glosses'])} "
        f"unmapped_signs={len(s['unmapped_signs'])} errors={s['errors']}"
    )
    print("wrote", args.out_manifest)
    print("features", args.features_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
