"""Video-degradation augmentation for landmark extraction (Section 4d).

For a TRAIN-split subset: re-encode each clip with random blur / downscale /
heavy compression / crop-zoom / fps change, run the existing MediaPipe path,
and write sts_landmarks_v1 features to a separate gitignored dir plus a
manifest with variant=\"degraded\". Source keeps the original dataset name.

Smoke (few clips; needs ffmpeg + MediaPipe models):

  venv/Scripts/python.exe -m sign_to_speech.landmarks.degrade_extract ^
    --limit 4 --seed 0

Owner full pass (example):

  venv/Scripts/python.exe -m sign_to_speech.landmarks.degrade_extract ^
    --limit 2000 --seed 42

Merge into training (train only):

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --extra-manifest sign_to_speech/landmarks/degraded/degraded_manifest.json ^
    ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.extract import (  # noqa: E402
    extract_from_video,
    features_file_valid,
)
from sign_to_speech.landmarks.normalize import (  # noqa: E402
    FEAT_DIM,
    NORM_VERSION,
    SEQ_LEN,
    NormalizeError,
    normalize_sequence,
)

DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "degraded"
DEFAULT_FEATURES = DEFAULT_OUT_DIR / "features"
DEFAULT_OUT_MANIFEST = DEFAULT_OUT_DIR / "degraded_manifest.json"


def _resolve(path_str: Optional[str]) -> Optional[Path]:
    if not path_str:
        return None
    p = ROOT / path_str
    return p if p.is_file() else None


def _path_for_report(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT).as_posix())
    except ValueError:
        return str(resolved.as_posix())


def _ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg not found on PATH")
    return found


def _probe_size(video: Path) -> Tuple[int, int]:
    """Return (width, height) via ffprobe when available; else (640, 480)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 640, 480
    try:
        out = subprocess.check_output(
            [
                ffprobe, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0:s=x",
                str(video),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        w_s, h_s = out.split("x")
        return max(int(w_s), 1), max(int(h_s), 1)
    except Exception:  # noqa: BLE001
        return 640, 480


def build_degrade_filter(rng: np.random.Generator, width: int, height: int) -> Tuple[str, Dict[str, Any]]:
    """Random ffmpeg -vf chain: blur, scale, crop/zoom. Returns (vf, meta)."""
    target_h = int(rng.integers(240, 481))
    # Keep aspect; ensure even dims for yuv420p.
    scale = target_h / float(height)
    target_w = max(2, int(round(width * scale)) // 2 * 2)
    target_h = max(2, target_h // 2 * 2)

    blur_sigma = float(rng.uniform(0.5, 2.5))
    # Zoom: scale up then crop back to target.
    zoom = float(rng.uniform(1.0, 1.35))
    zoom_w = max(2, int(round(target_w * zoom)) // 2 * 2)
    zoom_h = max(2, int(round(target_h * zoom)) // 2 * 2)
    # Random crop offset within the zoomed frame.
    max_x = max(0, zoom_w - target_w)
    max_y = max(0, zoom_h - target_h)
    crop_x = int(rng.integers(0, max_x + 1)) if max_x else 0
    crop_y = int(rng.integers(0, max_y + 1)) if max_y else 0

    vf = (
        f"gblur=sigma={blur_sigma:.3f},"
        f"scale={zoom_w}:{zoom_h},"
        f"crop={target_w}:{target_h}:{crop_x}:{crop_y}"
    )
    meta = {
        "blur_sigma": blur_sigma,
        "target_wh": [target_w, target_h],
        "zoom": zoom,
        "crop_xy": [crop_x, crop_y],
    }
    return vf, meta


def degrade_video(
    src: Path,
    dst: Path,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Re-encode src -> dst with random degradation. Returns params used."""
    ffmpeg = _ffmpeg_bin()
    w, h = _probe_size(src)
    vf, meta = build_degrade_filter(rng, w, h)
    fps = int(rng.choice([12, 15, 20, 24, 25, 30]))
    crf = int(rng.integers(32, 42))  # heavy compression
    meta.update({"fps": fps, "crf": crf})

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-vf", vf,
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return meta


def process_one(
    clip: dict,
    *,
    features_dir: Path,
    rng: np.random.Generator,
    tmp_dir: Path,
    force: bool,
) -> dict:
    clip_id = clip["clip_id"]
    deg_id = f"{clip_id}__degraded"
    feat_path = features_dir / f"{deg_id}.npy"
    row: Dict[str, Any] = {
        "clip_id": deg_id,
        "gloss": clip.get("gloss"),
        "source": clip.get("source"),
        "signer_id": clip.get("signer_id"),
        "split": "train",
        "variant": "degraded",
        "parent_clip_id": clip_id,
        "ok": False,
        "error": None,
        "feature_path": None,
        "degrade": None,
    }
    if feat_path.is_file() and features_file_valid(feat_path) and not force:
        row["ok"] = True
        row["feature_path"] = _path_for_report(feat_path)
        row["skipped"] = True
        return row

    video = _resolve(clip.get("video_path"))
    if video is None:
        row["error"] = "no_video"
        return row

    deg_mp4 = tmp_dir / f"{deg_id}.mp4"
    try:
        meta = degrade_video(video, deg_mp4, rng)
        row["degrade"] = meta
        # Force MediaPipe path: temporarily clear worker globals by calling
        # extract_from_video which uses gloss_to_asl.animate directly.
        from sign_to_speech.landmarks import extract as extract_mod

        # Serial path: animate does not need pool worker landmarkers.
        extract_mod._WORKER_ALLOW_VIDEO = False
        hands, _world, pose, _fps = extract_from_video(deg_mp4)
        if not hands:
            row["error"] = "no_hand_detected"
            return row
        features = normalize_sequence(hands, pose_wrists=pose)
        features_dir.mkdir(parents=True, exist_ok=True)
        np.save(feat_path, features.astype(np.float32))
        row["feature_path"] = _path_for_report(feat_path)
        row["feat_shape"] = list(features.shape)
        row["ok"] = True
        return row
    except NormalizeError as exc:
        row["error"] = str(exc)
        return row
    except subprocess.CalledProcessError as exc:
        row["error"] = f"ffmpeg_failed: {exc}"
        return row
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    finally:
        if deg_mp4.is_file():
            try:
                deg_mp4.unlink()
            except OSError:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--features-dir", type=Path, default=None,
                    help="Defaults to <out-dir>/features")
    ap.add_argument("--out-manifest", type=Path, default=None,
                    help="Defaults to <out-dir>/degraded_manifest.json")
    ap.add_argument("--limit", type=int, default=None, help="Cap TRAIN clips (smoke).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="Re-extract even if feature exists.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_dir: Path = args.out_dir
    features_dir = args.features_dir or (out_dir / "features")
    out_manifest = args.out_manifest or (out_dir / "degraded_manifest.json")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    clips = [c for c in data.get("clips", []) if c.get("split") == "train"]
    rng = np.random.default_rng(args.seed)
    if args.limit is not None and args.limit < len(clips):
        idx = rng.choice(len(clips), size=int(args.limit), replace=False)
        clips = [clips[int(i)] for i in idx]

    print(
        f"degrade_extract: train_candidates={len(clips)} out={out_dir} "
        f"norm={NORM_VERSION} shape=({SEQ_LEN},{FEAT_DIM})"
    )

    rows: List[dict] = []
    ok_n = err_n = 0
    with tempfile.TemporaryDirectory(prefix="sts_degrade_") as tmp:
        tmp_dir = Path(tmp)
        for i, clip in enumerate(clips, 1):
            # Independent stream per clip for reproducibility under --limit reshuffles.
            child = np.random.default_rng(rng.integers(0, 2**31 - 1))
            row = process_one(
                clip,
                features_dir=features_dir,
                rng=child,
                tmp_dir=tmp_dir,
                force=bool(args.force),
            )
            rows.append(row)
            if row.get("ok"):
                ok_n += 1
            else:
                err_n += 1
            if i % 10 == 0 or i == len(clips):
                print(f"  [{i}/{len(clips)}] ok={ok_n} err={err_n} last={row.get('clip_id')} err={row.get('error')}")

    manifest_clips = []
    for row in rows:
        if not row.get("ok") or not row.get("feature_path"):
            continue
        manifest_clips.append({
            "clip_id": row["clip_id"],
            "gloss": row["gloss"],
            "source": row["source"],
            "signer_id": row.get("signer_id"),
            "split": "train",
            "variant": "degraded",
            "parent_clip_id": row.get("parent_clip_id"),
            "feature_path": row["feature_path"],
            "degrade": row.get("degrade"),
        })

    report = {
        "norm_version": NORM_VERSION,
        "seed": args.seed,
        "limit": args.limit,
        "attempted": len(rows),
        "ok": ok_n,
        "errors": err_n,
        "manifest_clips": len(manifest_clips),
        "features_dir": _path_for_report(features_dir),
        "error_counts": {},
    }
    from collections import Counter
    report["error_counts"] = dict(Counter(r.get("error") for r in rows if not r.get("ok")))

    doc = {
        "version": 1,
        "description": "Degraded-video landmark features; train split only; variant=degraded.",
        "norm_version": NORM_VERSION,
        "clips": manifest_clips,
        "report": report,
    }
    out_manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (out_dir / "degrade_extract_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"wrote {out_manifest} ({len(manifest_clips)} clips)")
    return 0 if ok_n else 2


if __name__ == "__main__":
    raise SystemExit(main())
