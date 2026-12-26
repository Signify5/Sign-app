"""Generate synthetic sts_landmarks_v1 features from avatar-pack source motions.

Example (full, v1 defaults -- Model B reproducible):

  venv/Scripts/python.exe -m sign_to_speech.synth.generate --n 20

Synth v2 (multi-source, more variants, extra transforms, compact paths):

  venv/Scripts/python.exe -m sign_to_speech.synth.generate --v2 --compact --workers 4

Smoke / small:

  venv/Scripts/python.exe -m sign_to_speech.synth.generate --n 2 --limit-signs 40

Outputs (v1):
  sign_to_speech/synth/features/*.npy   (gitignored)
  sign_to_speech/synth/synth_manifest.json

Outputs (v2 --compact):
  sign_to_speech/synth/features_v2/*.npy   (gitignored)
  sign_to_speech/synth/synth_manifest_v2.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gloss_to_asl.library import load_pack  # noqa: E402
from gloss_to_asl.motion import Motion, _retime  # noqa: E402
from sign_to_speech.landmarks.normalize import (  # noqa: E402
    FEAT_DIM,
    NORM_VERSION,
    SEQ_LEN,
    NormalizeError,
    normalize_sequence,
)

DEFAULT_OUT = Path(__file__).resolve().parent
DEFAULT_FEATURES = DEFAULT_OUT / "features"
DEFAULT_FEATURES_V2 = DEFAULT_OUT / "features_v2"
DEFAULT_MANIFEST_OUT = DEFAULT_OUT / "synth_manifest.json"
DEFAULT_MANIFEST_V2 = DEFAULT_OUT / "synth_manifest_v2.json"
DEFAULT_LEXICAL = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"
DEFAULT_CLIPS_INDEX = ROOT / "clips" / "index.json"
CLIPS_ROOT = ROOT / "clips"

# MediaPipe hand landmark finger chains (MCP..tip); wrist is 0.
_FINGERS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def setup_log() -> logging.Logger:
    log = logging.getLogger("sign_to_speech.synth")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    return log


def load_lexical_glosses(path: Path) -> Dict[str, str]:
    """Map UPPER -> lexical (canonical lowercase) gloss string."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for c in data.get("clips", []):
        g = c["gloss"]
        out.setdefault(g.upper(), g)
    return out


def train_and_heldout_ids(lexical_path: Path) -> Tuple[set, set]:
    """Return (train_clip_ids, val_or_test_clip_ids) from the lexical manifest."""
    lex = json.loads(lexical_path.read_text(encoding="utf-8"))
    train_ids: set = set()
    heldout: set = set()
    for c in lex.get("clips", []):
        cid = c["clip_id"]
        if c.get("split") == "train":
            train_ids.add(cid)
        else:
            heldout.add(cid)
    return train_ids, heldout


def index_motions(path: Path, lexical_path: Path = DEFAULT_LEXICAL) -> Dict[str, List[dict]]:
    """Map UPPER gloss -> clip rows from clips/index.json.

    Only clips the lexical manifest places in the TRAIN split are kept, so no val/test
    signer's motion can leak into the synthetic training data.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    train_ids, _heldout = train_and_heldout_ids(lexical_path)
    by: Dict[str, List[dict]] = defaultdict(list)
    for c in data.get("clips", []):
        if c.get("clip_id") not in train_ids:
            continue
        by[str(c["gloss"]).upper()].append(c)
    return dict(by)


def pick_source(rows: Sequence[dict]) -> Optional[dict]:
    """Prefer higher quality, fewer faults; require motion file on disk."""
    picked = pick_sources(rows, k=1)
    return picked[0] if picked else None


def pick_sources(rows: Sequence[dict], k: int = 1) -> List[dict]:
    """Up to K train-split source clips, best quality first, motion on disk."""
    if k < 1:
        return []
    ranked = sorted(
        rows,
        key=lambda r: (-float(r.get("quality") or 0.0), int(r.get("faults") or 0)),
    )
    out: List[dict] = []
    seen: set = set()
    for r in ranked:
        cid = r.get("clip_id")
        if cid in seen:
            continue
        mp = CLIPS_ROOT / r["path"]
        if mp.is_file():
            out.append(r)
            seen.add(cid)
            if len(out) >= k:
                break
    return out


def load_pose(clip_id: str, gloss_lower: str, n_frames: int) -> Optional[np.ndarray]:
    """Load (T, 2, 2) pose wrists if present; else None."""
    candidates = [
        CLIPS_ROOT / "pose" / gloss_lower / f"{clip_id}.npy",
    ]
    for p in candidates:
        if p.is_file():
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 3 and arr.shape[1:] == (2, 2):
                if arr.shape[0] >= n_frames:
                    return arr[:n_frames]
                out = np.full((n_frames, 2, 2), np.nan, np.float32)
                out[: arr.shape[0]] = arr
                return out
    return None


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def apply_body_proportions(
    hands: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Scale arm reach (wrist from origin) and hand bone lengths (rel to wrist)."""
    arm = float(rng.uniform(0.75, 1.30))
    hand = float(rng.uniform(0.80, 1.25))
    shoulder = float(rng.uniform(0.85, 1.20))
    out_h: Dict[str, np.ndarray] = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            wrist = a[present, 0:1, :].copy()
            rel = a[present, 1:, :] - wrist
            new_wrist = wrist * (shoulder * arm)
            a[present, 0, :] = new_wrist[:, 0, :]
            a[present, 1:, :] = new_wrist + rel * (shoulder * hand)
        out_h[label] = a
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        for side in (0, 1):
            pts = out_p[:, side, :]
            ok = ~np.isnan(pts[:, 0])
            pts[ok] *= shoulder * arm
            out_p[:, side, :] = pts
    return out_h, out_p


def apply_hand_size_ratio(
    hands: Dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    ratio_range: Tuple[float, float] = (0.88, 1.12),
) -> Dict[str, np.ndarray]:
    """Mild per-hand size scale (left vs right independently)."""
    out: Dict[str, np.ndarray] = {}
    for label, arr in hands.items():
        scale = float(rng.uniform(*ratio_range))
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            wrist = a[present, 0:1, :]
            rel = a[present, 1:, :] - wrist
            a[present, 1:, :] = wrist + rel * scale
        out[label] = a
    return out


def apply_finger_articulation(
    hands: Dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    rot_deg: float = 8.0,
) -> Dict[str, np.ndarray]:
    """Per-finger scale + small in-plane rotation about the MCP joint."""
    out: Dict[str, np.ndarray] = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if not present.any():
            out[label] = a
            continue
        for chain in _FINGERS:
            mcp = chain[0]
            sc = float(rng.uniform(*scale_range))
            theta = float(rng.uniform(-rot_deg, rot_deg)) * (np.pi / 180.0)
            c, s = float(np.cos(theta)), float(np.sin(theta))
            base = a[present, mcp, :].copy()
            for j in chain[1:]:
                rel = a[present, j, :] - base
                rel = rel * sc
                rx = c * rel[:, 0] - s * rel[:, 1]
                ry = s * rel[:, 0] + c * rel[:, 1]
                a[present, j, 0] = base[:, 0] + rx
                a[present, j, 1] = base[:, 1] + ry
        out[label] = a
    return out


def apply_wrist_drift(
    hands: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    amp: float = 0.06,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Low-frequency wrist offset drift (whole hand translates with the wrist)."""
    out_h: Dict[str, np.ndarray] = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        T = a.shape[0]
        if T < 2:
            out_h[label] = a
            continue
        t = np.linspace(0.0, 1.0, T, dtype=np.float32)
        # Two slow sinusoids with random phase/amp.
        ax = float(rng.uniform(0.3, 1.0)) * amp
        ay = float(rng.uniform(0.3, 1.0)) * amp
        px, py = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
        fx, fy = float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5))
        dx = (ax * np.sin(2 * np.pi * fx * t + px)).astype(np.float32)
        dy = (ay * np.sin(2 * np.pi * fy * t + py)).astype(np.float32)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            a[present, :, 0] = a[present, :, 0] + dx[present, None]
            a[present, :, 1] = a[present, :, 1] + dy[present, None]
        out_h[label] = a
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        # Mild independent drift on pose wrists.
        T = out_p.shape[0]
        t = np.linspace(0.0, 1.0, T, dtype=np.float32)
        for side in (0, 1):
            ax = float(rng.uniform(0.2, 0.8)) * amp
            ay = float(rng.uniform(0.2, 0.8)) * amp
            px, py = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
            dx = (ax * np.sin(2 * np.pi * t + px)).astype(np.float32)
            dy = (ay * np.sin(2 * np.pi * t + py)).astype(np.float32)
            ok = ~np.isnan(out_p[:, side, 0])
            out_p[ok, side, 0] = out_p[ok, side, 0] + dx[ok]
            out_p[ok, side, 1] = out_p[ok, side, 1] + dy[ok]
    return out_h, out_p


def apply_two_hand_timing(
    hands: Dict[str, np.ndarray],
    world: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    max_shift_frac: float = 0.12,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Shift Left vs Right in time (edge-pad) to mimic asynchrony."""
    T = min(len(hands[h]) for h in hands)
    max_shift = max(1, int(max_shift_frac * T))
    shift_r = int(rng.integers(-max_shift, max_shift + 1))

    def _shift(arr: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0 or arr.shape[0] == 0:
            return arr.astype(np.float32, copy=True)
        out = np.empty_like(arr, dtype=np.float32)
        if shift > 0:
            out[:shift] = arr[0]
            out[shift:] = arr[: arr.shape[0] - shift]
        else:
            s = -shift
            out[-s:] = arr[-1]
            out[:-s] = arr[s:]
        return out

    out_h = {
        "Left": hands["Left"][:T].astype(np.float32, copy=True),
        "Right": _shift(hands["Right"][:T], shift_r),
    }
    out_w: Dict[str, np.ndarray] = {}
    if "Left" in world:
        out_w["Left"] = world["Left"][:T].astype(np.float32, copy=True)
    if "Right" in world:
        out_w["Right"] = _shift(world["Right"][:T], shift_r)
    out_p = None
    if pose is not None:
        out_p = pose[:T].astype(np.float32, copy=True)
        out_p[:, 1, :] = _shift(out_p[:, 1:2, :], shift_r)[:, 0, :]
    return out_h, out_w, out_p


def apply_handedness_mirror(
    hands: Dict[str, np.ndarray],
    world: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Anatomical Left/Right swap with x-flip (shoulder-frame mirror)."""
    def _flip(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32, copy=True)
        a[..., 0] *= -1.0
        return a

    out_h = {
        "Left": _flip(hands.get("Right", hands["Left"])),
        "Right": _flip(hands.get("Left", hands["Right"])),
    }
    out_w: Dict[str, np.ndarray] = {}
    if world:
        left_w = world.get("Right", world.get("Left"))
        right_w = world.get("Left", world.get("Right"))
        if left_w is not None:
            out_w["Left"] = _flip(left_w)
        if right_w is not None:
            out_w["Right"] = _flip(right_w)
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        left, right = out_p[:, 0, :].copy(), out_p[:, 1, :].copy()
        left[:, 0] *= -1.0
        right[:, 0] *= -1.0
        out_p[:, 0, :] = right
        out_p[:, 1, :] = left
    return out_h, out_w, out_p


def apply_camera_roll(
    hands: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    roll_deg: float = 15.0,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """In-plane camera roll about the shoulder-frame origin."""
    theta = float(rng.uniform(-roll_deg, roll_deg)) * (np.pi / 180.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))

    def _map(xy: np.ndarray) -> np.ndarray:
        x, y = xy[..., 0], xy[..., 1]
        return np.stack([c * x - s * y, s * x + c * y], axis=-1)

    out_h: Dict[str, np.ndarray] = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            a[present] = _map(a[present])
        out_h[label] = a
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        for side in (0, 1):
            ok = ~np.isnan(out_p[:, side, 0])
            if ok.any():
                out_p[ok, side, :] = _map(out_p[ok, side, :])
    return out_h, out_p


def _ease_inout_positions(n_src: int, n_dst: int, rng: np.random.Generator) -> np.ndarray:
    """Non-uniform time map (ease-in/out) from dst length back into source indices."""
    # Random ease strength; 0 = linear, 1 = smoothstep-ish.
    strength = float(rng.uniform(0.35, 1.0))
    u = np.linspace(0.0, 1.0, n_dst, dtype=np.float64)
    # Smoothstep blended with identity.
    ease = u * u * (3.0 - 2.0 * u)
    # Optional reverse ease (ease-out heavy) by flipping.
    if rng.random() < 0.5:
        ease = 1.0 - (1.0 - u) * (1.0 - u) * (3.0 - 2.0 * (1.0 - u))
    w = (1.0 - strength) * u + strength * ease
    return w * (n_src - 1)


def temporal_warp_ease(
    arr: np.ndarray,
    rng: np.random.Generator,
    *,
    speed_range: Tuple[float, float] = (0.7, 1.4),
) -> np.ndarray:
    """Speed change plus non-uniform ease-in/out resampling."""
    n = len(arr)
    speed = float(rng.uniform(*speed_range))
    new_n = max(int(round(n / speed)), 1)
    pos = _ease_inout_positions(n, new_n, rng)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    frac = (pos - lo).astype(np.float32)
    # Broadcast frac to arr rank.
    while frac.ndim < arr.ndim:
        frac = frac[..., None]
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def apply_camera(
    hands: Dict[str, np.ndarray],
    world: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    yaw_deg: float = 22.0,
    pitch_deg: float = 14.0,
    roll_deg: float = 0.0,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Camera yaw/pitch (and optional roll via world when available).

    Preferred: rotate MediaPipe hand world landmarks, orthographic-project xy,
    then rebuild a shoulder frame with synthetic shoulders at (+/-0.5, 0).
    Fallback when world is missing: 2D rotation+shear on shoulder-frame xy
    (approximation of small camera angles).
    """
    yaw = float(rng.uniform(-yaw_deg, yaw_deg)) * (np.pi / 180.0)
    pitch = float(rng.uniform(-pitch_deg, pitch_deg)) * (np.pi / 180.0)
    roll = float(rng.uniform(-roll_deg, roll_deg)) * (np.pi / 180.0) if roll_deg > 0 else 0.0
    R = _rot_y(yaw) @ _rot_x(pitch)
    if roll != 0.0:
        R = _rot_z(roll) @ R

    use_world = any(
        h in world and world[h].shape[-1] >= 3 and np.isfinite(world[h][..., 0]).any()
        for h in hands
    )
    if use_world:
        out_h: Dict[str, np.ndarray] = {}
        for label, arr2 in hands.items():
            w = world.get(label)
            a = arr2.astype(np.float32, copy=True)
            if w is None or w.shape[0] != a.shape[0]:
                out_h[label] = a
                continue
            w3 = w.astype(np.float32, copy=True)
            present = ~np.isnan(w3[:, 0, 0])
            if present.any():
                pts = w3[present] @ R.T  # (N, 21, 3)
                xy = pts[:, :, :2]
                a[present] = xy
            out_h[label] = a
        wrists = []
        for label, a in out_h.items():
            present = ~np.isnan(a[:, 0, 0])
            if present.any():
                wrists.append(a[present, 0, :])
        if wrists:
            stack = np.concatenate(wrists, axis=0)
            scale = float(np.median(np.linalg.norm(stack, axis=-1)) + 1e-6)
            depth = float(rng.uniform(0.7, 1.3))
            for label in out_h:
                a = out_h[label]
                present = ~np.isnan(a[:, 0, 0])
                a[present] = a[present] / scale * depth
                out_h[label] = a
        out_p = _affine2d_pose(pose, yaw, pitch, rng) if pose is not None else None
        if out_p is not None and roll != 0.0:
            c, s = float(np.cos(roll)), float(np.sin(roll))
            for side in (0, 1):
                ok = ~np.isnan(out_p[:, side, 0])
                if ok.any():
                    x = out_p[ok, side, 0].copy()
                    y = out_p[ok, side, 1].copy()
                    out_p[ok, side, 0] = c * x - s * y
                    out_p[ok, side, 1] = s * x + c * y
        return out_h, out_p

    return _affine2d_hands(hands, pose, yaw, pitch)


def _affine2d_hands(
    hands: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    yaw: float,
    pitch: float,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    sh = float(np.tan(pitch)) * 0.5
    m00, m01 = c, -s
    m10, m11 = s + sh * c, c

    def map_xy(xy: np.ndarray) -> np.ndarray:
        x, y = xy[..., 0], xy[..., 1]
        return np.stack([m00 * x + m01 * y, m10 * x + m11 * y], axis=-1)

    out_h = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            a[present] = map_xy(a[present])
        out_h[label] = a
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        for side in (0, 1):
            ok = ~np.isnan(out_p[:, side, 0])
            if ok.any():
                out_p[ok, side, :] = map_xy(out_p[ok, side, :])
    return out_h, out_p


def _affine2d_pose(
    pose: Optional[np.ndarray],
    yaw: float,
    pitch: float,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    if pose is None:
        return None
    _, out_p = _affine2d_hands({}, pose, yaw, pitch)
    if out_p is not None and rng.random() < 0.5:
        noise = rng.normal(0.0, 0.01, size=out_p.shape).astype(np.float32)
        ok = ~np.isnan(out_p)
        out_p = out_p.copy()
        out_p[ok] = out_p[ok] + noise[ok]
    return out_p


def add_landmark_noise(
    hands: Dict[str, np.ndarray],
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    std: float = 0.015,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    out_h = {}
    for label, arr in hands.items():
        a = arr.astype(np.float32, copy=True)
        present = ~np.isnan(a[:, 0, 0])
        if present.any():
            a[present] = a[present] + rng.normal(0.0, std, size=a[present].shape).astype(np.float32)
        out_h[label] = a
    out_p = None
    if pose is not None:
        out_p = pose.astype(np.float32, copy=True)
        ok = ~np.isnan(out_p)
        out_p = out_p.copy()
        out_p[ok] = out_p[ok] + rng.normal(0.0, std, size=out_p[ok].shape).astype(np.float32)
    return out_h, out_p


def _ensure_both_hands(
    hands: Dict[str, np.ndarray],
    world: Dict[str, np.ndarray],
    pose_r: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray], int]:
    T = min(len(hands[h]) for h in hands)
    for h in ("Left", "Right"):
        if h not in hands:
            hands[h] = np.full((T, 21, 2), np.nan, np.float32)
        else:
            hands[h] = hands[h][:T]
        if h in world:
            world[h] = world[h][:T]
    if pose_r is not None:
        pose_r = pose_r[:T]
    return hands, world, pose_r, T


def synthesize_one(
    motion: Motion,
    pose: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    v2: bool = False,
    do_mirror: bool = False,
) -> np.ndarray:
    """Return one (SEQ_LEN, FEAT_DIM) feature window."""
    if v2:
        # Non-uniform temporal warp (ease in/out) instead of uniform speed retime.
        hands = {h: temporal_warp_ease(a, rng) for h, a in motion.hands.items()}
        world = (
            {h: temporal_warp_ease(a, rng) for h, a in motion.world.items()}
            if motion.world
            else {}
        )
        pose_r = temporal_warp_ease(pose, rng) if pose is not None else None
    else:
        speed = float(rng.uniform(0.7, 1.4))
        hands = {h: _retime(a, speed) for h, a in motion.hands.items()}
        world = {h: _retime(a, speed) for h, a in motion.world.items()} if motion.world else {}
        pose_r = _retime(pose, speed) if pose is not None else None

    hands, world, pose_r, _T = _ensure_both_hands(hands, world, pose_r)

    if v2 and do_mirror:
        hands, world, pose_r = apply_handedness_mirror(hands, world, pose_r)

    if v2:
        hands, world, pose_r = apply_two_hand_timing(hands, world, pose_r, rng)
        hands = apply_finger_articulation(hands, rng)
        hands = apply_hand_size_ratio(hands, rng)
        hands, pose_r = apply_wrist_drift(hands, pose_r, rng)

    hands, pose_r = apply_body_proportions(hands, pose_r, rng)
    if v2:
        hands, pose_r = apply_camera(
            hands, world, pose_r, rng, yaw_deg=22.0, pitch_deg=14.0, roll_deg=12.0
        )
        # Extra explicit roll pass on 2D (covers world-missing path too).
        if rng.random() < 0.7:
            hands, pose_r = apply_camera_roll(hands, pose_r, rng, roll_deg=12.0)
    else:
        hands, pose_r = apply_camera(hands, world, pose_r, rng)
    hands, pose_r = add_landmark_noise(hands, pose_r, rng)
    return normalize_sequence(hands, pose_wrists=pose_r)


def _variant_counts(n_variants: int, n_sources: int) -> List[int]:
    """Split n_variants as evenly as possible across n_sources."""
    if n_sources <= 0:
        return []
    base = n_variants // n_sources
    rem = n_variants % n_sources
    return [base + (1 if i < rem else 0) for i in range(n_sources)]


def _process_gloss(payload: dict) -> dict:
    """Worker: generate all variants for one gloss. Returns rows + failure counts."""
    pack_g = payload["pack_g"]
    gloss = payload["gloss"]
    sources = payload["sources"]
    n_variants = int(payload["n_variants"])
    seed = int(payload["seed"])
    out_features = Path(payload["out_features"])
    v2 = bool(payload["v2"])
    mirror_frac = float(payload["mirror_frac"])
    rng = np.random.default_rng(seed)

    failures = {"no_motion": 0, "normalize": 0, "ok": 0, "mirrored": 0}
    clips_out: List[dict] = []

    if not sources:
        failures["no_motion"] += 1
        return {"clips": clips_out, "failures": failures, "pack_g": pack_g}

    loaded: List[Tuple[dict, Motion, Optional[np.ndarray]]] = []
    for src in sources:
        try:
            motion = Motion.load(CLIPS_ROOT / src["path"])
        except Exception:  # noqa: BLE001
            continue
        pose = load_pose(src["clip_id"], gloss, motion.frames)
        loaded.append((src, motion, pose))
    if not loaded:
        failures["no_motion"] += 1
        return {"clips": clips_out, "failures": failures, "pack_g": pack_g}

    counts = _variant_counts(n_variants, len(loaded))
    vi = 0
    for (src, motion, pose), n_here in zip(loaded, counts):
        for _ in range(n_here):
            child = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            do_mirror = bool(v2 and child.random() < mirror_frac)
            width = 3 if n_variants > 100 else 2
            clip_id = f"synth-{gloss.replace(' ', '_')}-{vi:0{width}d}"
            try:
                feats = synthesize_one(motion, pose, child, v2=v2, do_mirror=do_mirror)
            except NormalizeError:
                failures["normalize"] += 1
                vi += 1
                continue
            if feats.shape != (SEQ_LEN, FEAT_DIM):
                failures["normalize"] += 1
                vi += 1
                continue
            fpath = out_features / f"{clip_id}.npy"
            np.save(fpath, feats.astype(np.float32))
            row = {
                "clip_id": clip_id,
                "gloss": gloss,
                "source": "synthetic",
                "signer_id": None,
                "split": "train",
                "feature_path": str(fpath.relative_to(ROOT)).replace("\\", "/"),
                "base_clip_id": src["clip_id"],
                "base_motion_path": src["path"],
                "variant": vi,
                "mirrored": bool(do_mirror),
            }
            if v2:
                row["synth_version"] = 2
            clips_out.append(row)
            failures["ok"] += 1
            if do_mirror:
                failures["mirrored"] += 1
            vi += 1
    return {"clips": clips_out, "failures": failures, "pack_g": pack_g}


def leak_check(
    clips_out: Sequence[dict],
    heldout_ids: set,
    log: logging.Logger,
) -> dict:
    """Assert no synth base_clip_id is a lexical val/test clip. Print the check."""
    bad = sorted({c["base_clip_id"] for c in clips_out if c.get("base_clip_id") in heldout_ids})
    report = {
        "heldout_ids": len(heldout_ids),
        "synth_base_clips": len({c.get("base_clip_id") for c in clips_out}),
        "leaked_base_clip_ids": bad,
        "pass": len(bad) == 0,
    }
    if bad:
        log.error(
            "LEAK CHECK FAIL: %d synth base_clip_id(s) are val/test: %s",
            len(bad), bad[:20],
        )
    else:
        log.info(
            "LEAK CHECK PASS: 0/%d synth base clips overlap lexical val/test (%d held-out ids)",
            report["synth_base_clips"], report["heldout_ids"],
        )
    return report


def generate(
    *,
    n_variants: int = 20,
    limit_signs: Optional[int] = None,
    seed: int = 42,
    out_features: Path = DEFAULT_FEATURES,
    out_manifest: Path = DEFAULT_MANIFEST_OUT,
    lexical_path: Path = DEFAULT_LEXICAL,
    clips_index: Path = DEFAULT_CLIPS_INDEX,
    v2: bool = False,
    k_sources: int = 1,
    mirror_frac: float = 0.0,
    workers: int = 1,
) -> dict:
    log = setup_log()
    pack = load_pack()
    lexical = load_lexical_glosses(lexical_path)
    motions = index_motions(clips_index, lexical_path)
    _train_ids, heldout_ids = train_and_heldout_ids(lexical_path)

    pack_glosses = sorted(g for g in pack["signs"] if g in lexical)
    if limit_signs is not None:
        pack_glosses = pack_glosses[: int(limit_signs)]
    log.info(
        "overlap pack&lexical=%d generating n=%d k_sources=%d v2=%s mirror_frac=%.3f "
        "workers=%d limit=%s norm=%s",
        len(pack_glosses), n_variants, k_sources, v2, mirror_frac, workers,
        limit_signs, NORM_VERSION,
    )

    out_features.mkdir(parents=True, exist_ok=True)

    payloads = []
    for gi, pack_g in enumerate(pack_glosses):
        gloss = lexical[pack_g]
        sources = pick_sources(motions.get(pack_g, []), k=k_sources)
        # Per-gloss seed derived from global seed + index for reproducibility.
        gloss_seed = int(np.random.default_rng(seed + gi).integers(0, 2**31 - 1))
        payloads.append(
            {
                "pack_g": pack_g,
                "gloss": gloss,
                "sources": sources,
                "n_variants": n_variants,
                "seed": gloss_seed,
                "out_features": str(out_features),
                "v2": v2,
                "mirror_frac": mirror_frac,
            }
        )

    clips_out: List[dict] = []
    failures = {"no_motion": 0, "normalize": 0, "ok": 0, "mirrored": 0}
    workers = max(1, int(workers))

    if workers == 1:
        for i, payload in enumerate(payloads):
            result = _process_gloss(payload)
            clips_out.extend(result["clips"])
            for k, v in result["failures"].items():
                failures[k] = failures.get(k, 0) + v
            if (i + 1) % 100 == 0 or i + 1 == len(payloads):
                log.info("progress %d/%d ok=%d", i + 1, len(payloads), failures["ok"])
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_gloss, p): p for p in payloads}
            for fut in as_completed(futs):
                result = fut.result()
                clips_out.extend(result["clips"])
                for k, v in result["failures"].items():
                    failures[k] = failures.get(k, 0) + v
                done += 1
                if done % 100 == 0 or done == len(payloads):
                    log.info("progress %d/%d ok=%d", done, len(payloads), failures["ok"])

    # Stable order by gloss then variant.
    clips_out.sort(key=lambda c: (c["gloss"], c["variant"]))

    leak = leak_check(clips_out, heldout_ids, log)
    mirrored_n = int(failures.get("mirrored", 0))
    mirrored_frac_obs = mirrored_n / max(int(failures.get("ok", 0)), 1)

    approximations = [
        "Camera yaw/pitch uses hand world landmarks when present, then orthographic xy; "
        "shoulder frame is rescaled from wrist radii (synthetic shoulders), not true pose 11/12.",
        "When world is missing, yaw/pitch is a 2D rotation+shear on shoulder-frame xy.",
        "Pose wrists get the same 2D affine approx (pose cache has no 3D).",
        "Body proportions scale wrist radius (arm) and finger offsets (hand); no separate forearm bone model.",
    ]
    if v2:
        approximations.extend(
            [
                f"Up to {k_sources} train-split source clips per gloss; variants split across them.",
                "V2 extras: finger articulation jitter, wrist drift, two-hand timing offset, "
                "handedness mirror (fractional), per-hand size ratio, camera roll, ease-in/out temporal warp.",
                f"Handedness mirror requested_frac={mirror_frac:.3f} observed_frac={mirrored_frac_obs:.3f} "
                f"(n_mirrored={mirrored_n}).",
            ]
        )
    else:
        approximations.append(
            "One source clip per gloss (best quality); variants are random transforms of that clip."
        )

    doc = {
        "version": 2 if v2 else 1,
        "kind": "lexical_synthetic",
        "norm_version": NORM_VERSION,
        "seed": seed,
        "n_variants": n_variants,
        "k_sources": k_sources,
        "v2": bool(v2),
        "mirror_frac": float(mirror_frac),
        "mirror_frac_observed": float(mirrored_frac_obs),
        "mirrored_clips": mirrored_n,
        "workers": workers,
        "route": (
            "source MediaPipe motion NPZ from clips/motion for each signs.json.gz "
            "gloss also in lexical_manifest; randomize body/camera/speed/noise"
            + ("; v2 articulation/timing/mirror/roll/ease-warp" if v2 else "")
            + "; emit sts_landmarks_v1. No video render. No avatar bone-quat FK."
        ),
        "approximations": approximations,
        "leak_check": leak,
        "num_clips": len(clips_out),
        "failures": failures,
        "clips": clips_out,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    log.info(
        "wrote %s clips=%d mirrored=%d (frac=%.3f) failures=%s leak_pass=%s",
        out_manifest, len(clips_out), mirrored_n, mirrored_frac_obs, failures, leak["pass"],
    )
    return doc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=None,
                    help="Variants per gloss (default 20; 60 when --v2).")
    ap.add_argument("--limit-signs", type=int, default=None, help="Cap gloss count (smoke).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-features", type=Path, default=None)
    ap.add_argument("--out-manifest", type=Path, default=None)
    ap.add_argument("--lexical-manifest", type=Path, default=DEFAULT_LEXICAL)
    ap.add_argument("--clips-index", type=Path, default=DEFAULT_CLIPS_INDEX)
    ap.add_argument(
        "--v2",
        action="store_true",
        help="Synth v2: up to K sources, extra transforms, default --n 60.",
    )
    ap.add_argument(
        "--k-sources",
        type=int,
        default=None,
        help="Max train-split source clips per gloss (default 1; 3 when --v2).",
    )
    ap.add_argument(
        "--mirror-frac",
        type=float,
        default=None,
        help="Fraction of v2 variants that apply handedness mirror (default 0; 0.25 when --v2).",
    )
    ap.add_argument(
        "--compact",
        action="store_true",
        help="Write features_v2/ and synth_manifest_v2.json (gitignored features).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Process-pool size (default 1). Use 4 for full v2 runs.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    v2 = bool(args.v2)
    n_variants = args.n if args.n is not None else (60 if v2 else 20)
    k_sources = args.k_sources if args.k_sources is not None else (3 if v2 else 1)
    mirror_frac = args.mirror_frac if args.mirror_frac is not None else (0.25 if v2 else 0.0)

    if args.compact:
        out_features = args.out_features or DEFAULT_FEATURES_V2
        out_manifest = args.out_manifest or DEFAULT_MANIFEST_V2
    else:
        out_features = args.out_features or DEFAULT_FEATURES
        out_manifest = args.out_manifest or DEFAULT_MANIFEST_OUT

    generate(
        n_variants=n_variants,
        limit_signs=args.limit_signs,
        seed=args.seed,
        out_features=out_features,
        out_manifest=out_manifest,
        lexical_path=args.lexical_manifest,
        clips_index=args.clips_index,
        v2=v2,
        k_sources=k_sources,
        mirror_frac=mirror_frac,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
