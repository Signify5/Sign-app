"""On-the-fly feature expansion for sts_landmarks_v1 (never rewrites on-disk .npy).

Base layout (see landmarks/NORMALIZATION.md), FEAT_DIM=92:
  Left  [0:43]  presence, wrist_xy, rel_xy landmarks 1..20
  Right [43:86] same
  PoseL [86:89] presence, xy
  PoseR [89:92] presence, xy

MediaPipe hand landmark indices within a hand:
  0=wrist, tips={4,8,12,16,20}. Absolute tip = wrist + rel(tip).

Feature sets (--feature-set):
  base     : (T, 92) unchanged
  vel      : base + first-difference of all 92 channels (pad t=0 with 0)
             dim = 184
  vel_geo  : vel + geometry channels (see GEO_* index map below)
             dim = 229

Geometry channel index map within the geo block (appended after vel):
  Per hand (Left then Right), 21 floats each:
    0..4   fingertip-to-wrist distances (tips 4,8,12,16,20)
    5..8   thumb-tip to other tips (8,12,16,20)
    9..13  fingertip-to-nose distances
    14     wrist-to-nose
    15     wrist-to-chin
    16..20 per-finger flexion angles (radians, thumb..pinky)
  Then shared:
    42     hand-to-hand wrist distance
    43     left_valid  (1 if Left.presence >= 0.5 else 0)
    44     right_valid

sts_landmarks_v1 has no face landmarks. Nose/chin are fixed anatomical anchors
in the shoulder-normalized frame (origin = mid-shoulder, y increases down):
  NOSE = (0.0, -0.45), CHIN = (0.0, -0.15)
Missing hand frames: that hand's geometry channels are 0; validity mask = 0.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from sign_to_speech.landmarks.normalize import FEAT_DIM, FEAT_PER_HAND, SEQ_LEN

FEATURE_SETS = ("base", "vel", "vel_geo")

# MediaPipe tip landmark indices; rel of tip k lives at offset 3+2*(k-1).
TIPS = (4, 8, 12, 16, 20)
# Finger chains (MCP, PIP, TIP) for flexion; thumb uses 1-2-3-4.
FINGER_CHAINS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)

NOSE_XY = np.array([0.0, -0.45], dtype=np.float32)
CHIN_XY = np.array([0.0, -0.15], dtype=np.float32)

GEO_PER_HAND = 21
GEO_SHARED = 3  # hh_dist + left_valid + right_valid
GEO_DIM = GEO_PER_HAND * 2 + GEO_SHARED  # 45
VEL_DIM = FEAT_DIM * 2  # 184
VEL_GEO_DIM = VEL_DIM + GEO_DIM  # 229


def feat_dim_for(feature_set: str) -> int:
    fs = str(feature_set).lower()
    if fs == "base":
        return FEAT_DIM
    if fs == "vel":
        return VEL_DIM
    if fs == "vel_geo":
        return VEL_GEO_DIM
    raise ValueError(f"unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}")


def _rel_offset(lm: int) -> int:
    """Offset of landmark lm's relative-x within a 43-float hand block (y at +1)."""
    if lm < 1 or lm > 20:
        raise ValueError(f"rel landmark must be 1..20, got {lm}")
    return 3 + 2 * (lm - 1)


def _hand_abs_xy(hand: np.ndarray, lm: int) -> np.ndarray:
    """Absolute shoulder-frame xy for landmark lm. hand: (..., 43)."""
    wx = hand[..., 1]
    wy = hand[..., 2]
    if lm == 0:
        return np.stack([wx, wy], axis=-1)
    off = _rel_offset(lm)
    return np.stack([wx + hand[..., off], wy + hand[..., off + 1]], axis=-1)


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1).astype(np.float32)


def _flexion_angle(hand: np.ndarray, chain: Tuple[int, int, int, int]) -> np.ndarray:
    """Angle at PIP between MCP->PIP and PIP->TIP (radians in [0, pi])."""
    mcp = _hand_abs_xy(hand, chain[0])
    pip = _hand_abs_xy(hand, chain[1] if len(chain) == 4 else chain[1])
    # Use PIP = chain[1] for 4-point, tip = chain[-1]; for thumb 1-2-3-4 use 2 as PIP-ish.
    pip = _hand_abs_xy(hand, chain[1])
    tip = _hand_abs_xy(hand, chain[-1])
    v1 = pip - mcp
    v2 = tip - pip
    # Cross and dot in 2D.
    cross = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
    dot = v1[..., 0] * v2[..., 0] + v1[..., 1] * v2[..., 1]
    ang = np.arctan2(np.abs(cross), dot)
    # arctan2(|cross|, dot) already in [0, pi]
    return ang.astype(np.float32)


def geometry_channels(feats: np.ndarray) -> np.ndarray:
    """Compute (T, GEO_DIM) geometry from (T, 92) base features."""
    if feats.ndim != 2 or feats.shape[-1] != FEAT_DIM:
        raise ValueError(f"expected (T, {FEAT_DIM}), got {feats.shape}")
    t = feats.shape[0]
    out = np.zeros((t, GEO_DIM), dtype=np.float32)
    left = feats[:, 0:FEAT_PER_HAND]
    right = feats[:, FEAT_PER_HAND : FEAT_PER_HAND * 2]
    left_ok = left[:, 0] >= 0.5
    right_ok = right[:, 0] >= 0.5

    def _fill_hand(hand: np.ndarray, ok: np.ndarray, dest: np.ndarray) -> None:
        if not ok.any():
            return
        wrist = _hand_abs_xy(hand, 0)
        tips_abs = [_hand_abs_xy(hand, tip) for tip in TIPS]
        # tip-to-wrist
        for i, tip_xy in enumerate(tips_abs):
            dest[:, i] = _dist(tip_xy, wrist)
        # thumb to other tips
        thumb = tips_abs[0]
        for i, tip_xy in enumerate(tips_abs[1:]):
            dest[:, 5 + i] = _dist(thumb, tip_xy)
        nose = NOSE_XY.reshape(1, 2)
        chin = CHIN_XY.reshape(1, 2)
        for i, tip_xy in enumerate(tips_abs):
            dest[:, 9 + i] = _dist(tip_xy, nose)
        dest[:, 14] = _dist(wrist, nose)
        dest[:, 15] = _dist(wrist, chin)
        for i, chain in enumerate(FINGER_CHAINS):
            dest[:, 16 + i] = _flexion_angle(hand, chain)
        dest[~ok] = 0.0

    left_geo = out[:, 0:GEO_PER_HAND]
    right_geo = out[:, GEO_PER_HAND : GEO_PER_HAND * 2]
    _fill_hand(left, left_ok, left_geo)
    _fill_hand(right, right_ok, right_geo)

    # Hand-to-hand only when both present.
    both = left_ok & right_ok
    if both.any():
        lw = _hand_abs_xy(left, 0)
        rw = _hand_abs_xy(right, 0)
        out[both, 42] = _dist(lw[both], rw[both])
    out[:, 43] = left_ok.astype(np.float32)
    out[:, 44] = right_ok.astype(np.float32)
    return out


def velocity_channels(feats: np.ndarray) -> np.ndarray:
    """First-difference along time; t=0 padded with zeros. Shape (T, 92)."""
    vel = np.zeros_like(feats, dtype=np.float32)
    vel[1:] = feats[1:].astype(np.float32) - feats[:-1].astype(np.float32)
    return vel


def expand_features(feats: np.ndarray, feature_set: str = "base") -> np.ndarray:
    """Expand (T, 92) -> (T, feat_dim_for(feature_set))."""
    fs = str(feature_set).lower()
    if feats.shape != (SEQ_LEN, FEAT_DIM) and not (
        feats.ndim == 2 and feats.shape[1] == FEAT_DIM
    ):
        # Allow any T for flexibility; training uses SEQ_LEN.
        if feats.ndim != 2 or feats.shape[1] != FEAT_DIM:
            raise ValueError(f"expected (T, {FEAT_DIM}), got {feats.shape}")
    base = feats.astype(np.float32, copy=False)
    if fs == "base":
        return np.asarray(base, dtype=np.float32)
    vel = velocity_channels(base)
    if fs == "vel":
        return np.concatenate([base, vel], axis=-1)
    if fs == "vel_geo":
        geo = geometry_channels(base)
        return np.concatenate([base, vel, geo], axis=-1)
    raise ValueError(f"unknown feature_set {feature_set!r}")


def expand_features_torch(x, feature_set: str = "base"):
    """Batched torch expand: x (B, T, 92) -> (B, T, F). Falls back via numpy."""
    import torch

    fs = str(feature_set).lower()
    if fs == "base":
        return x
    # Per-sample numpy path keeps geometry logic single-sourced.
    arr = x.detach().cpu().numpy()
    out = np.stack([expand_features(arr[i], fs) for i in range(arr.shape[0])], axis=0)
    return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
