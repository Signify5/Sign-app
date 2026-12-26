"""Feature-space augmentations for sts_landmarks_v1 (64, 92) tensors.

Layout (see landmarks/NORMALIZATION.md / feature_layout()):
  Left hand  [0:43]:  presence, wrist_xy, rel_xy for landmarks 1..20
  Right hand [43:86]: same
  Pose L     [86:89]: presence, xy
  Pose R     [89:92]: presence, xy

Handedness mirror swaps Left/Right blocks and negates every x channel so the
shoulder-frame geometry stays consistent after anatomical swap.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from sign_to_speech.landmarks.normalize import FEAT_DIM, FEAT_PER_HAND, SEQ_LEN

LEFT = slice(0, FEAT_PER_HAND)          # 0:43
RIGHT = slice(FEAT_PER_HAND, FEAT_PER_HAND * 2)  # 43:86
POSE_L = slice(86, 89)
POSE_R = slice(89, 92)

# Within a 43-float hand block: x lives at wrist (1) and every even offset in 3..42
# i.e. indices 1, 3, 5, ..., 41.
_HAND_X = np.array([1] + list(range(3, FEAT_PER_HAND, 2)), dtype=np.int64)
# Within a 3-float pose block: x at offset +1
_POSE_X = 1


def mirror_handedness(feats: np.ndarray) -> np.ndarray:
    """Swap Left/Right channels and flip x (shoulder-frame mirror)."""
    out = feats.copy()
    left = feats[..., LEFT].copy()
    right = feats[..., RIGHT].copy()
    pose_l = feats[..., POSE_L].copy()
    pose_r = feats[..., POSE_R].copy()

    left[..., _HAND_X] *= -1.0
    right[..., _HAND_X] *= -1.0
    pose_l[..., _POSE_X] *= -1.0
    pose_r[..., _POSE_X] *= -1.0

    # Anatomical swap after x-flip.
    out[..., LEFT] = right
    out[..., RIGHT] = left
    out[..., POSE_L] = pose_r
    out[..., POSE_R] = pose_l
    return out


def time_warp_crop(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random temporal crop + linear resample back to SEQ_LEN (mild warp)."""
    t = feats.shape[0]
    # Keep at least 50% of the window.
    keep = int(rng.uniform(0.5, 1.0) * t)
    keep = max(8, min(t, keep))
    start = int(rng.integers(0, t - keep + 1))
    crop = feats[start:start + keep]
    if crop.shape[0] == t:
        return crop.astype(np.float32, copy=True)
    pos = np.linspace(0.0, crop.shape[0] - 1.0, t, dtype=np.float64)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, crop.shape[0] - 1)
    frac = (pos - lo).astype(np.float32)[:, None]
    a = crop[lo].astype(np.float32)
    b = crop[hi].astype(np.float32)
    return a * (1.0 - frac) + b * frac


def gaussian_jitter(feats: np.ndarray, rng: np.random.Generator, std: float = 0.02) -> np.ndarray:
    """Add Gaussian noise; leave presence channels untouched."""
    out = feats.astype(np.float32, copy=True)
    noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
    # Zero noise on presence channels: 0, 43, 86, 89
    for off in (0, FEAT_PER_HAND, 86, 89):
        noise[..., off] = 0.0
    out = out + noise
    # Re-clamp presence to {0,1}
    for off in (0, FEAT_PER_HAND, 86, 89):
        out[..., off] = (feats[..., off] >= 0.5).astype(np.float32)
    return out


def scale_rotate(
    feats: np.ndarray,
    rng: np.random.Generator,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    rot_deg: float = 12.0,
) -> np.ndarray:
    """Small isotropic scale + 2D rotation on all xy pairs (shoulder frame)."""
    out = feats.astype(np.float32, copy=True)
    scale = float(rng.uniform(*scale_range))
    theta = float(rng.uniform(-rot_deg, rot_deg)) * (np.pi / 180.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))

    def _apply_xy(block: np.ndarray, x_idx: np.ndarray) -> None:
        # x_idx are x offsets; y is x+1
        for xi in x_idx:
            yi = int(xi) + 1
            x = block[..., xi].copy()
            y = block[..., yi].copy()
            block[..., xi] = scale * (c * x - s * y)
            block[..., yi] = scale * (s * x + c * y)

    for hand_slice in (LEFT, RIGHT):
        block = out[..., hand_slice]
        _apply_xy(block, _HAND_X)
        out[..., hand_slice] = block

    for pose_slice in (POSE_L, POSE_R):
        block = out[..., pose_slice]
        x = block[..., _POSE_X].copy()
        y = block[..., _POSE_X + 1].copy()
        block[..., _POSE_X] = scale * (c * x - s * y)
        block[..., _POSE_X + 1] = scale * (s * x + c * y)
        out[..., pose_slice] = block
    return out


def random_hand_dropout(feats: np.ndarray, rng: np.random.Generator, p: float = 0.15) -> np.ndarray:
    """Zero one hand (and its pose wrist) with probability p; presence becomes 0."""
    out = feats.astype(np.float32, copy=True)
    if rng.random() >= p:
        return out
    drop_left = bool(rng.random() < 0.5)
    if drop_left:
        out[..., LEFT] = 0.0
        out[..., POSE_L] = 0.0
    else:
        out[..., RIGHT] = 0.0
        out[..., POSE_R] = 0.0
    return out


def _xy_pairs_hand() -> np.ndarray:
    """Offsets of x within a 43-float hand block (y is x+1)."""
    return _HAND_X


def body_proportion_jitter(
    feats: np.ndarray,
    rng: np.random.Generator,
    *,
    arm_range: Tuple[float, float] = (0.75, 1.30),
    forearm_range: Tuple[float, float] = (0.85, 1.20),
    hand_range: Tuple[float, float] = (0.80, 1.25),
    shoulder_jitter: Tuple[float, float] = (0.85, 1.20),
) -> np.ndarray:
    """Per-sample arm/forearm/hand scales plus shoulder-width (global) jitter.

    Applied in sts_landmarks_v1 feature space:
      - shoulder scale multiplies every xy channel (re-units the frame)
      - arm scale multiplies wrist xy (and pose wrist xy)
      - hand scale multiplies finger rel_xy
      - forearm scale blends pose-wrist toward hand-wrist (when both present)
    """
    out = feats.astype(np.float32, copy=True)
    arm = float(rng.uniform(*arm_range))
    forearm = float(rng.uniform(*forearm_range))
    hand = float(rng.uniform(*hand_range))
    shoulder = float(rng.uniform(*shoulder_jitter))

    for hand_slice, pose_slice in ((LEFT, POSE_L), (RIGHT, POSE_R)):
        block = out[..., hand_slice]
        pose = out[..., pose_slice]
        # Shoulder-width reunit + arm reach on wrist.
        block[..., 1] *= shoulder * arm
        block[..., 2] *= shoulder * arm
        # Finger bone lengths relative to wrist.
        block[..., 3:] *= shoulder * hand
        # Pose wrist: shoulder + arm, then forearm pull toward hand wrist.
        pose[..., 1] *= shoulder * arm
        pose[..., 2] *= shoulder * arm
        present_h = block[..., 0] >= 0.5
        present_p = pose[..., 0] >= 0.5
        both = present_h & present_p
        if both.any():
            # forearm>1 pushes pose wrist farther from hand wrist along the same ray.
            hx = block[both, 1]
            hy = block[both, 2]
            px = pose[both, 1]
            py = pose[both, 2]
            pose[both, 1] = hx + (px - hx) * forearm
            pose[both, 2] = hy + (py - hy) * forearm
        out[..., hand_slice] = block
        out[..., pose_slice] = pose
    return out


def affine_camera_jitter(
    feats: np.ndarray,
    rng: np.random.Generator,
    *,
    rot_deg: float = 18.0,
    shear: float = 0.12,
) -> np.ndarray:
    """Small global rotation + shear to mimic camera yaw/pitch in the shoulder plane."""
    out = feats.astype(np.float32, copy=True)
    theta = float(rng.uniform(-rot_deg, rot_deg)) * (np.pi / 180.0)
    shx = float(rng.uniform(-shear, shear))
    shy = float(rng.uniform(-shear, shear))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    # Affine: shear then rotate.
    a00, a01 = c, -s
    a10, a11 = s, c
    # Compose with shear matrix [[1, shx], [shy, 1]]
    m00 = a00 + a01 * shy
    m01 = a00 * shx + a01
    m10 = a10 + a11 * shy
    m11 = a10 * shx + a11

    def _map(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return m00 * x + m01 * y, m10 * x + m11 * y

    for hand_slice in (LEFT, RIGHT):
        block = out[..., hand_slice]
        for xi in _xy_pairs_hand():
            yi = int(xi) + 1
            nx, ny = _map(block[..., xi], block[..., yi])
            block[..., xi] = nx
            block[..., yi] = ny
        out[..., hand_slice] = block

    for pose_slice in (POSE_L, POSE_R):
        block = out[..., pose_slice]
        nx, ny = _map(block[..., _POSE_X], block[..., _POSE_X + 1])
        block[..., _POSE_X] = nx
        block[..., _POSE_X + 1] = ny
        out[..., pose_slice] = block
    return out


def speed_resample(
    feats: np.ndarray,
    rng: np.random.Generator,
    speed_range: Tuple[float, float] = (0.7, 1.4),
) -> np.ndarray:
    """Random speed change via temporal resample back to SEQ_LEN."""
    t = feats.shape[0]
    speed = float(rng.uniform(*speed_range))
    # speed>1 = faster signing = fewer source frames kept before stretch-back.
    keep = max(8, min(t, int(round(t / speed))))
    if keep == t:
        return feats.astype(np.float32, copy=True)
    pos = np.linspace(0.0, t - 1.0, keep, dtype=np.float64)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    frac = (pos - lo).astype(np.float32)[:, None]
    cropped = feats[lo].astype(np.float32) * (1.0 - frac) + feats[hi].astype(np.float32) * frac
    # Resample back to SEQ_LEN.
    pos2 = np.linspace(0.0, keep - 1.0, t, dtype=np.float64)
    lo2 = np.floor(pos2).astype(int)
    hi2 = np.minimum(lo2 + 1, keep - 1)
    frac2 = (pos2 - lo2).astype(np.float32)[:, None]
    return cropped[lo2] * (1.0 - frac2) + cropped[hi2] * frac2


def frame_dropout_interp(
    feats: np.ndarray,
    rng: np.random.Generator,
    *,
    p_frame: float = 0.12,
) -> np.ndarray:
    """Drop random frames and linearly interpolate from neighbors."""
    out = feats.astype(np.float32, copy=True)
    t = out.shape[0]
    if t < 3:
        return out
    drop = rng.random(t) < p_frame
    drop[0] = False
    drop[-1] = False
    if not drop.any():
        return out
    keep_idx = np.flatnonzero(~drop)
    all_idx = np.arange(t)
    # Interpolate each channel independently along time.
    for d in range(out.shape[1]):
        out[:, d] = np.interp(all_idx, keep_idx, out[keep_idx, d]).astype(np.float32)
    # Re-clamp presence channels to {0,1} after interp.
    for off in (0, FEAT_PER_HAND, 86, 89):
        out[:, off] = (out[:, off] >= 0.5).astype(np.float32)
    return out


def missing_hand_spans(
    feats: np.ndarray,
    rng: np.random.Generator,
    *,
    p: float = 0.35,
    max_frac: float = 0.35,
) -> np.ndarray:
    """Zero a contiguous span of one hand (and its pose wrist)."""
    out = feats.astype(np.float32, copy=True)
    if rng.random() >= p:
        return out
    t = out.shape[0]
    span = max(1, int(rng.uniform(0.05, max_frac) * t))
    start = int(rng.integers(0, max(1, t - span + 1)))
    drop_left = bool(rng.random() < 0.5)
    if drop_left:
        out[start:start + span, LEFT] = 0.0
        out[start:start + span, POSE_L] = 0.0
    else:
        out[start:start + span, RIGHT] = 0.0
        out[start:start + span, POSE_R] = 0.0
    return out


def strong_crop(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """More aggressive temporal crop (keep 35%-100%) then resample to SEQ_LEN."""
    t = feats.shape[0]
    keep = int(rng.uniform(0.35, 1.0) * t)
    keep = max(8, min(t, keep))
    start = int(rng.integers(0, t - keep + 1))
    crop = feats[start:start + keep]
    if crop.shape[0] == t:
        return crop.astype(np.float32, copy=True)
    pos = np.linspace(0.0, crop.shape[0] - 1.0, t, dtype=np.float64)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, crop.shape[0] - 1)
    frac = (pos - lo).astype(np.float32)[:, None]
    return crop[lo].astype(np.float32) * (1.0 - frac) + crop[hi].astype(np.float32) * frac


def temporal_mask_blocks(
    feats: np.ndarray,
    rng: np.random.Generator,
    *,
    p: float = 0.5,
    n_blocks: Tuple[int, int] = (1, 3),
    max_frac: float = 0.25,
) -> np.ndarray:
    """Zero one or more contiguous time blocks (temporal masking)."""
    out = feats.astype(np.float32, copy=True)
    if rng.random() >= p:
        return out
    t = out.shape[0]
    n = int(rng.integers(n_blocks[0], n_blocks[1] + 1))
    for _ in range(n):
        span = max(1, int(rng.uniform(0.04, max_frac) * t))
        start = int(rng.integers(0, max(1, t - span + 1)))
        out[start:start + span] = 0.0
    return out


def _joint_noise_scales() -> np.ndarray:
    """Per-feature noise scale: wrists higher, fingertips higher, presence 0."""
    scales = np.ones(FEAT_DIM, dtype=np.float32)
    for hand_off in (0, FEAT_PER_HAND):
        scales[hand_off] = 0.0  # presence
        scales[hand_off + 1] = 1.3  # wrist x
        scales[hand_off + 2] = 1.3  # wrist y
        # landmarks 1..20 rel_xy at offsets 3..42; distal tips get more noise.
        # tip landmarks in MediaPipe: 4, 8, 12, 16, 20 -> rel starts at lm-1.
        for tip_lm in (4, 8, 12, 16, 20):
            # rel of landmark k is at 3 + 2*(k-1) .. +1 for y
            base = hand_off + 3 + 2 * (tip_lm - 1)
            scales[base] = 1.5
            scales[base + 1] = 1.5
        for prox_lm in (1, 5, 9, 13, 17):
            base = hand_off + 3 + 2 * (prox_lm - 1)
            scales[base] = 0.8
            scales[base + 1] = 0.8
    scales[86] = 0.0
    scales[89] = 0.0
    scales[87:89] = 1.2
    scales[90:92] = 1.2
    return scales


_JOINT_SCALES = _joint_noise_scales()


def gaussian_jitter_joint_scaled(
    feats: np.ndarray,
    rng: np.random.Generator,
    std: float = 0.03,
) -> np.ndarray:
    """Gaussian noise with per-joint scale; presence channels stay binary."""
    out = feats.astype(np.float32, copy=True)
    noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
    noise = noise * _JOINT_SCALES[None, :]
    out = out + noise
    for off in (0, FEAT_PER_HAND, 86, 89):
        out[..., off] = (feats[..., off] >= 0.5).astype(np.float32)
    return out


def mixup_batch(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    alpha: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mixup over the batch. Returns x_mix, y_a, y_b, lam (soft-label pair)."""
    n = x.shape[0]
    if n < 2 or alpha <= 0:
        return x, y, y, 1.0
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)  # keep lam >= 0.5 for stabler primary label
    idx = rng.permutation(n)
    x_mix = (lam * x + (1.0 - lam) * x[idx]).astype(np.float32)
    return x_mix, y, y[idx], lam


def cutmix_time_batch(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    alpha: float = 0.4,
    max_frac: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Temporal cutmix: replace a time span with another sample's features."""
    n = x.shape[0]
    if n < 2 or alpha <= 0:
        return x, y, y, 1.0
    t = x.shape[1]
    span = max(1, int(rng.uniform(0.1, max_frac) * t))
    start = int(rng.integers(0, max(1, t - span + 1)))
    lam = 1.0 - (span / float(t))
    idx = rng.permutation(n)
    out = x.astype(np.float32, copy=True)
    out[:, start:start + span] = x[idx, start:start + span]
    return out, y, y[idx], float(lam)


# Optional extras behind --aug-extra (comma list). Off by default; does not alter
# aug-level 0/1/2 recipes. Expected effects:
#   hand_swap   : simulate left-handed signer (same as mirror_handedness)
#   small_rot   : +-8 deg in-plane rotation in shoulder frame (camera tilt)
#   speed       : 0.85-1.15 temporal stretch (signing-rate variation)
#   frame_drop  : drop 5-15% frames then resample (packet loss / low fps)
#   hand_dropout: zero one hand for 2-6 contiguous frames (occlusion)
#   joint_noise : light joint-scaled Gaussian noise
AUG_EXTRA_CHOICES = (
    "hand_swap",
    "small_rot",
    "speed",
    "frame_drop",
    "hand_dropout",
    "joint_noise",
)


def hand_swap(feats: np.ndarray) -> np.ndarray:
    """Swap Left/Right channels with x-mirror (left-handed signer simulation).

    Dims: Left[0:43] <-> Right[43:86], PoseL[86:89] <-> PoseR[89:92]; every x
    channel negated so shoulder-frame geometry stays consistent (same as
    mirror_handedness).
    """
    return mirror_handedness(feats)


def small_rot(
    feats: np.ndarray,
    rng: np.random.Generator,
    rot_deg: float = 8.0,
) -> np.ndarray:
    """In-plane rotation only (+-rot_deg), scale fixed at 1.0."""
    return scale_rotate(feats, rng, scale_range=(1.0, 1.0), rot_deg=rot_deg)


def apply_aug_extra(
    feats: np.ndarray,
    rng: np.random.Generator,
    extra: Sequence[str],
) -> np.ndarray:
    """Apply each named extra with probability 0.5 (independent)."""
    out = feats.astype(np.float32, copy=False)
    names = [str(x).strip().lower() for x in extra if str(x).strip()]
    for name in names:
        if name not in AUG_EXTRA_CHOICES:
            raise ValueError(f"unknown aug-extra {name!r}; expected one of {AUG_EXTRA_CHOICES}")
        if rng.random() >= 0.5:
            continue
        if name == "hand_swap":
            out = hand_swap(out)
        elif name == "small_rot":
            out = small_rot(out, rng, rot_deg=8.0)
        elif name == "speed":
            out = speed_resample(out, rng, speed_range=(0.85, 1.15))
        elif name == "frame_drop":
            p = float(rng.uniform(0.05, 0.15))
            out = frame_dropout_interp(out, rng, p_frame=p)
        elif name == "hand_dropout":
            # Contiguous 2-6 frame one-hand dropout.
            t = out.shape[0]
            span = int(rng.integers(2, 7))
            start = int(rng.integers(0, max(1, t - span + 1)))
            drop_left = bool(rng.random() < 0.5)
            out = out.astype(np.float32, copy=True)
            if drop_left:
                out[start : start + span, LEFT] = 0.0
                out[start : start + span, POSE_L] = 0.0
            else:
                out[start : start + span, RIGHT] = 0.0
                out[start : start + span, POSE_R] = 0.0
        elif name == "joint_noise":
            out = gaussian_jitter_joint_scaled(out, rng, std=0.02)
    return out.astype(np.float32, copy=False)


def augment_features(
    feats: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    *,
    strong: bool = False,
    level: Optional[int] = None,
    p_mirror: float = 0.5,
    p_warp: float = 0.5,
    p_jitter: float = 0.7,
    p_scale_rot: float = 0.5,
    p_hand_drop: float = 0.15,
    extra: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Apply a random subset of augmentations. Input/output shape (SEQ_LEN, FEAT_DIM).

    level 0 / strong=False: Model A mild aug.
    level 1 / strong=True: Model B --aug-strong.
    level 2: wider ranges + temporal mask + joint-scaled noise + higher hand drop.
    Time reversal is intentionally OFF (signs are directional).
    Operates in feature space so landmarks/golden tests are untouched.

    extra: optional --aug-extra names applied AFTER the level recipe; default None
    keeps aug-level 0/1/2 behavior identical to prior versions.
    """
    if feats.shape != (SEQ_LEN, FEAT_DIM):
        raise ValueError(f"expected {(SEQ_LEN, FEAT_DIM)}, got {feats.shape}")
    if rng is None:
        rng = np.random.default_rng()
    if level is None:
        level = 1 if strong else 0
    level = int(level)
    out = feats.astype(np.float32, copy=True)
    if rng.random() < p_mirror:
        out = mirror_handedness(out)
    if level >= 2:
        # Wider body / camera / speed ranges than level 1.
        if rng.random() < 0.95:
            out = body_proportion_jitter(
                out, rng,
                arm_range=(0.65, 1.40),
                forearm_range=(0.75, 1.30),
                hand_range=(0.70, 1.35),
                shoulder_jitter=(0.75, 1.30),
            )
        if rng.random() < 0.9:
            out = affine_camera_jitter(out, rng, rot_deg=25.0, shear=0.18)
        if rng.random() < 0.85:
            out = speed_resample(out, rng, speed_range=(0.55, 1.60))
        if rng.random() < 0.8:
            out = strong_crop(out, rng)
        elif rng.random() < p_warp:
            out = time_warp_crop(out, rng)
        if rng.random() < 0.7:
            out = frame_dropout_interp(out, rng, p_frame=0.18)
        if rng.random() < 0.75:
            out = temporal_mask_blocks(out, rng)
        if rng.random() < 0.9:
            out = gaussian_jitter_joint_scaled(
                out, rng, std=float(rng.uniform(0.025, 0.06))
            )
        if rng.random() < 0.6:
            out = missing_hand_spans(out, rng, p=1.0, max_frac=0.45)
        # Whole-sample one-hand dropout at a higher configurable rate.
        drop_p = max(p_hand_drop, 0.35)
        if rng.random() < drop_p:
            out = random_hand_dropout(out, rng, p=1.0)
        # NOTE: no time reversal -- signs are directional.
    elif level >= 1:
        if rng.random() < 0.9:
            out = body_proportion_jitter(out, rng)
        if rng.random() < 0.8:
            out = affine_camera_jitter(out, rng)
        if rng.random() < 0.8:
            out = speed_resample(out, rng)
        if rng.random() < 0.7:
            out = strong_crop(out, rng)
        elif rng.random() < p_warp:
            out = time_warp_crop(out, rng)
        if rng.random() < 0.6:
            out = frame_dropout_interp(out, rng)
        if rng.random() < 0.85:
            out = gaussian_jitter(out, rng, std=float(rng.uniform(0.02, 0.05)))
        if rng.random() < 0.5:
            out = missing_hand_spans(out, rng)
        if rng.random() < max(p_hand_drop, 0.25):
            out = random_hand_dropout(out, rng, p=1.0)
    else:
        if rng.random() < p_warp:
            out = time_warp_crop(out, rng)
        if rng.random() < p_scale_rot:
            out = scale_rotate(out, rng)
        if rng.random() < p_jitter:
            out = gaussian_jitter(out, rng)
        if rng.random() < p_hand_drop:
            out = random_hand_dropout(out, rng)
    if extra:
        out = apply_aug_extra(out, rng, extra)
    return out.astype(np.float32, copy=False)
