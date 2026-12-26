"""In-memory / GPU-resident data pipeline matching data.py + augment.py + features_extra.

Loads all (64, 92) clips once into a contiguous tensor, caches to disk, samples with
index tensors (no DataLoader workers), and applies batched GPU aug + feature expand.

Does not modify data.py / augment.py / features_extra.py.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from sign_to_speech.landmarks.normalize import FEAT_DIM, FEAT_PER_HAND, SEQ_LEN
from sign_to_speech.train.augment import AUG_EXTRA_CHOICES
from sign_to_speech.train.data import (
    DEFAULT_SOURCE_MAX_SHARE,
    SOURCE_PRIORITY,
    _base_sample_weights,
    _cap_source_shares,
)
from sign_to_speech.train.features_extra import (
    CHIN_XY,
    FINGER_CHAINS,
    GEO_DIM,
    GEO_PER_HAND,
    NOSE_XY,
    TIPS,
    VEL_DIM,
    VEL_GEO_DIM,
    feat_dim_for,
)

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(__file__).resolve().parent / "cache"

LEFT = slice(0, FEAT_PER_HAND)
RIGHT = slice(FEAT_PER_HAND, FEAT_PER_HAND * 2)
POSE_L = slice(86, 89)
POSE_R = slice(89, 92)
_HAND_X = torch.tensor([1] + list(range(3, FEAT_PER_HAND, 2)), dtype=torch.long)
_PRESENCE = (0, FEAT_PER_HAND, 86, 89)

log = logging.getLogger("sign_to_speech.train.fast_data")


# ---------------------------------------------------------------------------
# Cache key / load
# ---------------------------------------------------------------------------


def _manifest_fingerprint(paths: Sequence[Optional[Path]]) -> str:
    h = hashlib.sha256()
    for p in paths:
        if p is None:
            h.update(b"none\0")
            continue
        p = Path(p)
        h.update(str(p.resolve()).encode("utf-8", errors="replace"))
        h.update(b"\0")
        if p.is_file():
            st = p.stat()
            h.update(str(st.st_mtime_ns).encode("ascii"))
            h.update(b"\0")
            h.update(str(st.st_size).encode("ascii"))
        else:
            h.update(b"missing")
        h.update(b"\n")
    return h.hexdigest()[:24]


def cache_paths(cache_key: str) -> Tuple[Path, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{cache_key}.npy", CACHE_DIR / f"{cache_key}.index.json"


def _load_one(path: str) -> Tuple[Optional[np.ndarray], str]:
    try:
        arr = np.load(path)
    except Exception as exc:  # noqa: BLE001
        return None, f"load_error:{exc}"
    if arr.shape != (SEQ_LEN, FEAT_DIM):
        return None, f"bad_shape:{arr.shape}"
    return np.asarray(arr, dtype=np.float32), "ok"


def load_features_parallel(
    feature_paths: Sequence[str],
    *,
    max_workers: int = 8,
) -> Tuple[np.ndarray, List[int], Dict[str, int]]:
    """Load (64, 92) arrays; skip missing/wrong-sized. Returns stacked, keep_idx, counts."""
    n = len(feature_paths)
    slots: List[Optional[np.ndarray]] = [None] * n
    counts = {"ok": 0, "missing": 0, "bad_shape": 0, "load_error": 0}
    lock = threading.Lock()

    def _job(i: int, path: str) -> None:
        p = Path(path)
        if not p.is_file():
            with lock:
                counts["missing"] += 1
            return
        arr, status = _load_one(str(p))
        with lock:
            if arr is None:
                key = "bad_shape" if status.startswith("bad_shape") else "load_error"
                counts[key] += 1
            else:
                slots[i] = arr
                counts["ok"] += 1

    workers = max(1, min(int(max_workers), 32, max(1, n)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, i, path) for i, path in enumerate(feature_paths)]
        for f in as_completed(futs):
            f.result()

    keep_idx = [i for i, a in enumerate(slots) if a is not None]
    if not keep_idx:
        stacked = np.zeros((0, SEQ_LEN, FEAT_DIM), dtype=np.float32)
    else:
        stacked = np.stack([slots[i] for i in keep_idx], axis=0)
    return stacked, keep_idx, counts


@dataclass
class ClipIndex:
    """Per-clip metadata aligned with the stacked feature tensor rows."""

    gloss: List[str] = field(default_factory=list)
    label: List[int] = field(default_factory=list)
    source: List[str] = field(default_factory=list)
    split: List[str] = field(default_factory=list)
    variant: List[str] = field(default_factory=list)
    clip_id: List[str] = field(default_factory=list)
    feature_path: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.gloss)

    def to_json(self) -> Dict[str, Any]:
        return {
            "gloss": self.gloss,
            "label": self.label,
            "source": self.source,
            "split": self.split,
            "variant": self.variant,
            "clip_id": self.clip_id,
            "feature_path": self.feature_path,
        }

    @classmethod
    def from_json(cls, doc: Dict[str, Any]) -> "ClipIndex":
        return cls(
            gloss=list(doc["gloss"]),
            label=[int(x) for x in doc["label"]],
            source=list(doc["source"]),
            split=list(doc["split"]),
            variant=list(doc.get("variant") or [""] * len(doc["gloss"])),
            clip_id=list(doc.get("clip_id") or [""] * len(doc["gloss"])),
            feature_path=list(doc.get("feature_path") or [""] * len(doc["gloss"])),
        )


@dataclass
class FastCache:
    feats: torch.Tensor  # (N, 64, 92) float32
    index: ClipIndex
    cache_key: str
    load_counts: Dict[str, int] = field(default_factory=dict)
    on_gpu: bool = False

    @property
    def n(self) -> int:
        return int(self.feats.shape[0])


def build_or_load_cache(
    clips: Sequence[dict],
    class_to_idx: Dict[str, int],
    *,
    manifest_paths: Sequence[Optional[Path]],
    device: torch.device,
    data_on_gpu: str = "auto",
    max_workers: int = 8,
    force_rebuild: bool = False,
) -> FastCache:
    """Stack all resolvable clips; disk-cache under train/cache/<hash>.npy."""
    cache_key = _manifest_fingerprint(list(manifest_paths) + [Path(f"n={len(clips)}")])
    # Include sorted feature paths + class keys so clip edits invalidate.
    path_blob = "\n".join(
        f"{c.get('clip_id')}|{c.get('feature_path')}|{c.get('gloss')}|{c.get('split')}"
        for c in clips
    )
    cache_key = hashlib.sha256(
        (cache_key + "\n" + path_blob).encode("utf-8", errors="replace")
    ).hexdigest()[:24]

    npy_path, idx_path = cache_paths(cache_key)
    if (
        not force_rebuild
        and npy_path.is_file()
        and idx_path.is_file()
    ):
        log.info("loading feature cache %s", npy_path)
        arr = np.load(str(npy_path), mmap_mode=None)
        if arr.dtype != np.float32:
            arr = np.asarray(arr, dtype=np.float32)
        index = ClipIndex.from_json(json.loads(idx_path.read_text(encoding="utf-8")))
        if len(index) != arr.shape[0]:
            log.warning("cache index length mismatch; rebuilding")
        else:
            feats = torch.from_numpy(np.ascontiguousarray(arr))
            return _place_cache(
                FastCache(feats=feats, index=index, cache_key=cache_key, load_counts={"ok": len(index), "from_disk": 1}),
                device=device,
                data_on_gpu=data_on_gpu,
            )

    paths = [str(c["feature_path"]) for c in clips]
    stacked, keep_idx, counts = load_features_parallel(paths, max_workers=max_workers)
    log.info(
        "feature load ok=%d missing=%d bad_shape=%d load_error=%d",
        counts.get("ok", 0),
        counts.get("missing", 0),
        counts.get("bad_shape", 0),
        counts.get("load_error", 0),
    )
    index = ClipIndex()
    for i in keep_idx:
        c = clips[i]
        g = c["gloss"]
        if g not in class_to_idx:
            continue
        index.gloss.append(g)
        index.label.append(int(class_to_idx[g]))
        index.source.append(str(c.get("source") or "unknown"))
        index.split.append(str(c.get("split") or "train"))
        index.variant.append(str(c.get("variant") or ""))
        index.clip_id.append(str(c.get("clip_id") or ""))
        index.feature_path.append(str(c.get("feature_path") or ""))
    # If some keep_idx rows were dropped for missing class, re-stack.
    if len(index) != stacked.shape[0]:
        # Rebuild keep from class filter only (same order as keep_idx).
        kept_rows = []
        new_index = ClipIndex()
        for j, i in enumerate(keep_idx):
            c = clips[i]
            g = c["gloss"]
            if g not in class_to_idx:
                continue
            kept_rows.append(j)
            new_index.gloss.append(g)
            new_index.label.append(int(class_to_idx[g]))
            new_index.source.append(str(c.get("source") or "unknown"))
            new_index.split.append(str(c.get("split") or "train"))
            new_index.variant.append(str(c.get("variant") or ""))
            new_index.clip_id.append(str(c.get("clip_id") or ""))
            new_index.feature_path.append(str(c.get("feature_path") or ""))
        stacked = stacked[kept_rows] if kept_rows else stacked[:0]
        index = new_index

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(npy_path), stacked)
    idx_path.write_text(json.dumps(index.to_json()) + "\n", encoding="utf-8")
    log.info("wrote cache %s rows=%d", npy_path, stacked.shape[0])

    feats = torch.from_numpy(np.ascontiguousarray(stacked))
    return _place_cache(
        FastCache(feats=feats, index=index, cache_key=cache_key, load_counts=counts),
        device=device,
        data_on_gpu=data_on_gpu,
    )


def _place_cache(
    cache: FastCache,
    *,
    device: torch.device,
    data_on_gpu: str = "auto",
) -> FastCache:
    mode = str(data_on_gpu or "auto").lower()
    want_gpu = False
    if mode in ("1", "true", "yes", "gpu", "on"):
        want_gpu = True
    elif mode in ("0", "false", "no", "cpu", "off"):
        want_gpu = False
    else:
        # auto
        if device.type == "cuda" and torch.cuda.is_available():
            bytes_needed = cache.feats.numel() * 4
            free, _total = torch.cuda.mem_get_info(device)
            # Leave 1.5 GB headroom for model + activations.
            want_gpu = free > bytes_needed + int(1.5 * 1024**3)
            log.info(
                "data-on-gpu auto: need=%.2fGB free=%.2fGB -> %s",
                bytes_needed / 1024**3,
                free / 1024**3,
                "gpu" if want_gpu else "pinned_cpu",
            )
        else:
            want_gpu = False

    if want_gpu and device.type == "cuda":
        cache.feats = cache.feats.to(device, non_blocking=True)
        cache.on_gpu = True
    else:
        cache.feats = cache.feats.pin_memory() if torch.cuda.is_available() else cache.feats
        cache.on_gpu = False
    return cache


# ---------------------------------------------------------------------------
# Index filtering / sampling (mirrors data.py)
# ---------------------------------------------------------------------------


def split_indices(index: ClipIndex) -> Dict[str, torch.Tensor]:
    by: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for i, sp in enumerate(index.split):
        if sp in by:
            by[sp].append(i)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in by.items() if v}


def filter_indices_by_classes(
    indices: torch.Tensor,
    index: ClipIndex,
    allowed_classes: Optional[Sequence[str]],
) -> torch.Tensor:
    if allowed_classes is None:
        return indices
    allowed = set(allowed_classes)
    keep = [int(i) for i in indices.tolist() if index.gloss[int(i)] in allowed]
    return torch.tensor(keep, dtype=torch.long)


def sample_weights_for_indices(
    indices: Sequence[int],
    index: ClipIndex,
    *,
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
) -> torch.Tensor:
    """Same recipe as data._base_sample_weights + optional source cap."""
    # Build a lightweight stand-in with .clips for reuse of data.py helpers.
    class _DS:
        def __init__(self, clips: List[dict]) -> None:
            self.clips = clips

    clips = []
    for i in indices:
        clips.append(
            {
                "gloss": index.gloss[i],
                "source": index.source[i],
                "variant": index.variant[i],
            }
        )
    ds = _DS(clips)
    weights = _base_sample_weights(
        ds, synth_weight=synth_weight, degraded_weight=degraded_weight  # type: ignore[arg-type]
    )
    if source_balance:
        sources = [c["source"] for c in clips]
        weights = _cap_source_shares(
            weights, sources, max_share=float(source_max_share), priority=SOURCE_PRIORITY
        )
    return torch.as_tensor(weights, dtype=torch.double)


def sample_epoch_indices(
    pool: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_samples: int,
    seed: int,
) -> torch.Tensor:
    """Weighted multinomial with replacement; torch.Generator seeded by seed."""
    if pool.numel() == 0:
        return pool
    g = torch.Generator()
    g.manual_seed(int(seed))
    n = max(1, int(num_samples))
    # Sample into the pool's local positions, then map to global indices.
    local = torch.multinomial(weights, num_samples=n, replacement=True, generator=g)
    return pool[local]


# ---------------------------------------------------------------------------
# Batched feature expansion (GPU)
# ---------------------------------------------------------------------------


def _rel_offset(lm: int) -> int:
    return 3 + 2 * (lm - 1)


def _hand_abs_xy_torch(hand: torch.Tensor, lm: int) -> torch.Tensor:
    """hand (..., 43) -> (..., 2) absolute xy."""
    wx = hand[..., 1]
    wy = hand[..., 2]
    if lm == 0:
        return torch.stack([wx, wy], dim=-1)
    off = _rel_offset(lm)
    return torch.stack([wx + hand[..., off], wy + hand[..., off + 1]], dim=-1)


def _dist_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(a - b, dim=-1)


def _flexion_angle_torch(hand: torch.Tensor, chain: Tuple[int, int, int, int]) -> torch.Tensor:
    mcp = _hand_abs_xy_torch(hand, chain[0])
    pip = _hand_abs_xy_torch(hand, chain[1])
    tip = _hand_abs_xy_torch(hand, chain[-1])
    v1 = pip - mcp
    v2 = tip - pip
    cross = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
    dot = v1[..., 0] * v2[..., 0] + v1[..., 1] * v2[..., 1]
    return torch.atan2(torch.abs(cross), dot)


def geometry_channels_torch(feats: torch.Tensor) -> torch.Tensor:
    """feats (B, T, 92) -> (B, T, GEO_DIM)."""
    if feats.shape[-1] != FEAT_DIM:
        raise ValueError(f"expected last dim {FEAT_DIM}, got {feats.shape}")
    b, t, _ = feats.shape
    out = torch.zeros(b, t, GEO_DIM, device=feats.device, dtype=feats.dtype)
    left = feats[..., 0:FEAT_PER_HAND]
    right = feats[..., FEAT_PER_HAND : FEAT_PER_HAND * 2]
    left_ok = left[..., 0] >= 0.5
    right_ok = right[..., 0] >= 0.5
    nose = torch.tensor(NOSE_XY, device=feats.device, dtype=feats.dtype)
    chin = torch.tensor(CHIN_XY, device=feats.device, dtype=feats.dtype)

    def _fill(hand: torch.Tensor, ok: torch.Tensor, dest: torch.Tensor) -> None:
        wrist = _hand_abs_xy_torch(hand, 0)
        tips_abs = [_hand_abs_xy_torch(hand, tip) for tip in TIPS]
        for i, tip_xy in enumerate(tips_abs):
            dest[..., i] = _dist_torch(tip_xy, wrist)
        thumb = tips_abs[0]
        for i, tip_xy in enumerate(tips_abs[1:]):
            dest[..., 5 + i] = _dist_torch(thumb, tip_xy)
        for i, tip_xy in enumerate(tips_abs):
            dest[..., 9 + i] = _dist_torch(tip_xy, nose)
        dest[..., 14] = _dist_torch(wrist, nose)
        dest[..., 15] = _dist_torch(wrist, chin)
        for i, chain in enumerate(FINGER_CHAINS):
            dest[..., 16 + i] = _flexion_angle_torch(hand, chain)
        dest[~ok] = 0.0

    _fill(left, left_ok, out[..., 0:GEO_PER_HAND])
    _fill(right, right_ok, out[..., GEO_PER_HAND : GEO_PER_HAND * 2])
    both = left_ok & right_ok
    if both.any():
        lw = _hand_abs_xy_torch(left, 0)
        rw = _hand_abs_xy_torch(right, 0)
        hh = _dist_torch(lw, rw)
        out[..., 42] = torch.where(both, hh, out[..., 42])
    out[..., 43] = left_ok.to(dtype=feats.dtype)
    out[..., 44] = right_ok.to(dtype=feats.dtype)
    return out


def velocity_channels_torch(feats: torch.Tensor) -> torch.Tensor:
    vel = torch.zeros_like(feats)
    vel[:, 1:] = feats[:, 1:] - feats[:, :-1]
    return vel


def expand_features_batched(feats: torch.Tensor, feature_set: str = "base") -> torch.Tensor:
    """Batched GPU expand: (B, T, 92) -> (B, T, F)."""
    fs = str(feature_set).lower()
    if fs == "base":
        return feats
    vel = velocity_channels_torch(feats)
    if fs == "vel":
        return torch.cat([feats, vel], dim=-1)
    if fs == "vel_geo":
        geo = geometry_channels_torch(feats)
        return torch.cat([feats, vel, geo], dim=-1)
    raise ValueError(f"unknown feature_set {feature_set!r}")


# ---------------------------------------------------------------------------
# Batched GPU augmentation (levels 0 / 1 + aug-extra)
# ---------------------------------------------------------------------------


def _bernoulli(gen: torch.Generator, shape: Tuple[int, ...], p: float, device: torch.device) -> torch.Tensor:
    if p <= 0:
        return torch.zeros(shape, device=device, dtype=torch.bool)
    if p >= 1:
        return torch.ones(shape, device=device, dtype=torch.bool)
    u = torch.rand(shape, generator=gen, device="cpu").to(device)
    return u < float(p)


def _uniform(gen: torch.Generator, shape: Tuple[int, ...], low: float, high: float, device: torch.device) -> torch.Tensor:
    u = torch.rand(shape, generator=gen, device="cpu").to(device)
    return u * (high - low) + low


def _randint(gen: torch.Generator, shape: Tuple[int, ...], low: int, high: int, device: torch.device) -> torch.Tensor:
    """Integer uniform in [low, high) on CPU generator then move."""
    if high <= low:
        return torch.full(shape, low, device=device, dtype=torch.long)
    u = torch.randint(low, high, shape, generator=gen, device="cpu", dtype=torch.long)
    return u.to(device)


def mirror_handedness_batched(feats: torch.Tensor) -> torch.Tensor:
    """Swap L/R and negate x channels. feats (B, T, 92)."""
    out = feats.clone()
    hand_x = _HAND_X.to(feats.device)
    left = feats[..., LEFT].clone()
    right = feats[..., RIGHT].clone()
    pose_l = feats[..., POSE_L].clone()
    pose_r = feats[..., POSE_R].clone()
    left[..., hand_x] *= -1.0
    right[..., hand_x] *= -1.0
    pose_l[..., 1] *= -1.0
    pose_r[..., 1] *= -1.0
    out[..., LEFT] = right
    out[..., RIGHT] = left
    out[..., POSE_L] = pose_r
    out[..., POSE_R] = pose_l
    return out


def _temporal_resample(
    feats: torch.Tensor,
    starts: torch.Tensor,
    keeps: torch.Tensor,
) -> torch.Tensor:
    """Crop [start, start+keep) per row and linearly resample to SEQ_LEN."""
    b, t, f = feats.shape
    device = feats.device
    dtype = feats.dtype
    # pos in crop-local coords [0, keep-1]
    arange = torch.arange(SEQ_LEN, device=device, dtype=dtype).unsqueeze(0).expand(b, -1)
    keep_f = keeps.to(dtype=dtype).clamp(min=1.0)
    # when keep==1, pos stays 0
    denom = (keep_f - 1.0).clamp(min=1e-6)
    pos = arange * denom.unsqueeze(1) / float(max(SEQ_LEN - 1, 1))
    # For keep==1, force pos=0
    pos = torch.where(keep_f.unsqueeze(1) <= 1.0, torch.zeros_like(pos), pos)
    abs_pos = starts.to(dtype=dtype).unsqueeze(1) + pos
    abs_pos = abs_pos.clamp(0.0, float(t - 1))
    lo = abs_pos.floor().long().clamp(0, t - 1)
    hi = (lo + 1).clamp(0, t - 1)
    frac = (abs_pos - lo.to(dtype)).unsqueeze(-1)
    lo_e = lo.unsqueeze(-1).expand(-1, -1, f)
    hi_e = hi.unsqueeze(-1).expand(-1, -1, f)
    a = torch.gather(feats, 1, lo_e)
    b_ = torch.gather(feats, 1, hi_e)
    return a * (1.0 - frac) + b_ * frac


def time_warp_crop_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    keep_lo: float = 0.5,
    keep_hi: float = 1.0,
) -> torch.Tensor:
    b, t, _ = feats.shape
    device = feats.device
    keep_frac = _uniform(gen, (b,), keep_lo, keep_hi, device)
    keeps = (keep_frac * t).long().clamp(8, t)
    # start in [0, t-keep]
    max_start = (t - keeps).clamp(min=0)
    # random fraction * (max_start+1)
    u = torch.rand(b, generator=gen, device="cpu").to(device)
    starts = (u * (max_start.to(u.dtype) + 1.0)).long().clamp(min=0)
    starts = torch.minimum(starts, max_start)
    return _temporal_resample(feats, starts, keeps)


def gaussian_jitter_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    std: Union[float, torch.Tensor] = 0.02,
) -> torch.Tensor:
    b, t, f = feats.shape
    device = feats.device
    if isinstance(std, torch.Tensor):
        std_t = std.to(device=device, dtype=feats.dtype).view(-1, 1, 1)
    else:
        std_t = float(std)
    noise = torch.randn(b, t, f, generator=gen, device="cpu").to(device=device, dtype=feats.dtype)
    noise = noise * std_t
    for off in _PRESENCE:
        noise[..., off] = 0.0
    out = feats + noise
    for off in _PRESENCE:
        out[..., off] = (feats[..., off] >= 0.5).to(dtype=feats.dtype)
    return out


def scale_rotate_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    scale_lo: float = 0.85,
    scale_hi: float = 1.15,
    rot_deg: float = 12.0,
    fixed_scale: Optional[float] = None,
) -> torch.Tensor:
    b = feats.shape[0]
    device = feats.device
    dtype = feats.dtype
    if fixed_scale is not None:
        scale = torch.full((b,), float(fixed_scale), device=device, dtype=dtype)
    else:
        scale = _uniform(gen, (b,), scale_lo, scale_hi, device).to(dtype)
    theta = _uniform(gen, (b,), -rot_deg, rot_deg, device).to(dtype) * (3.141592653589793 / 180.0)
    c = torch.cos(theta)
    s = torch.sin(theta)
    out = feats.clone()
    hand_x = _HAND_X.to(device)

    def _apply_block(block: torch.Tensor, x_idx: torch.Tensor) -> torch.Tensor:
        # block (B, T, D)
        for xi in x_idx.tolist():
            yi = int(xi) + 1
            x = block[..., xi]
            y = block[..., yi]
            nx = scale[:, None] * (c[:, None] * x - s[:, None] * y)
            ny = scale[:, None] * (s[:, None] * x + c[:, None] * y)
            block[..., xi] = nx
            block[..., yi] = ny
        return block

    for hand_sl in (LEFT, RIGHT):
        block = out[..., hand_sl].clone()
        out[..., hand_sl] = _apply_block(block, hand_x)
    for pose_sl in (POSE_L, POSE_R):
        block = out[..., pose_sl].clone()
        x = block[..., 1]
        y = block[..., 2]
        nx = scale[:, None] * (c[:, None] * x - s[:, None] * y)
        ny = scale[:, None] * (s[:, None] * x + c[:, None] * y)
        block[..., 1] = nx
        block[..., 2] = ny
        out[..., pose_sl] = block
    return out


def random_hand_dropout_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    force: bool = True,
) -> torch.Tensor:
    """Zero one entire hand (+ pose wrist) per sample. force=True always drops."""
    b = feats.shape[0]
    device = feats.device
    out = feats.clone()
    drop_left = torch.rand(b, generator=gen, device="cpu").to(device) < 0.5
    left_mask = drop_left.view(b, 1, 1)
    right_mask = (~drop_left).view(b, 1, 1)
    zeros_h = torch.zeros(b, feats.shape[1], FEAT_PER_HAND, device=device, dtype=feats.dtype)
    zeros_p = torch.zeros(b, feats.shape[1], 3, device=device, dtype=feats.dtype)
    out[..., LEFT] = torch.where(left_mask, zeros_h, out[..., LEFT])
    out[..., POSE_L] = torch.where(left_mask, zeros_p, out[..., POSE_L])
    out[..., RIGHT] = torch.where(right_mask, zeros_h, out[..., RIGHT])
    out[..., POSE_R] = torch.where(right_mask, zeros_p, out[..., POSE_R])
    if not force:
        # caller blends via mask
        pass
    return out


def body_proportion_jitter_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    arm_range: Tuple[float, float] = (0.75, 1.30),
    forearm_range: Tuple[float, float] = (0.85, 1.20),
    hand_range: Tuple[float, float] = (0.80, 1.25),
    shoulder_jitter: Tuple[float, float] = (0.85, 1.20),
) -> torch.Tensor:
    b = feats.shape[0]
    device = feats.device
    dtype = feats.dtype
    arm = _uniform(gen, (b,), *arm_range, device).to(dtype)
    forearm = _uniform(gen, (b,), *forearm_range, device).to(dtype)
    hand = _uniform(gen, (b,), *hand_range, device).to(dtype)
    shoulder = _uniform(gen, (b,), *shoulder_jitter, device).to(dtype)
    out = feats.clone()
    for hand_sl, pose_sl in ((LEFT, POSE_L), (RIGHT, POSE_R)):
        block = out[..., hand_sl].clone()
        pose = out[..., pose_sl].clone()
        sa = (shoulder * arm).view(b, 1)
        sh = (shoulder * hand).view(b, 1)
        block[..., 1] = block[..., 1] * sa
        block[..., 2] = block[..., 2] * sa
        block[..., 3:] = block[..., 3:] * sh.unsqueeze(-1)
        pose[..., 1] = pose[..., 1] * sa
        pose[..., 2] = pose[..., 2] * sa
        present_h = block[..., 0] >= 0.5
        present_p = pose[..., 0] >= 0.5
        both = present_h & present_p
        hx = block[..., 1]
        hy = block[..., 2]
        px = pose[..., 1]
        py = pose[..., 2]
        ff = forearm.view(b, 1)
        pose[..., 1] = torch.where(both, hx + (px - hx) * ff, pose[..., 1])
        pose[..., 2] = torch.where(both, hy + (py - hy) * ff, pose[..., 2])
        out[..., hand_sl] = block
        out[..., pose_sl] = pose
    return out


def affine_camera_jitter_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    rot_deg: float = 18.0,
    shear: float = 0.12,
) -> torch.Tensor:
    b = feats.shape[0]
    device = feats.device
    dtype = feats.dtype
    theta = _uniform(gen, (b,), -rot_deg, rot_deg, device).to(dtype) * (3.141592653589793 / 180.0)
    shx = _uniform(gen, (b,), -shear, shear, device).to(dtype)
    shy = _uniform(gen, (b,), -shear, shear, device).to(dtype)
    c = torch.cos(theta)
    s = torch.sin(theta)
    a00, a01 = c, -s
    a10, a11 = s, c
    m00 = a00 + a01 * shy
    m01 = a00 * shx + a01
    m10 = a10 + a11 * shy
    m11 = a10 * shx + a11
    out = feats.clone()
    hand_x = _HAND_X.to(device)

    def _map(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x,y (B, T); m (B,)
        nx = m00[:, None] * x + m01[:, None] * y
        ny = m10[:, None] * x + m11[:, None] * y
        return nx, ny

    for hand_sl in (LEFT, RIGHT):
        block = out[..., hand_sl].clone()
        for xi in hand_x.tolist():
            yi = int(xi) + 1
            nx, ny = _map(block[..., xi], block[..., yi])
            block[..., xi] = nx
            block[..., yi] = ny
        out[..., hand_sl] = block
    for pose_sl in (POSE_L, POSE_R):
        block = out[..., pose_sl].clone()
        nx, ny = _map(block[..., 1], block[..., 2])
        block[..., 1] = nx
        block[..., 2] = ny
        out[..., pose_sl] = block
    return out


def speed_resample_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    speed_range: Tuple[float, float] = (0.7, 1.4),
) -> torch.Tensor:
    b, t, f = feats.shape
    device = feats.device
    dtype = feats.dtype
    speed = _uniform(gen, (b,), *speed_range, device).to(dtype).clamp(min=1e-3)
    keeps = (t / speed).round().long().clamp(8, t)
    # First resample full timeline down to `keep` frames, then back to SEQ_LEN.
    # Equivalent to: take linspace(0, t-1, keep) then linspace(0, keep-1, t).
    # Compose into single gather from original.
    arange_k = torch.arange(t, device=device, dtype=dtype).unsqueeze(0).expand(b, -1)
    # For each output frame j in 0..t-1, mapped keep-local pos then to source.
    # pos2 = j * (keep-1)/(t-1); src = pos2 * (t-1)/(keep-1) = j when keep==t.
    keep_f = keeps.to(dtype)
    # src_pos = linspace composition: j * (t-1) / (t-1) * something
    # Intermediate: pos_keep = j * (keep-1)/(t-1); src = pos_keep * (t-1)/(keep-1) = j.
    # When keep < t: pos_keep = j*(keep-1)/(t-1); src = pos_keep * (t-1)/(keep-1) = j.
    # Wait that's always j. The numpy code first samples `keep` frames from full T,
    # then resamples those keep frames to T. Composition:
    #   pos1 = linspace(0, t-1, keep)  -> cropped[i] = interp(feats, pos1[i])
    #   pos2 = linspace(0, keep-1, t)  -> out[j] = interp(cropped, pos2[j])
    #   src[j] = interp(pos1, pos2[j]) = pos2[j] * (t-1)/(keep-1)
    pos2 = arange_k * (keep_f - 1.0).unsqueeze(1) / float(max(t - 1, 1))
    src = pos2 * (float(t - 1) / (keep_f - 1.0).clamp(min=1e-6).unsqueeze(1))
    src = torch.where(keep_f.unsqueeze(1) <= 1.0, torch.zeros_like(src), src)
    # When keep == t, src should equal arange
    src = torch.where(
        (keeps == t).view(b, 1),
        arange_k,
        src.clamp(0.0, float(t - 1)),
    )
    lo = src.floor().long().clamp(0, t - 1)
    hi = (lo + 1).clamp(0, t - 1)
    frac = (src - lo.to(dtype)).unsqueeze(-1)
    a = torch.gather(feats, 1, lo.unsqueeze(-1).expand(-1, -1, f))
    b_ = torch.gather(feats, 1, hi.unsqueeze(-1).expand(-1, -1, f))
    return a * (1.0 - frac) + b_ * frac


def frame_dropout_interp_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    p_frame: Union[float, torch.Tensor] = 0.12,
) -> torch.Tensor:
    b, t, f = feats.shape
    device = feats.device
    dtype = feats.dtype
    if isinstance(p_frame, torch.Tensor):
        p = p_frame.to(device=device, dtype=dtype).view(b, 1)
    else:
        p = torch.full((b, 1), float(p_frame), device=device, dtype=dtype)
    u = torch.rand(b, t, generator=gen, device="cpu").to(device)
    drop = u < p
    drop[:, 0] = False
    drop[:, -1] = False
    # Linear interp along time for dropped frames via cumulative neighbor fill.
    # Vectorized: for each sample, build keep mask and use index interp.
    # Nearest kept neighbors: left via cummax, right via reverse cummin.
    # Ends are forced kept, so every dropped frame has valid neighbors.
    idx = torch.arange(t, device=device).view(1, t).expand(b, -1)
    left_vals = torch.where(~drop, idx, torch.full_like(idx, -1))
    left_idx = left_vals.cummax(dim=1).values.clamp(min=0)
    right_vals = torch.where(~drop, idx, torch.full_like(idx, t))
    right_idx = right_vals.flip(1).cummin(dim=1).values.flip(1).clamp(max=t - 1)
    span = (right_idx - left_idx).clamp(min=1).to(dtype)
    w = ((idx.to(dtype) - left_idx.to(dtype)) / span).unsqueeze(-1)
    left_v = torch.gather(feats, 1, left_idx.unsqueeze(-1).expand(-1, -1, f))
    right_v = torch.gather(feats, 1, right_idx.unsqueeze(-1).expand(-1, -1, f))
    interp = left_v * (1.0 - w) + right_v * w
    out = torch.where(drop.unsqueeze(-1), interp, feats)
    for off in _PRESENCE:
        out[..., off] = (out[..., off] >= 0.5).to(dtype=dtype)
    return out


def missing_hand_spans_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    *,
    max_frac: float = 0.35,
) -> torch.Tensor:
    b, t, _ = feats.shape
    device = feats.device
    out = feats.clone()
    span = (_uniform(gen, (b,), 0.05, max_frac, device) * t).long().clamp(min=1)
    max_start = (t - span).clamp(min=0)
    u = torch.rand(b, generator=gen, device="cpu").to(device)
    starts = (u * (max_start.to(u.dtype) + 1.0)).long()
    starts = torch.minimum(starts, max_start)
    drop_left = torch.rand(b, generator=gen, device="cpu").to(device) < 0.5
    # Build time mask
    ar = torch.arange(t, device=device).view(1, t)
    mask = (ar >= starts.view(b, 1)) & (ar < (starts + span).view(b, 1))
    mask_l = mask & drop_left.view(b, 1)
    mask_r = mask & (~drop_left).view(b, 1)
    out[..., LEFT] = torch.where(mask_l.unsqueeze(-1), torch.zeros_like(out[..., LEFT]), out[..., LEFT])
    out[..., POSE_L] = torch.where(mask_l.unsqueeze(-1), torch.zeros_like(out[..., POSE_L]), out[..., POSE_L])
    out[..., RIGHT] = torch.where(mask_r.unsqueeze(-1), torch.zeros_like(out[..., RIGHT]), out[..., RIGHT])
    out[..., POSE_R] = torch.where(mask_r.unsqueeze(-1), torch.zeros_like(out[..., POSE_R]), out[..., POSE_R])
    return out


def _blend(mask: torch.Tensor, transformed: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    m = mask.view(-1, 1, 1).to(dtype=transformed.dtype)
    return transformed * m + original * (1.0 - m)


def apply_aug_extra_batched(
    feats: torch.Tensor,
    gen: torch.Generator,
    extra: Sequence[str],
) -> torch.Tensor:
    out = feats
    b = feats.shape[0]
    device = feats.device
    names = [str(x).strip().lower() for x in extra if str(x).strip()]
    for name in names:
        if name not in AUG_EXTRA_CHOICES:
            raise ValueError(f"unknown aug-extra {name!r}; expected one of {AUG_EXTRA_CHOICES}")
        apply = _bernoulli(gen, (b,), 0.5, device)
        if name == "hand_swap":
            tr = mirror_handedness_batched(out)
            out = _blend(apply, tr, out)
        elif name == "small_rot":
            tr = scale_rotate_batched(out, gen, fixed_scale=1.0, rot_deg=8.0)
            out = _blend(apply, tr, out)
        elif name == "speed":
            tr = speed_resample_batched(out, gen, speed_range=(0.85, 1.15))
            out = _blend(apply, tr, out)
        elif name == "frame_drop":
            p = _uniform(gen, (b,), 0.05, 0.15, device)
            tr = frame_dropout_interp_batched(out, gen, p_frame=p)
            out = _blend(apply, tr, out)
        elif name == "hand_dropout":
            # Contiguous 2-6 frame one-hand dropout.
            t = out.shape[1]
            span = _randint(gen, (b,), 2, 7, device)
            max_start = (t - span).clamp(min=0)
            u = torch.rand(b, generator=gen, device="cpu").to(device)
            starts = (u * (max_start.to(u.dtype) + 1.0)).long()
            starts = torch.minimum(starts, max_start)
            drop_left = torch.rand(b, generator=gen, device="cpu").to(device) < 0.5
            ar = torch.arange(t, device=device).view(1, t)
            mask = (ar >= starts.view(b, 1)) & (ar < (starts + span).view(b, 1))
            mask = mask & apply.view(b, 1)
            mask_l = mask & drop_left.view(b, 1)
            mask_r = mask & (~drop_left).view(b, 1)
            out = out.clone()
            out[..., LEFT] = torch.where(mask_l.unsqueeze(-1), torch.zeros_like(out[..., LEFT]), out[..., LEFT])
            out[..., POSE_L] = torch.where(mask_l.unsqueeze(-1), torch.zeros_like(out[..., POSE_L]), out[..., POSE_L])
            out[..., RIGHT] = torch.where(mask_r.unsqueeze(-1), torch.zeros_like(out[..., RIGHT]), out[..., RIGHT])
            out[..., POSE_R] = torch.where(mask_r.unsqueeze(-1), torch.zeros_like(out[..., POSE_R]), out[..., POSE_R])
        elif name == "joint_noise":
            # Light joint-scaled noise: approximate with std=0.02 gaussian (presence preserved).
            tr = gaussian_jitter_batched(out, gen, std=0.02)
            out = _blend(apply, tr, out)
    return out


def augment_features_batched(
    feats: torch.Tensor,
    *,
    level: int = 0,
    seed: int = 0,
    step: int = 0,
    extra: Optional[Sequence[str]] = None,
    p_mirror: float = 0.5,
    p_warp: float = 0.5,
    p_jitter: float = 0.7,
    p_scale_rot: float = 0.5,
    p_hand_drop: float = 0.15,
) -> torch.Tensor:
    """Batched aug matching augment_features for level 0/1. Level 2 raises."""
    level = int(level)
    if level >= 2:
        raise NotImplementedError(
            "fast_data aug-level 2 is not implemented; use train.py for mixup/cutmix level 2"
        )
    if feats.dim() != 3 or feats.shape[-1] != FEAT_DIM or feats.shape[1] != SEQ_LEN:
        raise ValueError(f"expected (B, {SEQ_LEN}, {FEAT_DIM}), got {tuple(feats.shape)}")
    b = feats.shape[0]
    device = feats.device
    gen = torch.Generator()
    gen.manual_seed(int(seed) + int(step) * 1000003)

    out = feats
    # Mirror
    m = _bernoulli(gen, (b,), p_mirror, device)
    out = _blend(m, mirror_handedness_batched(out), out)

    if level >= 1:
        m = _bernoulli(gen, (b,), 0.9, device)
        out = _blend(m, body_proportion_jitter_batched(out, gen), out)
        m = _bernoulli(gen, (b,), 0.8, device)
        out = _blend(m, affine_camera_jitter_batched(out, gen), out)
        m = _bernoulli(gen, (b,), 0.8, device)
        out = _blend(m, speed_resample_batched(out, gen), out)
        # strong_crop OR (else) time_warp
        m_strong = _bernoulli(gen, (b,), 0.7, device)
        strong = time_warp_crop_batched(out, gen, keep_lo=0.35, keep_hi=1.0)
        # For the else branch among ~strong: warp with p_warp
        m_warp_else = _bernoulli(gen, (b,), p_warp, device) & (~m_strong)
        warp = time_warp_crop_batched(out, gen, keep_lo=0.5, keep_hi=1.0)
        out = _blend(m_strong, strong, out)
        out = _blend(m_warp_else, warp, out)
        m = _bernoulli(gen, (b,), 0.6, device)
        out = _blend(m, frame_dropout_interp_batched(out, gen), out)
        std = _uniform(gen, (b,), 0.02, 0.05, device)
        m = _bernoulli(gen, (b,), 0.85, device)
        out = _blend(m, gaussian_jitter_batched(out, gen, std=std), out)
        m = _bernoulli(gen, (b,), 0.5, device)
        out = _blend(m, missing_hand_spans_batched(out, gen), out)
        m = _bernoulli(gen, (b,), max(p_hand_drop, 0.25), device)
        out = _blend(m, random_hand_dropout_batched(out, gen), out)
    else:
        m = _bernoulli(gen, (b,), p_warp, device)
        out = _blend(m, time_warp_crop_batched(out, gen), out)
        m = _bernoulli(gen, (b,), p_scale_rot, device)
        out = _blend(m, scale_rotate_batched(out, gen), out)
        m = _bernoulli(gen, (b,), p_jitter, device)
        out = _blend(m, gaussian_jitter_batched(out, gen), out)
        m = _bernoulli(gen, (b,), p_hand_drop, device)
        out = _blend(m, random_hand_dropout_batched(out, gen), out)

    if extra:
        out = apply_aug_extra_batched(out, gen, extra)
    return out


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class _LenDataset:
    def __init__(self, n: int) -> None:
        self._n = int(n)

    def __len__(self) -> int:
        return self._n


class FastLoader:
    """Iterable yielding (x, y, glosses, sources) like train._collate."""

    def __init__(
        self,
        cache: FastCache,
        indices: torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        augment: bool = False,
        aug_level: int = 0,
        aug_extra: Optional[Sequence[str]] = None,
        feature_set: str = "base",
        seed: int = 0,
        sample_weights: Optional[torch.Tensor] = None,
        samples_per_epoch: Optional[int] = None,
        shuffle_sample: bool = False,
    ) -> None:
        self.cache = cache
        self.indices = indices.long().cpu()
        self.batch_size = int(batch_size)
        self.device = device
        self.augment = bool(augment)
        self.aug_level = int(aug_level)
        self.aug_extra = list(aug_extra or [])
        self.feature_set = str(feature_set)
        self.seed = int(seed)
        self.sample_weights = sample_weights
        self.samples_per_epoch = samples_per_epoch
        self.shuffle_sample = bool(shuffle_sample)
        self.dataset = _LenDataset(len(self.indices))
        self._epoch = 0
        feat_dim_for(self.feature_set)

    def __len__(self) -> int:
        n = self._epoch_size()
        return max(1, (n + self.batch_size - 1) // self.batch_size) if n else 0

    def _epoch_size(self) -> int:
        if self.shuffle_sample and self.sample_weights is not None:
            if self.samples_per_epoch is not None:
                return max(1, int(self.samples_per_epoch))
            return max(1, int(self.indices.numel()))
        return int(self.indices.numel())

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, List[str], List[str]]]:
        self._epoch += 1
        ep = self._epoch
        if self.indices.numel() == 0:
            return
            yield  # pragma: no cover
        if self.shuffle_sample and self.sample_weights is not None:
            order = sample_epoch_indices(
                self.indices,
                self.sample_weights,
                num_samples=self._epoch_size(),
                seed=self.seed + ep,
            )
        else:
            order = self.indices
        n = int(order.numel())
        idx_meta = self.cache.index
        for start in range(0, n, self.batch_size):
            batch_ids = order[start : start + self.batch_size]
            # Gather features
            if self.cache.on_gpu:
                x = self.cache.feats[batch_ids.to(self.cache.feats.device)]
            else:
                x = self.cache.feats[batch_ids]
                x = x.to(self.device, non_blocking=True)
            ids_list = [int(i) for i in batch_ids.tolist()]
            y = torch.tensor([idx_meta.label[i] for i in ids_list], dtype=torch.long, device=self.device)
            glosses = [idx_meta.gloss[i] for i in ids_list]
            sources = [idx_meta.source[i] for i in ids_list]
            if self.augment:
                x = augment_features_batched(
                    x,
                    level=self.aug_level,
                    seed=self.seed,
                    step=ep * 10007 + start,
                    extra=self.aug_extra or None,
                )
            x = expand_features_batched(x, self.feature_set)
            yield x, y, glosses, sources


def make_fast_loaders(
    cache: FastCache,
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
    allowed_classes: Optional[Sequence[str]] = None,
    aug_level: int = 0,
    aug_extra: Optional[Sequence[str]] = None,
    feature_set: str = "base",
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    samples_per_epoch: Optional[int] = None,
) -> Dict[str, FastLoader]:
    by = split_indices(cache.index)
    loaders: Dict[str, FastLoader] = {}
    if "train" in by:
        train_idx = filter_indices_by_classes(by["train"], cache.index, allowed_classes)
        if train_idx.numel() > 0:
            weights = sample_weights_for_indices(
                [int(i) for i in train_idx.tolist()],
                cache.index,
                synth_weight=synth_weight,
                degraded_weight=degraded_weight,
                source_balance=source_balance,
                source_max_share=source_max_share,
            )
            loaders["train"] = FastLoader(
                cache,
                train_idx,
                batch_size=batch_size,
                device=device,
                augment=True,
                aug_level=aug_level,
                aug_extra=aug_extra,
                feature_set=feature_set,
                seed=seed,
                sample_weights=weights,
                samples_per_epoch=samples_per_epoch,
                shuffle_sample=True,
            )
    if "val" in by:
        val_idx = filter_indices_by_classes(by["val"], cache.index, allowed_classes)
        if val_idx.numel() > 0:
            loaders["val"] = FastLoader(
                cache,
                val_idx,
                batch_size=batch_size,
                device=device,
                augment=False,
                feature_set=feature_set,
                seed=seed,
            )
    if "test" in by:
        # Test: no class filter (matches LandmarkDataset allowed_classes=None).
        test_idx = by["test"]
        if test_idx.numel() > 0:
            loaders["test"] = FastLoader(
                cache,
                test_idx,
                batch_size=batch_size,
                device=device,
                augment=False,
                feature_set=feature_set,
                seed=seed,
            )
    return loaders
