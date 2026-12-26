"""vel2_geo feature set: vel_geo plus lag-2 motion of the 92 base channels.

Does not edit features_extra.py / fast_data.py. train_fast2.py monkeypatches
the expand path when --feature-set vel2_geo is selected.

  vel2_geo dim = VEL_GEO_DIM + FEAT_DIM = 229 + 92 = 321
  lag-2 channel t: x[t] - x[t-2], zero-padded for t < 2
"""
from __future__ import annotations

from typing import Union

import numpy as np
import torch

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN
from sign_to_speech.train.features_extra import (
    VEL_GEO_DIM,
    expand_features,
    geometry_channels,
    velocity_channels,
)

FEATURE_SET = "vel2_geo"
FEATURE_DIM = VEL_GEO_DIM + FEAT_DIM  # 321
VEL2_GEO_DIM = FEATURE_DIM


def feat_dim_for_vel2(feature_set: str) -> int:
    fs = str(feature_set).lower()
    if fs == FEATURE_SET:
        return FEATURE_DIM
    raise ValueError(f"features_vel2 only defines {FEATURE_SET!r}, got {feature_set!r}")


def lag2_channels(feats: np.ndarray) -> np.ndarray:
    """Lag-2 first difference; t=0,1 padded with zeros. Shape (T, 92)."""
    out = np.zeros_like(feats, dtype=np.float32)
    if feats.shape[0] >= 3:
        out[2:] = feats[2:].astype(np.float32) - feats[:-2].astype(np.float32)
    return out


def expand_features_vel2(feats: np.ndarray) -> np.ndarray:
    """Expand (T, 92) -> (T, 321) = base + vel + geo + lag2."""
    if feats.ndim != 2 or feats.shape[1] != FEAT_DIM:
        raise ValueError(f"expected (T, {FEAT_DIM}), got {feats.shape}")
    base = feats.astype(np.float32, copy=False)
    vel = velocity_channels(base)
    geo = geometry_channels(base)
    lag2 = lag2_channels(base)
    return np.concatenate([base, vel, geo, lag2], axis=-1)


def lag2_channels_torch(feats: torch.Tensor) -> torch.Tensor:
    """Batched lag-2: (B, T, 92) -> (B, T, 92)."""
    out = torch.zeros_like(feats)
    if feats.shape[1] >= 3:
        out[:, 2:] = feats[:, 2:] - feats[:, :-2]
    return out


def expand_features_vel2_batched(feats: torch.Tensor) -> torch.Tensor:
    """Batched GPU expand: (B, T, 92) -> (B, T, 321).

    Reuses fast_data geometry/velocity torch kernels when available; falls back
    to stacking the numpy path.
    """
    if feats.dim() != 3 or feats.shape[-1] != FEAT_DIM:
        raise ValueError(f"expected (B, T, {FEAT_DIM}), got {tuple(feats.shape)}")
    try:
        from sign_to_speech.train.fast_data import (
            geometry_channels_torch,
            velocity_channels_torch,
        )

        vel = velocity_channels_torch(feats)
        geo = geometry_channels_torch(feats)
        lag2 = lag2_channels_torch(feats)
        return torch.cat([feats, vel, geo, lag2], dim=-1)
    except Exception:
        arr = feats.detach().cpu().numpy()
        out = np.stack([expand_features_vel2(arr[i]) for i in range(arr.shape[0])], 0)
        return torch.from_numpy(out).to(device=feats.device, dtype=feats.dtype)


def expand_any(feats: np.ndarray, feature_set: str) -> np.ndarray:
    """Dispatch helper for scoring code that may see vel2_geo or legacy sets."""
    fs = str(feature_set).lower()
    if fs == FEATURE_SET:
        return expand_features_vel2(feats)
    return expand_features(feats, fs)


def reference_expand_loop(feats: np.ndarray) -> np.ndarray:
    """Slow per-timestep reference used by unit tests."""
    t, f = feats.shape
    assert f == FEAT_DIM
    base = feats.astype(np.float32)
    vel = np.zeros_like(base)
    lag2 = np.zeros_like(base)
    for i in range(1, t):
        vel[i] = base[i] - base[i - 1]
    for i in range(2, t):
        lag2[i] = base[i] - base[i - 2]
    geo = geometry_channels(base)
    return np.concatenate([base, vel, geo, lag2], axis=-1)


_PATCHED = False


def install_patches() -> None:
    """Monkeypatch feat_dim_for / expand paths so vel2_geo works without edits.

    Patches features_extra, fast_data, and data module bindings in-process so
    eval_selective / LandmarkDataset can load train_fast2 vel2_geo checkpoints.
    """
    global _PATCHED
    if _PATCHED:
        return
    from sign_to_speech.train import data as data_mod
    from sign_to_speech.train import fast_data as fd_mod
    from sign_to_speech.train import features_extra as fe_mod

    _orig_dim = fe_mod.feat_dim_for
    _orig_exp_np = fe_mod.expand_features
    _orig_exp_fd = fd_mod.expand_features_batched

    def _dim(feature_set: str) -> int:
        if str(feature_set).lower() == FEATURE_SET:
            return FEATURE_DIM
        return _orig_dim(feature_set)

    def _exp_np(feats, feature_set: str = "base"):
        if str(feature_set).lower() == FEATURE_SET:
            return expand_features_vel2(feats)
        return _orig_exp_np(feats, feature_set)

    def _exp_fd(feats, feature_set: str = "base"):
        if str(feature_set).lower() == FEATURE_SET:
            return expand_features_vel2_batched(feats)
        return _orig_exp_fd(feats, feature_set)

    fe_mod.feat_dim_for = _dim  # type: ignore[assignment]
    fe_mod.expand_features = _exp_np  # type: ignore[assignment]
    fd_mod.feat_dim_for = _dim  # type: ignore[assignment]
    fd_mod.expand_features_batched = _exp_fd  # type: ignore[assignment]
    data_mod.feat_dim_for = _dim  # type: ignore[assignment]
    data_mod.expand_features = _exp_np  # type: ignore[assignment]
    _PATCHED = True
