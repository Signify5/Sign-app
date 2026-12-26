"""Unit tests for on-the-fly feature expansion."""
from __future__ import annotations

import numpy as np

from sign_to_speech.landmarks.normalize import FEAT_DIM, FEAT_PER_HAND, SEQ_LEN
from sign_to_speech.train.features_extra import (
    CHIN_XY,
    GEO_DIM,
    NOSE_XY,
    VEL_DIM,
    VEL_GEO_DIM,
    expand_features,
    feat_dim_for,
    geometry_channels,
)


def _empty_frame() -> np.ndarray:
    return np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)


def _hand_block_with_tips(
    wrist: tuple,
    tips: dict,
) -> np.ndarray:
    """Build one 43-float hand block. tips: mediapipe_idx -> (abs_x, abs_y)."""
    block = np.zeros(FEAT_PER_HAND, dtype=np.float32)
    block[0] = 1.0
    block[1] = float(wrist[0])
    block[2] = float(wrist[1])
    for lm, (ax, ay) in tips.items():
        off = 3 + 2 * (lm - 1)
        block[off] = float(ax) - float(wrist[0])
        block[off + 1] = float(ay) - float(wrist[1])
    return block


def test_feat_dims():
    assert feat_dim_for("base") == FEAT_DIM
    assert feat_dim_for("vel") == VEL_DIM == 184
    assert feat_dim_for("vel_geo") == VEL_GEO_DIM == 229


def test_known_distances():
    feats = _empty_frame()
    # Left wrist at (0,0); tip 4 at (3,4) -> dist 5; tip 8 at (0,2) -> dist 2
    left = _hand_block_with_tips(
        (0.0, 0.0),
        {
            4: (3.0, 4.0),
            8: (0.0, 2.0),
            12: (1.0, 0.0),
            16: (0.0, 1.0),
            20: (-1.0, 0.0),
            # flexion chain joints for index: 5,6,7 (tip 8 already set)
            5: (0.0, 0.5),
            6: (0.0, 1.0),
            7: (0.0, 1.5),
            1: (0.5, 0.0),
            2: (1.0, 0.0),
            3: (2.0, 0.0),
            9: (0.5, 0.5),
            10: (0.75, 0.75),
            11: (0.9, 0.9),
            13: (0.0, 0.3),
            14: (0.0, 0.6),
            15: (0.0, 0.8),
            17: (-0.3, 0.0),
            18: (-0.6, 0.0),
            19: (-0.8, 0.0),
        },
    )
    # Right wrist at (6,0); tip 4 at (6,3)
    right = _hand_block_with_tips(
        (6.0, 0.0),
        {
            4: (6.0, 3.0),
            8: (7.0, 0.0),
            12: (8.0, 0.0),
            16: (9.0, 0.0),
            20: (10.0, 0.0),
            5: (6.2, 0.0),
            6: (6.4, 0.0),
            7: (6.6, 0.0),
            1: (6.1, 0.5),
            2: (6.1, 1.0),
            3: (6.1, 2.0),
            9: (6.5, 0.0),
            10: (6.7, 0.0),
            11: (6.9, 0.0),
            13: (7.0, 0.0),
            14: (7.5, 0.0),
            15: (8.0, 0.0),
            17: (8.5, 0.0),
            18: (9.0, 0.0),
            19: (9.5, 0.0),
        },
    )
    feats[10, 0:FEAT_PER_HAND] = left
    feats[10, FEAT_PER_HAND : FEAT_PER_HAND * 2] = right

    geo = geometry_channels(feats)
    g = geo[10]
    assert abs(float(g[0]) - 5.0) < 1e-5  # tip4 to wrist
    assert abs(float(g[1]) - 2.0) < 1e-5  # tip8 to wrist
    # thumb(3,4) to tip8(0,2): dist sqrt(3^2+2^2)=sqrt(13)
    assert abs(float(g[5]) - np.sqrt(13.0)) < 1e-5
    # wrist-to-nose: ||(0,0)-NOSE||
    nose_d = float(np.linalg.norm(np.array([0.0, 0.0]) - NOSE_XY))
    assert abs(float(g[14]) - nose_d) < 1e-5
    chin_d = float(np.linalg.norm(np.array([0.0, 0.0]) - CHIN_XY))
    assert abs(float(g[15]) - chin_d) < 1e-5
    # hand-to-hand: |6-0|=6
    assert abs(float(g[42]) - 6.0) < 1e-5
    assert float(g[43]) == 1.0
    assert float(g[44]) == 1.0


def test_missing_hand_zeros_geometry():
    feats = _empty_frame()
    left = _hand_block_with_tips((0.0, 0.0), {4: (1.0, 0.0), 8: (0.0, 1.0), 12: (0.0, 0.0), 16: (0.0, 0.0), 20: (0.0, 0.0),
        1: (0.1, 0), 2: (0.2, 0), 3: (0.3, 0), 5: (0, 0.1), 6: (0, 0.2), 7: (0, 0.3),
        9: (0, 0), 10: (0, 0), 11: (0, 0), 13: (0, 0), 14: (0, 0), 15: (0, 0),
        17: (0, 0), 18: (0, 0), 19: (0, 0)})
    feats[0, 0:FEAT_PER_HAND] = left
    # Right absent (zeros)
    geo = geometry_channels(feats)
    assert np.allclose(geo[0, GEO_DIM - 3], 0.0)  # hh when right missing -> 0
    assert float(geo[0, 43]) == 1.0
    assert float(geo[0, 44]) == 0.0
    assert np.allclose(geo[0, 21:42], 0.0)


def test_expand_shapes_and_finite():
    feats = _empty_frame()
    feats[:, 0] = 1.0
    feats[:, 1] = np.linspace(0, 1, SEQ_LEN)
    for fs in ("base", "vel", "vel_geo"):
        out = expand_features(feats, fs)
        assert out.shape == (SEQ_LEN, feat_dim_for(fs))
        assert np.isfinite(out).all()
    vel = expand_features(feats, "vel")
    # First frame velocity is zero.
    assert np.allclose(vel[0, FEAT_DIM:], 0.0)
    # Second frame x-diff of channel 1.
    assert abs(float(vel[1, FEAT_DIM + 1]) - float(feats[1, 1] - feats[0, 1])) < 1e-6


if __name__ == "__main__":
    test_feat_dims()
    test_known_distances()
    test_missing_hand_zeros_geometry()
    test_expand_shapes_and_finite()
    print("ok")
