"""Golden test: landmark input -> expected features for sts_landmarks_v1."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

from sign_to_speech.landmarks.normalize import (
    FEAT_DIM,
    NORM_VERSION,
    SEQ_LEN,
    NormalizeError,
    normalize_sequence,
)

GOLDEN = Path(__file__).resolve().parent / "golden"


def test_golden_vector() -> None:
    meta = json.loads((GOLDEN / "meta.json").read_text(encoding="utf-8"))
    assert meta["norm_version"] == NORM_VERSION
    with np.load(GOLDEN / "input.npz") as data:
        left = data["Left"].astype(np.float32)
        right = data["Right"].astype(np.float32)
        pose = data["pose_wrists"].astype(np.float32)
    expected = np.load(GOLDEN / "expected.npy").astype(np.float32)
    got = normalize_sequence({"Left": left, "Right": right}, pose_wrists=pose)
    assert got.shape == (SEQ_LEN, FEAT_DIM)
    assert expected.shape == (SEQ_LEN, FEAT_DIM)
    atol = float(meta.get("atol", 1e-5))
    max_abs = float(np.max(np.abs(got - expected)))
    assert max_abs <= atol, f"max_abs_diff={max_abs} > atol={atol}"


def test_no_hand_detected() -> None:
    T = 8
    left = np.full((T, 21, 2), np.nan, np.float32)
    right = np.full((T, 21, 2), np.nan, np.float32)
    try:
        normalize_sequence({"Left": left, "Right": right})
        raise AssertionError("expected NormalizeError")
    except NormalizeError as exc:
        assert str(exc) == "no_hand_detected"


def test_too_short() -> None:
    T = 8
    left = np.full((T, 21, 2), np.nan, np.float32)
    right = np.full((T, 21, 2), np.nan, np.float32)
    # Only two live frames (< MIN_HAND_FRAMES=3).
    for t in (2, 5):
        right[t, :, :] = 0.0
        right[t, 0] = [-0.3, 0.9]
    try:
        normalize_sequence({"Left": left, "Right": right})
        raise AssertionError("expected NormalizeError")
    except NormalizeError as exc:
        assert str(exc) == "too_short"


def test_missing_hand_zeroed() -> None:
    T = 10
    left = np.full((T, 21, 2), np.nan, np.float32)
    right = np.zeros((T, 21, 2), np.float32)
    for t in range(T):
        right[t, 0] = [-0.4, 0.8]
        right[t, 1:] = right[t, 0] + 0.01
    feats = normalize_sequence({"Left": left, "Right": right})
    # Left presence channel must stay 0 for the whole window.
    assert np.all(feats[:, 0] == 0.0)
    assert np.all(feats[:, 1:43] == 0.0)
    # Right should be present on most resampled frames.
    assert float(feats[:, 43].mean()) > 0.9


def _synthetic_motion(n_frames: int, duration_s: float = 1.0) -> Dict[str, np.ndarray]:
    """Sample the same continuous right-hand arc at n_frames over duration_s."""
    left = np.full((n_frames, 21, 2), np.nan, np.float32)
    right = np.zeros((n_frames, 21, 2), np.float32)
    pose = np.full((n_frames, 2, 2), np.nan, np.float32)
    ts = np.linspace(0.0, duration_s, n_frames, dtype=np.float64)
    for i, t in enumerate(ts):
        # Smooth arc in shoulder frame.
        wx = -0.4 + 0.3 * np.sin(2.0 * np.pi * t / duration_s)
        wy = 0.7 + 0.15 * np.cos(2.0 * np.pi * t / duration_s)
        right[i, 0] = [wx, wy]
        for k in range(1, 21):
            right[i, k] = [wx + 0.02 * (k % 5), wy + 0.02 * (k // 5)]
        pose[i, 1] = [wx, wy]  # right pose wrist tracks hand
    return {"Left": left, "Right": right, "pose_wrists": pose}


def test_fps_invariance_15_vs_30() -> None:
    """Same motion at 15 fps and 30 fps -> near-identical features after resample.

    Documents that sts_landmarks_v1 resamples by frame index over the trimmed
    span (duration-normalized under constant fps). Contract unchanged; golden
    vectors stay valid.
    """
    duration = 1.0
    m15 = _synthetic_motion(15, duration_s=duration)
    m30 = _synthetic_motion(30, duration_s=duration)
    a = normalize_sequence(
        {"Left": m15["Left"], "Right": m15["Right"]}, pose_wrists=m15["pose_wrists"]
    )
    b = normalize_sequence(
        {"Left": m30["Left"], "Right": m30["Right"]}, pose_wrists=m30["pose_wrists"]
    )
    assert a.shape == (SEQ_LEN, FEAT_DIM)
    assert b.shape == (SEQ_LEN, FEAT_DIM)
    # Presence channels match exactly after binarize.
    for off in (0, 43, 86, 89):
        assert np.array_equal(a[:, off], b[:, off]), f"presence mismatch at {off}"
    # Continuous channels should be close (linear interp of denser samples).
    max_abs = float(np.max(np.abs(a - b)))
    mean_abs = float(np.mean(np.abs(a - b)))
    assert max_abs < 0.05, f"max_abs_diff={max_abs} too large for fps invariance"
    assert mean_abs < 0.01, f"mean_abs_diff={mean_abs} too large for fps invariance"


if __name__ == "__main__":
    test_golden_vector()
    test_no_hand_detected()
    test_too_short()
    test_missing_hand_zeroed()
    test_fps_invariance_15_vs_30()
    print("all golden checks passed")
    sys.exit(0)
