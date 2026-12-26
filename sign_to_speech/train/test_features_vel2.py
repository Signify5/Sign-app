"""Unit tests for vel2_geo feature expansion."""
from __future__ import annotations

import numpy as np
import torch

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN
from sign_to_speech.train.features_extra import VEL_GEO_DIM, expand_features
from sign_to_speech.train.features_vel2 import (
    FEATURE_DIM,
    expand_features_vel2,
    expand_features_vel2_batched,
    lag2_channels,
    reference_expand_loop,
)


def test_dim():
    assert FEATURE_DIM == VEL_GEO_DIM + FEAT_DIM == 321


def test_lag2_padding():
    x = np.arange(SEQ_LEN * FEAT_DIM, dtype=np.float32).reshape(SEQ_LEN, FEAT_DIM)
    lag = lag2_channels(x)
    assert np.allclose(lag[0], 0.0)
    assert np.allclose(lag[1], 0.0)
    assert np.allclose(lag[2], x[2] - x[0])
    assert np.allclose(lag[-1], x[-1] - x[-3])


def test_matches_loop_reference():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(SEQ_LEN, FEAT_DIM)).astype(np.float32)
    got = expand_features_vel2(x)
    ref = reference_expand_loop(x)
    assert got.shape == (SEQ_LEN, FEATURE_DIM)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    # Prefix equals vel_geo.
    vg = expand_features(x, "vel_geo")
    np.testing.assert_allclose(got[:, :VEL_GEO_DIM], vg, rtol=1e-5, atol=1e-6)


def test_batched_equals_numpy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, SEQ_LEN, FEAT_DIM)).astype(np.float32)
    batched = expand_features_vel2_batched(torch.from_numpy(x)).numpy()
    loop = np.stack([expand_features_vel2(x[i]) for i in range(4)], 0)
    np.testing.assert_allclose(batched, loop, rtol=1e-5, atol=1e-5)
