"""Shape/finiteness tests for --aug-extra transforms."""
from __future__ import annotations

import numpy as np

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN
from sign_to_speech.train.augment import AUG_EXTRA_CHOICES, apply_aug_extra, augment_features


def test_each_extra_shape_finite():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.1, size=(SEQ_LEN, FEAT_DIM)).astype(np.float32)
    base[:, 0] = 1.0
    base[:, 43] = 1.0
    for name in AUG_EXTRA_CHOICES:
        out = apply_aug_extra(base, rng, [name])
        assert out.shape == (SEQ_LEN, FEAT_DIM), name
        assert np.isfinite(out).all(), name


def test_level_unchanged_without_extra():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.05, size=(SEQ_LEN, FEAT_DIM)).astype(np.float32)
    a = augment_features(base, np.random.default_rng(1), level=1)
    b = augment_features(base, np.random.default_rng(1), level=1, extra=None)
    assert np.allclose(a, b)


if __name__ == "__main__":
    test_each_extra_shape_finite()
    test_level_unchanged_without_extra()
    print("ok")
