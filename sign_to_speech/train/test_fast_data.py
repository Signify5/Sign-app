"""Tests for the in-memory fast_data pipeline.

Run:

  venv\\Scripts\\python.exe -m pytest sign_to_speech/train/test_fast_data.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN
from sign_to_speech.train import augment as aug_np
from sign_to_speech.train.data import (
    LandmarkDataset,
    class_balanced_sampler,
    filter_clips_with_features,
    load_manifest,
    split_clips,
)
from sign_to_speech.train.fast_data import (
    augment_features_batched,
    expand_features_batched,
    sample_epoch_indices,
    sample_weights_for_indices,
    split_indices,
    ClipIndex,
)
from sign_to_speech.train.features_extra import expand_features, feat_dim_for

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "venv" / "Scripts" / "python.exe"
FEATURES = ROOT / "sign_to_speech" / "landmarks" / "features"
MANIFEST = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"
COMMON_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"


def _load_real_clips(n: int = 64, seed: int = 0) -> np.ndarray:
    """Load up to n real (64, 92) feature windows from disk."""
    if not MANIFEST.is_file():
        pytest.skip(f"missing manifest {MANIFEST}")
    clips = filter_clips_with_features(load_manifest(MANIFEST), FEATURES)
    if len(clips) < 8:
        pytest.skip("not enough feature files on disk")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(clips), size=min(n, len(clips)), replace=False)
    rows = []
    for i in pick:
        p = Path(clips[int(i)]["feature_path"])
        if not p.is_file():
            continue
        arr = np.load(p).astype(np.float32)
        if arr.shape == (SEQ_LEN, FEAT_DIM):
            rows.append(arr)
        if len(rows) >= n:
            break
    if len(rows) < 8:
        pytest.skip("could not load enough valid npy features")
    return np.stack(rows, axis=0)


def test_batched_features_match_features_extra():
    """(a) batched expand equals features_extra within 1e-5 on 64 real clips."""
    arr = _load_real_clips(64)
    x = torch.from_numpy(arr)
    for fs in ("base", "vel", "vel_geo"):
        batched = expand_features_batched(x, fs).numpy()
        ref = np.stack([expand_features(arr[i], fs) for i in range(arr.shape[0])], axis=0)
        assert batched.shape == ref.shape == (arr.shape[0], SEQ_LEN, feat_dim_for(fs))
        np.testing.assert_allclose(batched, ref, rtol=1e-5, atol=1e-5)


def test_aug_shape_finite_and_stats():
    """(b) aug keeps shape/finite; delta mean/std close to numpy augment.py.

    Tolerance: per-channel mean of (aug-orig) within 0.05 absolute, and per-channel
    std within 0.08 absolute, averaged over 500 clips x level-0 and level-1 recipes.
    RNG streams differ (torch vs numpy) so we match distributional moments, not
    bit-exact outputs. 0.05/0.08 is loose enough for independent RNG but tight
    enough to catch a missing transform or wrong channel layout.
    """
    arr = _load_real_clips(64)
    # Tile to ~500 clips for stable moments.
    reps = int(np.ceil(500 / arr.shape[0]))
    big = np.tile(arr, (reps, 1, 1))[:500]
    x = torch.from_numpy(big.copy())
    for level in (0, 1):
        out_t = augment_features_batched(x, level=level, seed=123, step=0)
        assert out_t.shape == (500, SEQ_LEN, FEAT_DIM)
        assert torch.isfinite(out_t).all()
        # Numpy reference with independent but same-seed family of rngs.
        ref_rows = []
        rng = np.random.default_rng(123)
        for i in range(500):
            child = np.random.default_rng(rng.integers(0, 2**31 - 1))
            ref_rows.append(aug_np.augment_features(big[i], child, level=level))
        ref = np.stack(ref_rows, axis=0)
        d_t = (out_t.numpy() - big).reshape(-1, FEAT_DIM)
        d_r = (ref - big).reshape(-1, FEAT_DIM)
        mean_err = np.abs(d_t.mean(0) - d_r.mean(0)).mean()
        std_err = np.abs(d_t.std(0) - d_r.std(0)).mean()
        assert mean_err < 0.05, f"level={level} mean_err={mean_err}"
        assert std_err < 0.08, f"level={level} std_err={std_err}"

    with pytest.raises(NotImplementedError):
        augment_features_batched(x[:4], level=2, seed=0)


def test_index_sampling_class_frequencies():
    """(c) weighted sampling matches data.py class freqs on a small manifest."""
    if not COMMON_MANIFEST.is_file():
        pytest.skip("common manifest missing")
    clips_all = filter_clips_with_features(load_manifest(COMMON_MANIFEST), FEATURES)
    # Keep a small train subset.
    train = [c for c in clips_all if c.get("split") == "train"][:400]
    if len(train) < 50:
        pytest.skip("not enough train clips")
    glosses = sorted({c["gloss"] for c in train})
    class_to_idx = {g: i for i, g in enumerate(glosses)}
    ds = LandmarkDataset(train, class_to_idx, augment=False, seed=42)
    sampler = class_balanced_sampler(ds, seed=42, synth_weight=0.5, source_balance=True)
    # Draw one epoch from WeightedRandomSampler
    drawn = list(iter(sampler))
    ref_counts = Counter(ds.clips[i]["gloss"] for i in drawn)

    # Fast path
    index = ClipIndex(
        gloss=[c["gloss"] for c in ds.clips],
        label=[class_to_idx[c["gloss"]] for c in ds.clips],
        source=[str(c.get("source") or "unknown") for c in ds.clips],
        split=["train"] * len(ds.clips),
        variant=[str(c.get("variant") or "") for c in ds.clips],
        clip_id=[str(c.get("clip_id") or "") for c in ds.clips],
        feature_path=[str(c.get("feature_path") or "") for c in ds.clips],
    )
    pool = torch.arange(len(index), dtype=torch.long)
    weights = sample_weights_for_indices(
        list(range(len(index))),
        index,
        synth_weight=0.5,
        source_balance=True,
    )
    # Match WeightedRandomSampler: seed then multinomial once for num_samples=len
    g = torch.Generator()
    g.manual_seed(42)
    local = torch.multinomial(weights, num_samples=len(index), replacement=True, generator=g)
    fast_ids = [int(i) for i in local.tolist()]
    fast_counts = Counter(index.gloss[i] for i in fast_ids)

    # Compare relative frequencies (L1 over class prob mass).
    classes = sorted(set(ref_counts) | set(fast_counts))
    n_ref = sum(ref_counts.values())
    n_fast = sum(fast_counts.values())
    l1 = 0.0
    for g_ in classes:
        l1 += abs(ref_counts.get(g_, 0) / n_ref - fast_counts.get(g_, 0) / n_fast)
    # Same weights + same multinomial seed => exact match; allow tiny float noise.
    assert l1 < 1e-9, f"class freq L1={l1}"


def test_smoke_train_fast_writes_outputs():
    """(d) train_fast --limit 200 --epochs 2 --device cpu writes train.py artifacts."""
    if not PY.is_file():
        pytest.skip("venv python missing")
    if not MANIFEST.is_file():
        pytest.skip("manifest missing")
    out = ROOT / "sign_to_speech" / "train" / "runs" / "fastdata_smoke"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY),
        "-m",
        "sign_to_speech.train.train_fast",
        "--limit",
        "200",
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--batch-size",
        "32",
        "--skip-onnx",
        "--out-dir",
        str(out),
    ]
    env = {**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(ROOT)}
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"train_fast failed rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    for name in ("model.pt", "metrics.json", "model_card.json", "train.log"):
        assert (out / name).is_file(), f"missing {name}"
    # per_class_accuracy.json only if test split non-empty
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics.get("fast_data") is True
    assert "epochs" in metrics
