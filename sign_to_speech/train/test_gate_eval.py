"""Unit tests for gate_eval with synthetic probabilities (no model load)."""
from __future__ import annotations

import numpy as np

from sign_to_speech.train.gate_eval import (
    clustered_bootstrap,
    ensemble_agree,
    fit_per_class_thresholds,
    gate_mask,
    pick_threshold_for_target,
    run_gate_study,
    signer_clusters,
    wilson_interval,
)


def _synth_cache(n: int = 200, c: int = 10, m: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(m, n, c)).astype(np.float32)
    # Softmax
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    member = e / e.sum(axis=-1, keepdims=True)
    mean = member.mean(axis=0)
    y = rng.integers(0, c, size=n)
    # Make ~70% correct by bumping true class on mean.
    for i in range(n):
        if rng.random() < 0.7:
            mean[i, y[i]] = mean[i].max() + 0.5
            mean[i] = mean[i] / mean[i].sum()
    glosses = [f"g{int(yi)}" for yi in y]
    sources = ["wlasl" if i % 2 == 0 else "hf_asl" for i in range(n)]
    clip_ids = [f"id-{i}" for i in range(n)]
    signers = [f"s{i % 20}" for i in range(n)]
    classes = [f"g{i}" for i in range(c)]

    def pack(prefix, member_p, mean_p, y_p):
        return {
            f"{prefix}_member": member_p,
            f"{prefix}_mean": mean_p,
            f"{prefix}_y": y_p,
            f"{prefix}_glosses": glosses,
            f"{prefix}_sources": sources,
            f"{prefix}_clip_ids": clip_ids,
            f"{prefix}_signers": signers,
        }

    cache = {"classes": classes, "meta": {"synthetic": True}}
    cache.update(pack("val", member, mean, y))
    # Independent test draw.
    cache2 = _synth_cache.__wrapped(n, c, m, seed + 1) if False else None
    rng2 = np.random.default_rng(seed + 1)
    logits2 = rng2.normal(size=(m, n, c)).astype(np.float32)
    e2 = np.exp(logits2 - logits2.max(axis=-1, keepdims=True))
    member2 = e2 / e2.sum(axis=-1, keepdims=True)
    mean2 = member2.mean(0)
    y2 = rng2.integers(0, c, size=n)
    for i in range(n):
        if rng2.random() < 0.65:
            mean2[i, y2[i]] = mean2[i].max() + 0.5
            mean2[i] = mean2[i] / mean2[i].sum()
    glosses2 = [f"g{int(yi)}" for yi in y2]
    cache.update(
        {
            "test_member": member2,
            "test_mean": mean2,
            "test_y": y2,
            "test_glosses": glosses2,
            "test_sources": sources,
            "test_clip_ids": clip_ids,
            "test_signers": signers,
        }
    )
    return cache


def test_pick_threshold_reaches_or_reports_best():
    scores = np.linspace(0.1, 0.99, 100)
    correct = scores > 0.5
    thr, pick = pick_threshold_for_target(scores, correct, target_acc=0.85)
    assert pick["answered"] > 0
    assert pick.get("reached") is True
    assert pick["accuracy_answered"] >= 0.85
    assert 0.0 < thr <= 1.0


def test_ensemble_agree_and_masks():
    member = np.zeros((3, 4, 5), dtype=np.float32)
    member[:, 0, 1] = 1.0  # all agree class 1
    member[0, 1, 2] = 1.0
    member[1, 1, 3] = 1.0
    member[2, 1, 3] = 1.0  # disagree on row 1
    member[:, 2, 0] = 1.0
    member[:, 3, 4] = 1.0
    agree = ensemble_agree(member)
    assert agree[0] and not agree[1] and agree[2] and agree[3]
    mean = member.mean(0)
    mask = gate_mask(mean, kind="disagree", threshold=0.3, member_probs=member)
    assert mask[0] and not mask[1]


def test_per_class_shrink_uses_global_for_rare():
    rng = np.random.default_rng(0)
    n, c = 100, 5
    probs = rng.dirichlet(np.ones(c), size=n).astype(np.float32)
    y = rng.integers(0, c, size=n)
    thr = fit_per_class_thresholds(
        probs, y, global_thr=0.7, k_shrink=10.0, min_count=1000
    )
    assert np.allclose(thr, 0.7)


def test_wilson_and_bootstrap():
    lo, hi = wilson_interval(8, 10)
    assert 0.0 <= lo <= 0.8 <= hi <= 1.0
    probs = np.eye(5, dtype=np.float32)
    y = np.arange(5)
    mask = np.ones(5, dtype=bool)
    clusters = np.array([0, 0, 1, 1, 2])
    boot = clustered_bootstrap(probs, y, mask, clusters, n_boot=50, seed=1)
    assert "top1" in boot and boot["top1"]["mean"] == 1.0


def test_run_gate_study_synthetic():
    cache = _synth_cache()
    report, thr = run_gate_study(cache, n_boot=20, seed=0, hard_list=["g0", "g1"])
    assert len(report["gates"]) == 6
    names = [g["name"] for g in report["gates"]]
    assert "global_maxprob" in names
    assert "per_class_hard_list" in names
    assert "confidence_threshold" in thr
    assert thr["ensemble_disagreement"] is True


def test_signer_clusters_fallback_to_source():
    cl = signer_clusters([None, "a", None], ["wlasl", "wlasl", "hf_asl"], ["x", "y", "z"])
    assert cl[0] != cl[2]
    assert len(set(cl.tolist())) == 3
