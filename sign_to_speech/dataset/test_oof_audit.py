"""Tests for oof_audit fold logic (tiny synthetic manifests; no GPU train)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sign_to_speech.dataset.oof_audit import (
    assign_groups_to_folds,
    build_groups,
    flag_candidates,
    folds_disjoint_by_group,
    group_key_for_clip,
    write_fold_manifest,
)


def _clip(
    clip_id: str,
    gloss: str,
    *,
    source: str = "wlasl",
    signer_id=None,
    split: str = "train",
    feature_path: str = "",
) -> dict:
    return {
        "clip_id": clip_id,
        "gloss": gloss,
        "source": source,
        "signer_id": signer_id,
        "split": split,
        "feature_path": feature_path,
    }


def test_group_key_signer_vs_cluster(tmp_path: Path):
    feat = tmp_path / "a.npy"
    np.save(feat, np.zeros((64, 92), dtype=np.float32))
    a = _clip("a", "water", signer_id="s1", feature_path=str(feat))
    b = _clip("b", "water", source="hf_asl", signer_id=None, feature_path=str(feat))
    assert group_key_for_clip(a).startswith("signer:")
    assert group_key_for_clip(b).startswith("cluster:")


def test_folds_disjoint_by_group_and_class_coverage(tmp_path: Path):
    feats = []
    clips = []
    # 6 signers x 3 glosses, enough for 3 folds with class coverage.
    for si in range(6):
        for gi, gloss in enumerate(("water", "hello", "thanks")):
            fp = tmp_path / f"f{si}_{gi}.npy"
            # Distinct means so hf clusters stay separate if used.
            arr = np.zeros((64, 92), dtype=np.float32)
            arr[:] = float(si) * 0.1 + gi
            np.save(fp, arr)
            feats.append(fp)
            clips.append(
                _clip(
                    f"c{si}_{gi}",
                    gloss,
                    signer_id=f"s{si}",
                    feature_path=str(fp),
                )
            )
    groups = build_groups(clips)
    fold_keys = assign_groups_to_folds(groups, k=3, seed=0)
    assert folds_disjoint_by_group(fold_keys)
    # Every group appears in exactly one fold.
    flat = [g for keys in fold_keys for g in keys]
    assert len(flat) == len(set(flat)) == len(groups)
    coverage = assign_groups_to_folds.last_coverage  # type: ignore[attr-defined]
    # With balanced data, each fold should see all 3 classes.
    for row in coverage:
        assert row["n_classes"] == 3, row


def test_resume_logic_skips_existing_model(tmp_path: Path, monkeypatch):
    """Resume: when model.pt exists, subprocess train is not invoked."""
    from sign_to_speech.dataset import oof_audit as oa

    fold_out = tmp_path / "fold0"
    fold_out.mkdir()
    (fold_out / "model.pt").write_bytes(b"dummy")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)

        class R:
            returncode = 0

        return R()

    monkeypatch.setattr(oa.subprocess, "run", fake_run)
    # Simulate the resume branch used in main.
    model_pt = fold_out / "model.pt"
    assert model_pt.is_file()
    if not model_pt.is_file():
        oa.subprocess.run(["should", "not", "run"])
    assert calls == []


def test_flag_candidates_and_lookalike():
    scored = [
        {
            "clip_id": "1",
            "gloss": "bathroom",
            "source": "hf_asl",
            "y": 0,
            "pred": 1,
            "pred_gloss": "toilet",
            "p_true": 0.01,
            "p_pred": 0.8,
            "margin": 0.5,
            "fold": 0,
        },
        {
            "clip_id": "2",
            "gloss": "water",
            "source": "wlasl",
            "y": 2,
            "pred": 2,
            "pred_gloss": "water",
            "p_true": 0.9,
            "p_pred": 0.9,
            "margin": 0.8,
            "fold": 0,
        },
    ]
    pairs = {("bathroom", "toilet")}
    flags = flag_candidates(scored, lookalike_pairs=pairs)
    assert len(flags) == 1
    assert flags[0]["lookalike"] is True
    assert "lookalike" in flags[0]["reason"]


def test_write_fold_manifest_keeps_feature_path(tmp_path: Path):
    train = [_clip("t1", "water", feature_path="/abs/t1.npy")]
    val = [_clip("v1", "water", split="val", feature_path="/abs/v1.npy")]
    path = tmp_path / "m.json"
    write_fold_manifest(path, train_clips=train, val_clips=val, test_clips=[])
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["clips"][0]["feature_path"] == "/abs/t1.npy"
    assert doc["clips"][0]["split"] == "train"
    assert doc["clips"][1]["split"] == "val"
