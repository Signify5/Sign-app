"""CPU smoke tests for train_fast3 knobs (limit 200, epochs 2).

Each flag is its own short run under runs/next_smoke/. Does not touch other
run dirs. Also checks the pure helpers without a dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sign_to_speech.train.train_fast3 import (
    apply_orig_margin,
    apply_pair_mix,
    dro_loss,
    main as fast3_main,
    plan_samegloss_mix,
)

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "sign_to_speech" / "train" / "runs" / "next_smoke"
MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"


def test_orig_margin_touches_only_orig_rows():
    logits = torch.tensor([[2.0, 0.5, 0.0], [2.0, 0.5, 0.0]], dtype=torch.float32)
    y = torch.tensor([0, 0])
    out = apply_orig_margin(logits, y, ["wlasl", "asl_citizen"], margin=0.2, logit_scale=10.0)
    assert torch.allclose(out[1], logits[1])
    assert torch.allclose(out[0, 0], torch.tensor(2.0 - 2.0))
    assert torch.allclose(out[0, 1:], logits[0, 1:])


def test_samegloss_mix_pairs_different_sources_and_grad():
    y = torch.tensor([3, 3, 4])
    sources = ["wlasl", "hf_asl", "hf_asl"]
    gen = torch.Generator().manual_seed(0)
    ii, jj, lam = plan_samegloss_mix(y, sources, prob=1.0, gen=gen)
    assert int(ii.numel()) == 2  # both class-3 rows; class 4 has no partner
    emb = torch.randn(3, 4, requires_grad=True)
    out = apply_pair_mix(emb, ii, jj, lam)
    out.sum().backward()
    assert emb.grad is not None
    assert torch.isfinite(emb.grad).all()
    assert float(emb.grad.abs().sum()) > 0


def test_dro_upweights_the_worse_group():
    per = torch.tensor([2.0, 2.0, 0.1, 0.1], requires_grad=True)
    gids = torch.tensor([0, 0, 1, 1])
    q = torch.tensor([0.5, 0.5])
    loss = dro_loss(per, gids, q, eta=0.5)
    loss.backward()
    assert per.grad is not None
    assert float(q[0]) > float(q[1])
    assert torch.isfinite(loss)


def _base_argv(out: Path, *extra: str) -> list:
    return [
        "--manifest",
        str(MANIFEST),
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
        *extra,
    ]


def _assert_run_ok(out: Path) -> dict:
    assert (out / "model.pt").is_file()
    assert (out / "metrics.json").is_file()
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics.get("temperature", 1.0) == metrics.get("temperature", 1.0)
    payload = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    for v in payload["state_dict"].values():
        if torch.is_floating_point(v):
            assert torch.isfinite(v).all()
    return metrics


@pytest.mark.parametrize(
    "name,extra,key,value",
    [
        ("groupdro", ["--group-dro", "0.01"], "group_dro", 0.01),
        ("orig_margin", ["--orig-margin", "0.10"], "orig_margin", 0.10),
        ("samegloss", ["--samegloss-mix", "0.5"], "samegloss_mix", 0.5),
    ],
)
def test_fast3_smoke_flags(name: str, extra: list, key: str, value: float):
    if not MANIFEST.is_file():
        pytest.skip("lexical_common.json missing")
    out = SMOKE / f"fast3_{name}"
    out.mkdir(parents=True, exist_ok=True)
    rc = fast3_main(_base_argv(out, *extra))
    assert rc == 0
    metrics = _assert_run_ok(out)
    assert metrics.get("train_fast3") is True
    assert metrics.get(key) == pytest.approx(value)
    if name == "groupdro":
        assert metrics.get("train_fast3_weight_decay") == pytest.approx(1e-3)
        assert metrics.get("group_dro_q_orig") is not None
