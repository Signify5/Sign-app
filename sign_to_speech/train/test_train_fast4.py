"""CPU smoke tests for train_fast4 knobs (limit 200, epochs 2).

Each flag is its own short run under runs/next_smoke/. Does not touch other
run dirs. Also checks the pure helpers without a dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sign_to_speech.train.eval_selective import load_run
from sign_to_speech.train.model import PhonologicalHeads, build_model
from sign_to_speech.train.train_fast4 import (
    Knobs,
    phon_term,
    focal_nll,
    main as fast4_main,
    orig_hardneg_term,
    symmetric_kl,
)

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "sign_to_speech" / "train" / "runs" / "next_smoke"
MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"


def test_hardneg_pushes_only_orig_rows_and_has_grad():
    logits = torch.tensor(
        [[0.2, 3.0, 0.0], [0.2, 3.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    y = torch.tensor([0, 0])
    term, n = orig_hardneg_term(logits, y, ["wlasl", "asl_citizen"], weight=1.0)
    assert n == 1
    term.backward()
    assert logits.grad is not None
    # Orig row: true class 0 should be pushed up (negative grad), hard class 1 down.
    assert float(logits.grad[0, 0]) < 0.0
    assert float(logits.grad[0, 1]) > 0.0
    assert torch.allclose(logits.grad[1], torch.zeros(3))
    assert torch.isfinite(term)


def test_hardneg_zero_when_no_orig():
    logits = torch.zeros(2, 3, requires_grad=True)
    y = torch.tensor([1, 0])
    term, n = orig_hardneg_term(logits, y, ["asl_citizen", "kaggle_asl_signs"], weight=0.5)
    assert n == 0
    assert float(term) == 0.0


def test_focal_downweights_a_confident_row():
    logits = torch.tensor([[8.0, 0.0, 0.0], [0.2, 0.1, 0.0]], dtype=torch.float32)
    y = torch.tensor([0, 0])
    loss = focal_nll(logits, y, gamma=2.0)
    assert float(loss[0]) < float(loss[1])
    logits2 = logits.detach().clone().requires_grad_(True)
    focal_nll(logits2, y, gamma=2.0).sum().backward()
    assert logits2.grad is not None
    assert torch.isfinite(logits2.grad).all()


def test_symmetric_kl_zero_when_forwards_match():
    logits = torch.tensor([[1.0, 2.0, 0.5], [0.0, 0.2, 0.1]], requires_grad=True)
    kl = symmetric_kl(logits, logits.detach())
    assert float(kl.detach()) == pytest.approx(0.0, abs=1e-6)
    other = logits.detach() + torch.tensor([0.4, -0.2, 0.1])
    kl2 = symmetric_kl(logits, other)
    kl2.backward()
    assert float(kl2.detach()) > 0.0
    assert logits.grad is not None
    assert float(logits.grad.abs().sum()) > 0.0


def test_subcenter_head_takes_best_centre_per_class():
    torch.manual_seed(0)
    m = build_model(3, arch="gru_large", feat_dim=8, subcenters=2).eval()
    x = torch.randn(4, 16, 8)
    logits, emb = m(x)
    assert m.weight.shape[0] == 6 and logits.shape == (4, 3)
    all_cos = torch.nn.functional.normalize(emb, dim=-1) @ torch.nn.functional.normalize(m.weight, dim=-1).t()
    assert torch.allclose(logits, m.logit_scale * all_cos.view(4, 3, 2).amax(-1))


def test_phon_term_skips_unlabelled_rows_and_trains_the_embedding():
    knobs = Knobs(0.0, 0.0, 0.0)
    knobs.phon_heads = PhonologicalHeads(4, {"handshape": 3, "contact": 2})
    knobs.phon_map = {"a": {"handshape": 1, "contact": -1}}
    emb = torch.randn(2, 4, requires_grad=True)
    term = phon_term(knobs, emb, ["a", "unknown"])
    term.backward()
    assert torch.isfinite(term) and float(emb.grad[0].abs().sum()) > 0 and float(emb.grad[1].abs().sum()) == 0
    assert float(phon_term(knobs, emb, ["unknown", "unknown"])) == 0.0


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
    payload = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    for v in payload["state_dict"].values():
        if torch.is_floating_point(v):
            assert torch.isfinite(v).all()
    return metrics


@pytest.mark.parametrize(
    "name,extra,key,value",
    [
        ("hardneg", ["--orig-hardneg", "0.5"], "orig_hardneg", 0.5),
        ("focal", ["--focal-gamma", "2"], "focal_gamma", 2.0),
        ("rdrop", ["--rdrop", "0.5"], "rdrop", 0.5),
        ("mixup", ["--seq-mixup", "0.2", "--rdrop", "0.5"], "seq_mixup", 0.2),
        ("phon", ["--phon-weight", "0.5", "--two-stage", "--ckpt"], "phon_weight", 0.5),
        ("subcenter", ["--subcenters", "3", "--margin-loss", "cosface"], "rdrop", None),
    ],
)
def test_fast4_smoke_flags(name: str, extra: list, key: str, value: float):
    if not MANIFEST.is_file():
        pytest.skip("lexical_common.json missing")
    out = SMOKE / f"fast4_{name}"
    out.mkdir(parents=True, exist_ok=True)
    rc = fast4_main(_base_argv(out, *extra))
    assert rc == 0
    metrics = _assert_run_ok(out)
    assert metrics.get("train_fast4") is True
    assert metrics.get(key) == pytest.approx(value)
    if name == "focal":
        assert metrics.get("focal_replaces_smoothing") is True
    if name == "rdrop":
        assert int(metrics.get("rdrop_steps") or 0) > 0
    if name == "subcenter":  # saved model must reload with 3 centres per class
        model, _s, classes, _p = load_run(out, torch.device("cpu"))
        assert model.weight.shape[0] == 3 * len(classes)
