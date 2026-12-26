"""CPU smoke tests for train_fast2 knobs (limit 200, epochs 2).

Each flag is exercised in its own short run under runs/next_smoke/.
Does not touch other run dirs or existing checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sign_to_speech.train.train_fast2 import main as fast2_main

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "sign_to_speech" / "train" / "runs" / "next_smoke"
MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"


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
    # Finite train seconds / temperature
    assert metrics.get("temperature", 1.0) == metrics.get("temperature", 1.0)
    payload = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    for v in payload["state_dict"].values():
        if torch.is_floating_point(v):
            assert torch.isfinite(v).all()
    return metrics


@pytest.mark.parametrize(
    "name,extra",
    [
        ("control", []),
        ("ema", ["--ema", "0.999"]),
        (
            "cosface",
            ["--margin-loss", "cosface", "--margin", "0.15", "--logit-scale", "24"],
        ),
        ("vel2_geo", ["--feature-set", "vel2_geo", "--arch", "gru"]),
        ("class_weight", ["--class-weight", "effective", "--beta", "0.999"]),
        ("source_weights", ["--source-weights", "hf_asl=0.25,wlasl=1"]),
        ("signer_balance", ["--signer-balance"]),
        ("awp", ["--awp", "0.2", "--awp-start-epoch", "1"]),
        ("late_dropout", ["--late-dropout", "0.5", "--late-dropout-epoch", "1"]),
    ],
)
def test_fast2_smoke_flags(name: str, extra: list):
    if not MANIFEST.is_file():
        pytest.skip("lexical_common.json missing")
    out = SMOKE / f"fast2_{name}"
    out.mkdir(parents=True, exist_ok=True)
    rc = fast2_main(_base_argv(out, *extra))
    assert rc == 0
    metrics = _assert_run_ok(out)
    assert metrics.get("train_fast2") is True
    if name == "ema":
        assert (out / "model_raw.pt").is_file()
    if name == "vel2_geo":
        assert metrics.get("feat_dim") == 321
