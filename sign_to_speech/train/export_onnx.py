"""Export TemporalConvGRU to ONNX and benchmark onnxruntime CPU latency."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from sign_to_speech.landmarks.normalize import FEAT_DIM, NORM_VERSION, SEQ_LEN


class _LogitsOnly(torch.nn.Module):
    """Wrap model so ONNX graph returns calibrated logits only."""

    def __init__(self, model: torch.nn.Module, temperature: float = 1.0) -> None:
        super().__init__()
        self.model = model
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(x)
        return logits / max(self.temperature, 1e-3)


def export_onnx(
    model: torch.nn.Module,
    out_path: Path,
    *,
    temperature: float = 1.0,
    opset: int = 18,
    feat_dim: Optional[int] = None,
) -> Path:
    """Export logits-only graph. Requires `onnx` (+ `onnxscript` on torch>=2.9)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _LogitsOnly(model.cpu().eval(), temperature=temperature)
    fdim = int(feat_dim) if feat_dim is not None else int(getattr(model, "feat_dim", FEAT_DIM))
    dummy = torch.zeros(1, SEQ_LEN, fdim, dtype=torch.float32)
    # Torch 2.9 defaults to the dynamo exporter; keep a fixed batch in the graph
    # for browser/CPU inference and rely on ORT to accept batch=1.
    try:
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            input_names=["features"],
            output_names=["logits"],
            opset_version=opset,
            dynamo=True,
        )
    except Exception:
        # Older torch, dynamo export failures, or Windows console Unicode noise
        # from torch.onnx verbose prints -- fall back to legacy exporter.
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    return out_path


def benchmark_onnx_cpu(
    onnx_path: Path,
    runs: int = 50,
    warmup: int = 10,
    feat_dim: int = FEAT_DIM,
) -> Dict[str, Any]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.zeros((1, SEQ_LEN, int(feat_dim)), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {"features": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"features": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "runs": runs,
        "warmup": warmup,
        "input_shape": [1, SEQ_LEN, FEAT_DIM],
        "ms_mean": float(arr.mean()),
        "ms_p50": float(np.median(arr)),
        "ms_p95": float(np.percentile(arr, 95)),
    }


def write_model_card(
    path: Path,
    *,
    classes: list,
    metrics: Dict[str, Any],
    onnx_path: Optional[Path],
    onnx_bytes: Optional[int],
    onnx_bench: Optional[Dict[str, Any]],
    temperature: float,
    head: str,
    seed: int,
    notes: Optional[list] = None,
) -> None:
    card = {
        "name": "sign_to_speech_lexical_v1",
        "norm_version": NORM_VERSION,
        "seq_len": SEQ_LEN,
        "feat_dim": FEAT_DIM,
        "num_classes": len(classes),
        "classes": classes,
        "head": head,
        "temperature": temperature,
        "seed": seed,
        "metrics": metrics,
        "onnx": {
            "path": str(onnx_path).replace("\\", "/") if onnx_path else None,
            "bytes": onnx_bytes,
            "size_mb": round(onnx_bytes / (1024 * 1024), 3) if onnx_bytes else None,
            "cpu_inference": onnx_bench,
        },
        "notes": notes or [
            "Temporal conv + bidirectional GRU with cosine/prototype head.",
            "Temperature fitted on val only; test metrics are held-out signers.",
            "Never tune hyperparameters on the test split.",
        ],
    }
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
