"""Evaluation helpers: top-k, per-class accuracy JSON, temperature fit (val only)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sign_to_speech.train.model import TemperatureScaler


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    scaler: Optional[TemperatureScaler] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_y: List[int] = []
    all_gloss: List[str] = []
    all_sources: List[str] = []
    for batch in loader:
        # Support both 3-tuple (legacy) and 4-tuple (features, y, gloss, source).
        if len(batch) == 4:
            x, y, gloss, sources = batch
        else:
            x, y, gloss = batch
            sources = ["unknown"] * len(gloss)
        x = x.to(device)
        logits, _ = model(x)
        if scaler is not None:
            logits = scaler(logits)
        all_logits.append(logits.cpu().numpy())
        all_y.extend(int(v) for v in y.tolist())
        all_gloss.extend(list(gloss))
        all_sources.extend(list(sources))
    if not all_logits:
        return (
            np.zeros((0, 0), np.float32),
            np.zeros((0,), np.int64),
            [],
            [],
        )
    return (
        np.concatenate(all_logits, axis=0),
        np.asarray(all_y, np.int64),
        all_gloss,
        all_sources,
    )


def metrics_by_source(
    logits: np.ndarray,
    y: np.ndarray,
    sources: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """top-1 / top-5 broken down by clip `source` field."""
    out: Dict[str, Dict[str, Any]] = {}
    if len(y) == 0:
        return out
    k5 = min(5, logits.shape[1] if logits.size else 1)
    for src in sorted(set(sources)):
        mask = np.asarray([s == src for s in sources], dtype=bool)
        n = int(mask.sum())
        if n == 0:
            continue
        out[src] = {
            "num_examples": n,
            "top1": topk_accuracy(logits[mask], y[mask], 1),
            "top5": topk_accuracy(logits[mask], y[mask], k5),
        }
    return out


def topk_accuracy(logits: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    if len(y) == 0:
        return float("nan")
    pred = np.argsort(-logits, axis=1)[:, :k]
    hits = np.any(pred == y[:, None], axis=1)
    return float(hits.mean())


def per_class_accuracy(
    logits: np.ndarray,
    y: np.ndarray,
    idx_to_class: Sequence[str],
) -> List[Dict[str, Any]]:
    """Build rows for build_enable_list.py (gloss, accuracy, n, correct)."""
    correct_by: Dict[int, int] = defaultdict(int)
    n_by: Dict[int, int] = defaultdict(int)
    if len(y):
        pred = np.argmax(logits, axis=1)
        for yi, pi in zip(y.tolist(), pred.tolist()):
            n_by[yi] += 1
            if yi == pi:
                correct_by[yi] += 1
    rows: List[Dict[str, Any]] = []
    for i, gloss in enumerate(idx_to_class):
        n = int(n_by.get(i, 0))
        c = int(correct_by.get(i, 0))
        acc = (c / n) if n > 0 else 0.0
        rows.append({"gloss": gloss, "accuracy": float(acc), "n": n, "correct": c})
    return rows


def subset_mask_by_train_count(
    glosses: Sequence[str],
    train_counts: Dict[str, int],
    min_clips: int = 5,
) -> np.ndarray:
    return np.asarray([train_counts.get(g, 0) >= min_clips for g in glosses], dtype=bool)


def metrics_report(
    logits: np.ndarray,
    y: np.ndarray,
    glosses: Sequence[str],
    idx_to_class: Sequence[str],
    train_counts: Dict[str, int],
    min_clips: int = 5,
    sources: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    per_class = per_class_accuracy(logits, y, idx_to_class)
    top1 = topk_accuracy(logits, y, 1)
    top5 = topk_accuracy(logits, y, min(5, logits.shape[1] if logits.size else 1))

    # Restrict to classes with >= min_clips train examples AND present in this eval set.
    eligible = {g for g, n in train_counts.items() if n >= min_clips}
    keep = np.asarray([g in eligible for g in glosses], dtype=bool)
    if keep.any():
        top1_ge5 = topk_accuracy(logits[keep], y[keep], 1)
        top5_ge5 = topk_accuracy(logits[keep], y[keep], min(5, logits.shape[1]))
        n_ge5 = int(keep.sum())
    else:
        top1_ge5 = float("nan")
        top5_ge5 = float("nan")
        n_ge5 = 0

    report: Dict[str, Any] = {
        "num_examples": int(len(y)),
        "top1": top1,
        "top5": top5,
        "top1_classes_ge5_train": top1_ge5,
        "top5_classes_ge5_train": top5_ge5,
        "num_examples_classes_ge5_train": n_ge5,
        "per_class": per_class,
    }
    if sources is not None:
        report["by_source"] = metrics_by_source(logits, y, sources)
    return report


def fit_temperature(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_iter: int = 50,
    lr: float = 0.01,
) -> TemperatureScaler:
    """Optimize temperature on validation logits only (never on test)."""
    logits_np, y_np, _, _ = collect_logits(model, loader, device, scaler=None)
    scaler = TemperatureScaler(1.0).to(device)
    if len(y_np) == 0:
        return scaler
    logits = torch.from_numpy(logits_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    opt = torch.optim.LBFGS([scaler.log_t], lr=lr, max_iter=max_iter)

    def _closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(scaler(logits), y)
        loss.backward()
        return loss

    opt.step(_closure)
    return scaler


def per_class_doc(
    per_class_rows: List[Dict[str, Any]],
    *,
    split: str = "test",
    metric: str = "top1_accuracy",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """JSON schema expected by sign_to_speech.safety.build_enable_list."""
    doc: Dict[str, Any] = {
        "version": 1,
        "split": split,
        "metric": metric,
        "classes": per_class_rows,
    }
    if extra:
        doc.update(extra)
    return doc
