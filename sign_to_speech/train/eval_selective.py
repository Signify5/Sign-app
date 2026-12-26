"""Selective (abstain-aware) evaluation for the common-words model.

Thresholds are chosen on the val split (calibrated max-probability); test
numbers are reported at those val-chosen thresholds. Never tune on test.

Single run:

  venv/Scripts/python.exe -m sign_to_speech.train.eval_selective \\
    --run-dir sign_to_speech/train/runs/smoke_common \\
    --manifest sign_to_speech/dataset/common/lexical_common.json

Ensemble (mean of per-member calibrated probabilities; each member keeps its
own temperature from training):

  venv/Scripts/python.exe -m sign_to_speech.train.eval_selective \\
    --runs runs/a_s42 runs/a_s43 runs/a_s44 \\
    --out-json runs/a_ensemble/selective_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.train.augment import (  # noqa: E402
    frame_dropout_interp,
    scale_rotate,
    speed_resample,
)
from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    LandmarkDataset,
    filter_clips_with_features,
    load_manifest,
    split_clips,
    train_clip_counts,
)
from sign_to_speech.train.features_extra import feat_dim_for  # noqa: E402
from sign_to_speech.train.metrics import collect_logits, topk_accuracy  # noqa: E402
from sign_to_speech.train.model import TemperatureScaler, build_model  # noqa: E402

RISKY_PAIRS = ROOT / "sign_to_speech" / "safety" / "risky_pairs.json"


def _collate(batch):
    xs, ys, glosses, sources = zip(*batch)
    return (
        torch.stack(xs, 0),
        torch.tensor(ys, dtype=torch.long),
        list(glosses),
        list(sources),
    )


def load_run(
    run_dir: Path,
    device: torch.device,
) -> Tuple[torch.nn.Module, TemperatureScaler, List[str], Dict[str, Any]]:
    payload = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    classes: List[str] = list(payload["classes"])
    args_p = payload.get("args") or {}
    head = payload.get("head") or args_p.get("head", "cosine")
    hidden = int(args_p.get("hidden", 128))
    embed_dim = int(payload.get("embed_dim") or args_p.get("embed_dim", 128))
    dropout = float(args_p.get("dropout", 0.3))
    arch = str(payload.get("arch") or args_p.get("arch", "gru"))
    feature_set = str(payload.get("feature_set") or args_p.get("feature_set", "base"))
    feat_dim = int(payload.get("feat_dim") or feat_dim_for(feature_set))
    model = build_model(
        len(classes),
        head=head,
        hidden=hidden,
        embed_dim=embed_dim,
        dropout=dropout,
        feat_dim=feat_dim,
        arch=arch,
        subcenters=int(args_p.get("subcenters", 1)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    temperature = float(payload.get("temperature", 1.0))
    scaler = TemperatureScaler(temperature).to(device)
    # Freeze T to the saved value (already fit on val during training).
    scaler.log_t.requires_grad_(False)
    payload = dict(payload)
    payload["_feature_set"] = feature_set
    return model, scaler, classes, payload


def _time_shift(feats: np.ndarray, shift: int) -> np.ndarray:
    out = np.zeros_like(feats)
    if shift == 0:
        return feats.astype(np.float32, copy=True)
    if shift > 0:
        out[shift:] = feats[:-shift]
        out[:shift] = feats[:1]
    else:
        s = -shift
        out[:-s] = feats[s:]
        out[-s:] = feats[-1:]
    return out.astype(np.float32)


def tta_variants(feats: np.ndarray, n: int, *, allow_mirror: bool = False) -> List[np.ndarray]:
    """Cheap deterministic TTA variants. n=1 returns [feats] only."""
    base = feats.astype(np.float32, copy=True)
    if n <= 1:
        return [base]
    rng = np.random.default_rng(0)
    variants = [base]
    catalog = [
        lambda: _time_shift(base, 2),
        lambda: _time_shift(base, -2),
        lambda: speed_resample(base, rng, speed_range=(0.9, 0.9)),
        lambda: speed_resample(base, rng, speed_range=(1.1, 1.1)),
        lambda: scale_rotate(base, rng, scale_range=(0.97, 0.97), rot_deg=0.0),
        lambda: scale_rotate(base, rng, scale_range=(1.03, 1.03), rot_deg=0.0),
        lambda: scale_rotate(base, rng, scale_range=(1.0, 1.0), rot_deg=5.0),
        lambda: scale_rotate(base, rng, scale_range=(1.0, 1.0), rot_deg=-5.0),
    ]
    # Mirror only when explicitly enabled (hand_swap path).
    if allow_mirror:
        from sign_to_speech.train.augment import mirror_handedness

        catalog.append(lambda: mirror_handedness(base))
    for i, fn in enumerate(catalog):
        if len(variants) >= n:
            break
        variants.append(fn())
    while len(variants) < n:
        variants.append(base)
    return variants[:n]


def collect_probs_tta(
    model: torch.nn.Module,
    scaler: TemperatureScaler,
    clips: Sequence[dict],
    class_to_idx: Dict[str, int],
    device: torch.device,
    *,
    feature_set: str = "base",
    tta: int = 1,
    allow_mirror: bool = False,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Average calibrated probs over TTA variants per clip."""
    from sign_to_speech.train.features_extra import expand_features

    ys: List[int] = []
    glosses: List[str] = []
    sources: List[str] = []
    all_probs: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for c in clips:
            if c["gloss"] not in class_to_idx:
                continue
            feats = np.load(c["feature_path"]).astype(np.float32)
            variants = tta_variants(feats, max(1, int(tta)), allow_mirror=allow_mirror)
            expanded = [
                expand_features(v, feature_set) for v in variants
            ]
            x = torch.from_numpy(np.stack(expanded, 0)).to(device)
            # Mini-batch if many TTA views.
            logits_parts = []
            for i in range(0, x.size(0), batch_size):
                chunk = x[i : i + batch_size]
                logits, _ = model(chunk)
                logits = scaler(logits)
                logits_parts.append(logits.cpu())
            logits = torch.cat(logits_parts, 0)
            probs = F.softmax(logits, dim=-1).numpy().mean(axis=0)
            all_probs.append(probs.astype(np.float32))
            ys.append(class_to_idx[c["gloss"]])
            glosses.append(c["gloss"])
            sources.append(str(c.get("source") or "unknown"))
    if not all_probs:
        return (
            np.zeros((0, len(class_to_idx)), np.float32),
            np.zeros((0,), np.int64),
            [],
            [],
        )
    return np.stack(all_probs, 0), np.asarray(ys, np.int64), glosses, sources


def risky_pair_report(
    probs: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    *,
    conf_thr: float,
    margin_thr: Optional[float],
    risky_path: Path = RISKY_PAIRS,
) -> Dict[str, Any]:
    if not risky_path.is_file():
        return {"available": False, "path": str(risky_path)}
    doc = json.loads(risky_path.read_text(encoding="utf-8"))
    class_set = set(classes)
    pairs = []
    for p in doc.get("pairs", []):
        a, b = p.get("a"), p.get("b")
        if a in class_set and b in class_set:
            pairs.append({"a": a, "b": b, "severity": p.get("severity"), "category": p.get("category")})
    idx = {g: i for i, g in enumerate(classes)}
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    answered = conf >= float(conf_thr)
    if margin_thr is not None:
        part = np.partition(probs, -2, axis=1)
        answered = answered & ((conf - part[:, -2]) >= float(margin_thr))
    rows = []
    for pair in pairs:
        ia, ib = idx[pair["a"]], idx[pair["b"]]
        # Clips whose true label is a or b.
        mask_true = (y == ia) | (y == ib)
        n_true = int(mask_true.sum())
        # Confusion: true a pred b or true b pred a among answered.
        confusions = 0
        abstained = 0
        answered_n = 0
        for i in np.flatnonzero(mask_true):
            if not answered[i]:
                abstained += 1
                continue
            answered_n += 1
            if (y[i] == ia and pred[i] == ib) or (y[i] == ib and pred[i] == ia):
                confusions += 1
        rows.append(
            {
                **pair,
                "n_true": n_true,
                "answered_n": answered_n,
                "abstained_n": abstained,
                "abstain_rate": (abstained / n_true) if n_true else None,
                "confused_n": confusions,
                "confusion_rate_answered": (
                    confusions / answered_n if answered_n else None
                ),
            }
        )
    return {
        "available": True,
        "path": str(risky_path),
        "num_pairs_in_vocab": len(rows),
        "pairs": rows,
    }


def calibrated_probs(logits: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(logits.astype(np.float32))
    return F.softmax(t, dim=-1).numpy()


def selective_curve(
    probs: np.ndarray,
    y: np.ndarray,
    thresholds: Sequence[float],
    *,
    margin_threshold: Optional[float] = None,
) -> List[Dict[str, Any]]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    if margin_threshold is not None:
        part = np.partition(probs, -2, axis=1)
        top2 = part[:, -2]
        margin = conf - top2
    else:
        margin = None
    rows: List[Dict[str, Any]] = []
    n = len(y)
    for thr in thresholds:
        mask = conf >= float(thr)
        if margin is not None:
            mask = mask & (margin >= float(margin_threshold))
        answered = int(mask.sum())
        coverage = answered / max(n, 1)
        if answered == 0:
            acc = float("nan")
        else:
            acc = float((pred[mask] == y[mask]).mean())
        rows.append(
            {
                "threshold": float(thr),
                "coverage": float(coverage),
                "answered": answered,
                "accuracy_answered": acc,
                "margin_threshold": (
                    float(margin_threshold) if margin_threshold is not None else None
                ),
            }
        )
    return rows


def first_threshold_for(
    curve: Sequence[Dict[str, Any]],
    target_acc: float,
) -> Dict[str, Any]:
    for row in sorted(curve, key=lambda r: r["threshold"]):
        acc = row["accuracy_answered"]
        if acc == acc and acc >= target_acc and row["answered"] > 0:
            return {
                "reached": True,
                "threshold": row["threshold"],
                "coverage": row["coverage"],
                "accuracy_answered": acc,
                "answered": row["answered"],
            }
    # Best achievable on this curve (highest answered accuracy, then coverage).
    best = None
    for row in curve:
        acc = row["accuracy_answered"]
        if acc != acc or row["answered"] <= 0:
            continue
        if best is None or acc > best["accuracy_answered"] + 1e-12 or (
            abs(acc - best["accuracy_answered"]) <= 1e-12
            and row["coverage"] > best["coverage"]
        ):
            best = {
                "reached": False,
                "threshold": row["threshold"],
                "coverage": row["coverage"],
                "accuracy_answered": acc,
                "answered": row["answered"],
            }
    if best is None:
        return {
            "reached": False,
            "threshold": None,
            "coverage": None,
            "accuracy_answered": None,
            "answered": 0,
            "note": f"answered accuracy never reached {target_acc:.0%} on this split",
        }
    best["note"] = (
        f"answered accuracy never reached {target_acc:.0%} on this split; "
        f"best achievable={best['accuracy_answered']:.4f} at thr={best['threshold']}"
    )
    return best


def per_class_answered(
    probs: np.ndarray,
    y: np.ndarray,
    glosses: Sequence[str],
    classes: Sequence[str],
    conf_thr: float,
    *,
    margin_threshold: Optional[float] = None,
) -> List[Dict[str, Any]]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    mask = conf >= float(conf_thr)
    if margin_threshold is not None:
        part = np.partition(probs, -2, axis=1)
        margin = conf - part[:, -2]
        mask = mask & (margin >= float(margin_threshold))
    tp: Dict[int, int] = defaultdict(int)
    fp: Dict[int, int] = defaultdict(int)
    fn: Dict[int, int] = defaultdict(int)
    n_ans: Dict[int, int] = defaultdict(int)
    for yi, pi, m in zip(y.tolist(), pred.tolist(), mask.tolist()):
        if not m:
            continue
        n_ans[yi] += 1
        if pi == yi:
            tp[yi] += 1
        else:
            fp[pi] += 1
            fn[yi] += 1
    rows: List[Dict[str, Any]] = []
    for i, g in enumerate(classes):
        tpi = int(tp.get(i, 0))
        fpi = int(fp.get(i, 0))
        fni = int(fn.get(i, 0))
        prec = tpi / (tpi + fpi) if (tpi + fpi) else float("nan")
        rec = tpi / (tpi + fni) if (tpi + fni) else float("nan")
        rows.append(
            {
                "gloss": g,
                "precision": float(prec) if prec == prec else None,
                "recall": float(rec) if rec == rec else None,
                "answered_n": int(n_ans.get(i, 0)),
                "tp": tpi,
                "fp": fpi,
                "fn": fni,
            }
        )
    return rows


def confusion_pairs(
    probs: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    conf_thr: float,
    top_k: int = 20,
    *,
    margin_threshold: Optional[float] = None,
) -> List[Dict[str, Any]]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    mask = conf >= float(conf_thr)
    if margin_threshold is not None:
        part = np.partition(probs, -2, axis=1)
        margin = conf - part[:, -2]
        mask = mask & (margin >= float(margin_threshold))
    counts: Counter = Counter()
    for yi, pi, m in zip(y.tolist(), pred.tolist(), mask.tolist()):
        if not m or yi == pi:
            continue
        counts[(classes[yi], classes[pi])] += 1
    out = [
        {"true": a, "pred": b, "n": n}
        for (a, b), n in counts.most_common(top_k)
    ]
    return out


def train_source_breakdown(clips: Sequence[dict]) -> Dict[str, int]:
    return dict(
        Counter(
            str(c.get("source") or "unknown")
            for c in clips
            if c.get("split") == "train"
        )
    )


def make_loader(
    clips: Sequence[dict],
    class_to_idx: Dict[str, int],
    *,
    batch_size: int,
    num_workers: int,
    feature_set: str = "base",
) -> Optional[DataLoader]:
    ds = LandmarkDataset(
        clips, class_to_idx, augment=False, feature_set=feature_set
    )
    if len(ds) == 0:
        return None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate,
    )


def _metrics_from_probs(probs: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """top1 / top5 from probability scores (ensemble-friendly)."""
    if len(y) == 0:
        return float("nan"), float("nan")
    logits_like = np.log(np.clip(probs, 1e-12, 1.0))
    return topk_accuracy(logits_like, y, 1), topk_accuracy(
        logits_like, y, min(5, probs.shape[1] if probs.size else 1)
    )


def _split_pack_from_probs(
    probs: np.ndarray,
    y: np.ndarray,
    glosses: Sequence[str],
    sources: Sequence[str],
    thresholds: Sequence[float],
    target_acc: float,
) -> Dict[str, Any]:
    top1, top5 = _metrics_from_probs(probs, y)
    curve = selective_curve(probs, y, thresholds)
    return {
        "y": y,
        "glosses": list(glosses),
        "sources": list(sources),
        "probs": probs,
        "top1": top1,
        "top5": top5,
        "n": int(len(y)),
        "curve": curve,
        "thr_target": first_threshold_for(curve, target_acc),
        "thr_85": first_threshold_for(curve, 0.85),
        "thr_95": first_threshold_for(curve, 0.95),
    }


def collect_member_probs(
    model: torch.nn.Module,
    scaler: TemperatureScaler,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    logits, y, glosses, sources = collect_logits(model, loader, device, scaler=scaler)
    return calibrated_probs(logits), y, glosses, sources


def _choose_operating_rule(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    *,
    target_acc: float,
    thresholds: Sequence[float],
    margin_candidates: Sequence[float],
) -> Dict[str, Any]:
    """Pick conf-only vs conf+margin on VAL. Prefer reached target with more coverage."""
    conf_curve = selective_curve(val_probs, val_y, thresholds)
    conf_pick = first_threshold_for(conf_curve, target_acc)

    margin_options: List[Dict[str, Any]] = []
    for m_thr in margin_candidates:
        curve = selective_curve(val_probs, val_y, thresholds, margin_threshold=m_thr)
        pick = first_threshold_for(curve, target_acc)
        pick = dict(pick)
        pick["margin_threshold"] = float(m_thr)
        pick["curve"] = curve
        margin_options.append(pick)

    best_margin = None
    for opt in margin_options:
        if best_margin is None:
            best_margin = opt
            continue
        # Prefer reached; then higher coverage; then higher accuracy.
        def _key(p: Dict[str, Any]) -> Tuple:
            return (
                1 if p.get("reached") else 0,
                float(p["coverage"]) if p.get("coverage") is not None else -1.0,
                float(p["accuracy_answered"])
                if p.get("accuracy_answered") is not None
                else -1.0,
            )

        if _key(opt) > _key(best_margin):
            best_margin = opt

    conf_score = (
        1 if conf_pick.get("reached") else 0,
        float(conf_pick["coverage"]) if conf_pick.get("coverage") is not None else -1.0,
        float(conf_pick["accuracy_answered"])
        if conf_pick.get("accuracy_answered") is not None
        else -1.0,
    )
    margin_score = (
        (
            1 if best_margin.get("reached") else 0,
            float(best_margin["coverage"])
            if best_margin.get("coverage") is not None
            else -1.0,
            float(best_margin["accuracy_answered"])
            if best_margin.get("accuracy_answered") is not None
            else -1.0,
        )
        if best_margin is not None
        else (-1, -1.0, -1.0)
    )

    use_margin = best_margin is not None and margin_score > conf_score
    if use_margin:
        chosen = {
            "rule": "confidence_and_margin",
            "reached": bool(best_margin.get("reached")),
            "confidence_threshold": best_margin.get("threshold"),
            "margin_threshold": best_margin.get("margin_threshold"),
            "coverage": best_margin.get("coverage"),
            "accuracy_answered": best_margin.get("accuracy_answered"),
            "answered": best_margin.get("answered"),
            "note": best_margin.get("note"),
        }
    else:
        chosen = {
            "rule": "confidence_only",
            "reached": bool(conf_pick.get("reached")),
            "confidence_threshold": conf_pick.get("threshold"),
            "margin_threshold": None,
            "coverage": conf_pick.get("coverage"),
            "accuracy_answered": conf_pick.get("accuracy_answered"),
            "answered": conf_pick.get("answered"),
            "note": conf_pick.get("note"),
        }

    return {
        "chosen": chosen,
        "confidence_only": {
            "reached": bool(conf_pick.get("reached")),
            "confidence_threshold": conf_pick.get("threshold"),
            "margin_threshold": None,
            "coverage": conf_pick.get("coverage"),
            "accuracy_answered": conf_pick.get("accuracy_answered"),
            "answered": conf_pick.get("answered"),
            "note": conf_pick.get("note"),
        },
        "confidence_and_margin": {
            "reached": bool(best_margin.get("reached")) if best_margin else False,
            "confidence_threshold": best_margin.get("threshold") if best_margin else None,
            "margin_threshold": best_margin.get("margin_threshold") if best_margin else None,
            "coverage": best_margin.get("coverage") if best_margin else None,
            "accuracy_answered": (
                best_margin.get("accuracy_answered") if best_margin else None
            ),
            "answered": best_margin.get("answered") if best_margin else 0,
            "note": best_margin.get("note") if best_margin else None,
            "margin_candidates_tried": list(margin_candidates),
        },
    }


def _apply_gate_mask(
    probs: np.ndarray,
    *,
    conf_thr: float,
    margin_thr: Optional[float],
    class_overrides: Optional[Dict[str, float]] = None,
    never_answer: Optional[Sequence[str]] = None,
    classes: Optional[Sequence[str]] = None,
) -> np.ndarray:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    mask = conf >= float(conf_thr)
    if margin_thr is not None:
        part = np.partition(probs, -2, axis=1)
        margin = conf - part[:, -2]
        mask = mask & (margin >= float(margin_thr))
    if classes is not None and (class_overrides or never_answer):
        never = set(never_answer or [])
        overrides = class_overrides or {}
        class_list = list(classes)
        for i in range(len(pred)):
            g = class_list[int(pred[i])]
            if g in never:
                mask[i] = False
                continue
            if g in overrides:
                mask[i] = bool(mask[i] and conf[i] >= float(overrides[g]))
    return mask


def _gate_stats(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    conf_thr: float,
    margin_thr: Optional[float],
    class_overrides: Optional[Dict[str, float]] = None,
    never_answer: Optional[Sequence[str]] = None,
    classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    mask = _apply_gate_mask(
        probs,
        conf_thr=conf_thr,
        margin_thr=margin_thr,
        class_overrides=class_overrides,
        never_answer=never_answer,
        classes=classes,
    )
    pred = probs.argmax(axis=1)
    answered = int(mask.sum())
    n = len(y)
    if answered == 0:
        acc = float("nan")
    else:
        acc = float((pred[mask] == y[mask]).mean())
    return {
        "coverage": answered / max(n, 1),
        "answered": answered,
        "accuracy_answered": acc,
        "n": n,
    }


def build_abstain_doc(
    *,
    val_probs: np.ndarray,
    val_y: np.ndarray,
    test_probs: Optional[np.ndarray],
    test_y: Optional[np.ndarray],
    classes: Sequence[str],
    target_acc: float,
    thresholds: Sequence[float],
    max_never_answer: int = 20,
    max_class_overrides: int = 40,
    raised_threshold: float = 0.95,
) -> Dict[str, Any]:
    margin_candidates = [round(x, 2) for x in (0.05, 0.10, 0.15, 0.20, 0.25)]
    rules = _choose_operating_rule(
        val_probs,
        val_y,
        target_acc=target_acc,
        thresholds=thresholds,
        margin_candidates=margin_candidates,
    )
    chosen = rules["chosen"]
    conf_thr = chosen.get("confidence_threshold")
    margin_thr = chosen.get("margin_threshold")
    if conf_thr is None:
        conf_thr = 0.5

    # Per-class precision on VAL at the chosen gate (before overrides).
    per_class_val = per_class_answered(
        val_probs,
        val_y,
        [classes[i] for i in val_y.tolist()],
        classes,
        float(conf_thr),
        margin_threshold=margin_thr,
    )
    weak = [
        r
        for r in per_class_val
        if (r.get("answered_n") or 0) > 0
        and r.get("precision") is not None
        and float(r["precision"]) < float(target_acc)
    ]
    weak.sort(key=lambda r: (r["precision"], r["answered_n"], r["gloss"]))

    class_overrides: Dict[str, float] = {}
    never_answer: List[str] = []
    coverage_before = _gate_stats(
        val_probs, val_y, conf_thr=float(conf_thr), margin_thr=margin_thr
    )["coverage"]

    for r in weak:
        if len(never_answer) >= max_never_answer and len(class_overrides) >= max_class_overrides:
            break
        g = r["gloss"]
        # Try a raised class-specific threshold first; else never_answer.
        raised = max(float(conf_thr), float(raised_threshold))
        conf = val_probs.max(axis=1)
        pred = val_probs.argmax(axis=1)
        gi = classes.index(g)
        pred_g = pred == gi
        ans = pred_g & (conf >= raised)
        if margin_thr is not None:
            part = np.partition(val_probs, -2, axis=1)
            ans = ans & ((conf - part[:, -2]) >= float(margin_thr))
        if int(ans.sum()) == 0:
            if len(never_answer) < max_never_answer:
                never_answer.append(g)
            continue
        prec = float((val_y[ans] == gi).mean())
        if prec >= float(target_acc) and len(class_overrides) < max_class_overrides:
            class_overrides[g] = raised
        elif len(never_answer) < max_never_answer:
            never_answer.append(g)

    coverage_after = _gate_stats(
        val_probs,
        val_y,
        conf_thr=float(conf_thr),
        margin_thr=margin_thr,
        class_overrides=class_overrides,
        never_answer=never_answer,
        classes=classes,
    )["coverage"]
    coverage_lost = float(coverage_before) - float(coverage_after)

    val_at = _gate_stats(
        val_probs,
        val_y,
        conf_thr=float(conf_thr),
        margin_thr=margin_thr,
        class_overrides=class_overrides,
        never_answer=never_answer,
        classes=classes,
    )
    test_at = None
    if test_probs is not None and test_y is not None:
        test_at = _gate_stats(
            test_probs,
            test_y,
            conf_thr=float(conf_thr),
            margin_thr=margin_thr,
            class_overrides=class_overrides,
            never_answer=never_answer,
            classes=classes,
        )

    reached = bool(chosen.get("reached")) and (
        val_at["accuracy_answered"] == val_at["accuracy_answered"]
        and float(val_at["accuracy_answered"]) >= float(target_acc)
    )

    layout = {
        "answer_if": {
            "max_prob_gte": float(conf_thr),
            "margin_gte": float(margin_thr) if margin_thr is not None else None,
            "class_max_prob_gte": {k: float(v) for k, v in class_overrides.items()},
            "never_answer": list(never_answer),
        },
        "how_to_apply": (
            "1) Run each ensemble member (or the single model) to get class probabilities "
            "(softmax of temperature-scaled logits; ONNX exports already include T). "
            "2) If ensembling, average the probability vectors. "
            "3) Let p1=max prob, p2=second-max, gloss=argmax. "
            "4) If gloss is in never_answer -> abstain. "
            "5) thr = class_max_prob_gte[gloss] if present else max_prob_gte. "
            "6) If p1 < thr -> abstain. "
            "7) If margin_gte is not null and (p1-p2) < margin_gte -> abstain. "
            "8) Else answer with gloss."
        ),
    }

    doc: Dict[str, Any] = {
        "version": 1,
        "target_answered_accuracy": float(target_acc),
        "reached": reached,
        "rule": chosen.get("rule"),
        "confidence_threshold": float(conf_thr),
        "margin_threshold": float(margin_thr) if margin_thr is not None else None,
        "coverage_at_threshold_val": float(val_at["coverage"]),
        "answered_accuracy_val": (
            float(val_at["accuracy_answered"])
            if val_at["accuracy_answered"] == val_at["accuracy_answered"]
            else None
        ),
        "coverage_at_threshold_test": (
            float(test_at["coverage"]) if test_at is not None else None
        ),
        "answered_accuracy_test": (
            float(test_at["accuracy_answered"])
            if test_at is not None
            and test_at["accuracy_answered"] == test_at["accuracy_answered"]
            else None
        ),
        "rules_compared_on_val": {
            "confidence_only": rules["confidence_only"],
            "confidence_and_margin": rules["confidence_and_margin"],
            "selected": chosen.get("rule"),
        },
        "per_class": {
            "class_overrides": class_overrides,
            "never_answer": never_answer,
            "max_never_answer": int(max_never_answer),
            "max_class_overrides": int(max_class_overrides),
            "coverage_lost_on_val": float(coverage_lost),
            "weak_val_precision_before_override": [
                {
                    "gloss": r["gloss"],
                    "precision": r["precision"],
                    "answered_n": r["answered_n"],
                }
                for r in weak[:50]
            ],
        },
        "best_achievable_on_val": None
        if reached
        else {
            "accuracy_answered": chosen.get("accuracy_answered"),
            "coverage": chosen.get("coverage"),
            "confidence_threshold": chosen.get("confidence_threshold"),
            "margin_threshold": chosen.get("margin_threshold"),
            "note": chosen.get("note")
            or "target unanswered on val; reporting best operating point tried",
        },
        "layout": layout,
        "note": (
            "Thresholds and per-class overrides were chosen on VAL only. "
            "Test fields are report-only. If reached=false the target was not "
            "hit on val; best_achievable_on_val is honest and not fabricated."
        ),
    }
    return doc


def _build_report_body(
    *,
    run_dirs: Sequence[Path],
    classes: Sequence[str],
    temperatures: Sequence[float],
    manifest: Path,
    clips: Sequence[dict],
    train_counts: Dict[str, int],
    val_pack: Optional[Dict[str, Any]],
    test_pack: Dict[str, Any],
    target_acc: float,
    member_reports: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    thresholds = [round(x, 2) for x in np.arange(0.10, 0.96, 0.05)]
    if val_pack is not None:
        chosen_target = val_pack["thr_target"]
        chosen_85 = val_pack["thr_85"]
        chosen_95 = val_pack["thr_95"]
        if chosen_target.get("reached") and chosen_target.get("threshold") is not None:
            op_thr = float(chosen_target["threshold"])
        elif chosen_85.get("reached") and chosen_85.get("threshold") is not None:
            op_thr = float(chosen_85["threshold"])
        else:
            op_thr = 0.5
    else:
        chosen_target = {"reached": False, "note": "no val split; cannot select threshold on val"}
        chosen_85 = chosen_target
        chosen_95 = chosen_target
        op_thr = 0.5

    test_at_op = None
    for row in test_pack["curve"]:
        if abs(row["threshold"] - op_thr) < 1e-9:
            test_at_op = row
            break
    if test_at_op is None:
        test_at_op = selective_curve(test_pack["probs"], test_pack["y"], [op_thr])[0]

    per_class = per_class_answered(
        test_pack["probs"], test_pack["y"], test_pack["glosses"], classes, op_thr
    )
    ranked = sorted(
        [r for r in per_class if (r.get("answered_n") or 0) > 0],
        key=lambda r: (
            r["recall"] if r["recall"] is not None else 2.0,
            r["precision"] if r["precision"] is not None else 2.0,
            r["gloss"],
        ),
    )
    weakest_30 = ranked[:30]
    confusions = confusion_pairs(
        test_pack["probs"], test_pack["y"], classes, op_thr, top_k=20
    )

    ensemble = len(run_dirs) > 1
    report: Dict[str, Any] = {
        "version": 1,
        "run_dir": str(run_dirs[0]) if not ensemble else None,
        "run_dirs": [str(p) for p in run_dirs],
        "ensemble": ensemble,
        "ensemble_method": "mean_calibrated_probs" if ensemble else None,
        "temperature_mode": "per_member" if ensemble else "single",
        "temperatures": list(temperatures),
        "temperature": float(temperatures[0]) if temperatures else 1.0,
        "manifest": str(manifest),
        "target_answered_accuracy": float(target_acc),
        "note": (
            "Confidence = max softmax probability after temperature scaling. "
            "For ensembles, each member uses its own saved temperature, then "
            "calibrated probabilities are averaged (simpler than one shared T on "
            "averaged logits). Thresholds that target answered accuracy are chosen "
            "on VAL; test numbers below are reported at that val-chosen operating "
            "threshold. Full coverage (100%) top-1/top-5 are also reported on TEST."
        ),
        "train_source_breakdown": train_source_breakdown(clips),
        "train_counts_num_classes": len(train_counts),
        "test": {
            "num_examples": test_pack["n"],
            "coverage_100": {
                "top1": test_pack["top1"],
                "top5": test_pack["top5"],
                "coverage": 1.0,
            },
            "selective_curve": test_pack["curve"],
            "answered_acc_85_on_test_curve": test_pack["thr_85"],
            "answered_acc_95_on_test_curve": test_pack["thr_95"],
            "val_chosen_operating_threshold": op_thr,
            "test_at_val_chosen_threshold": test_at_op,
            "per_class_answered": per_class,
            "weakest_30_answered": weakest_30,
            "top_confusion_pairs": confusions,
        },
        "val": None
        if val_pack is None
        else {
            "num_examples": val_pack["n"],
            "coverage_100": {
                "top1": val_pack["top1"],
                "top5": val_pack["top5"],
                "coverage": 1.0,
            },
            "selective_curve": val_pack["curve"],
            "threshold_for_target_answered_acc": chosen_target,
            "threshold_for_85_answered_acc": chosen_85,
            "threshold_for_95_answered_acc": chosen_95,
        },
    }
    if member_reports is not None:
        report["members"] = member_reports
    return report


def evaluate_runs(
    run_dirs: Sequence[Path],
    manifest: Path,
    *,
    features_dir: Path = DEFAULT_FEATURES,
    batch_size: int = 128,
    num_workers: int = 0,
    device: Optional[str] = None,
    target_answered_accuracy: float = 0.85,
    eval_members: bool = True,
    tta: int = 0,
    allow_mirror_tta: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (selective_eval report, abstain.json doc)."""
    if not run_dirs:
        raise SystemExit("no run dirs given")
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    loaded = [load_run(Path(d), dev) for d in run_dirs]
    classes0 = loaded[0][2]
    for i, (_m, _s, classes, _p) in enumerate(loaded):
        if list(classes) != list(classes0):
            raise SystemExit(
                f"class list mismatch between {run_dirs[0]} and {run_dirs[i]}"
            )
    classes = classes0
    class_to_idx = {g: i for i, g in enumerate(classes)}
    temperatures = [float(p.get("temperature", 1.0)) for _m, _s, _c, p in loaded]
    feature_set = str(loaded[0][3].get("_feature_set") or "base")

    clips_all = load_manifest(manifest)
    clips = filter_clips_with_features(clips_all, features_dir)
    clips = [c for c in clips if c["gloss"] in class_to_idx]
    by = split_clips(clips)
    train_counts = train_clip_counts(clips)

    loaders = {
        "val": make_loader(
            by.get("val", []),
            class_to_idx,
            batch_size=batch_size,
            num_workers=num_workers,
            feature_set=feature_set,
        ),
        "test": make_loader(
            by.get("test", []),
            class_to_idx,
            batch_size=batch_size,
            num_workers=num_workers,
            feature_set=feature_set,
        ),
    }
    if loaders["test"] is None:
        raise SystemExit("no test clips with features for selective eval")

    thresholds = [round(x, 2) for x in np.arange(0.10, 0.96, 0.05)]
    target_acc = float(target_answered_accuracy)
    tta_n = max(0, int(tta))

    def _ensemble_pack(split: str) -> Optional[Dict[str, Any]]:
        split_clips_list = by.get(split, [])
        if not split_clips_list:
            return None
        member_probs: List[np.ndarray] = []
        y = glosses = sources = None
        if tta_n > 1:
            for model, scaler, _c, _p in loaded:
                probs, y, glosses, sources = collect_probs_tta(
                    model,
                    scaler,
                    split_clips_list,
                    class_to_idx,
                    dev,
                    feature_set=feature_set,
                    tta=tta_n,
                    allow_mirror=allow_mirror_tta,
                    batch_size=batch_size,
                )
                member_probs.append(probs)
        else:
            loader = loaders.get(split)
            if loader is None:
                return None
            for model, scaler, _c, _p in loaded:
                probs, y, glosses, sources = collect_member_probs(
                    model, scaler, loader, dev
                )
                member_probs.append(probs)
        avg = np.mean(np.stack(member_probs, axis=0), axis=0).astype(np.float32)
        return _split_pack_from_probs(avg, y, glosses, sources, thresholds, target_acc)

    val_pack = _ensemble_pack("val")
    test_pack = _ensemble_pack("test")
    assert test_pack is not None

    member_reports: Optional[List[Dict[str, Any]]] = None
    if eval_members and len(run_dirs) > 1:
        member_reports = []
        for run_dir, (model, scaler, _c, payload) in zip(run_dirs, loaded):
            def _member_split(name: str) -> Optional[Dict[str, Any]]:
                loader = loaders.get(name)
                if loader is None:
                    return None
                probs, y, glosses, sources = collect_member_probs(
                    model, scaler, loader, dev
                )
                return _split_pack_from_probs(
                    probs, y, glosses, sources, thresholds, target_acc
                )

            m_val = _member_split("val")
            m_test = _member_split("test")
            assert m_test is not None
            m_report = _build_report_body(
                run_dirs=[Path(run_dir)],
                classes=classes,
                temperatures=[float(payload.get("temperature", 1.0))],
                manifest=manifest,
                clips=clips,
                train_counts=train_counts,
                val_pack=m_val,
                test_pack=m_test,
                target_acc=target_acc,
            )
            # Slim member entries for the ensemble JSON.
            member_reports.append(
                {
                    "run_dir": str(run_dir),
                    "temperature": float(payload.get("temperature", 1.0)),
                    "test": {
                        "coverage_100": m_report["test"]["coverage_100"],
                        "val_chosen_operating_threshold": m_report["test"][
                            "val_chosen_operating_threshold"
                        ],
                        "test_at_val_chosen_threshold": m_report["test"][
                            "test_at_val_chosen_threshold"
                        ],
                    },
                    "val": None
                    if m_report["val"] is None
                    else {
                        "coverage_100": m_report["val"]["coverage_100"],
                        "threshold_for_target_answered_acc": m_report["val"][
                            "threshold_for_target_answered_acc"
                        ],
                    },
                }
            )

    report = _build_report_body(
        run_dirs=[Path(d) for d in run_dirs],
        classes=classes,
        temperatures=temperatures,
        manifest=manifest,
        clips=clips,
        train_counts=train_counts,
        val_pack=val_pack,
        test_pack=test_pack,
        target_acc=target_acc,
        member_reports=member_reports,
    )

    abstain = build_abstain_doc(
        val_probs=val_pack["probs"] if val_pack is not None else test_pack["probs"],
        val_y=val_pack["y"] if val_pack is not None else test_pack["y"],
        test_probs=test_pack["probs"],
        test_y=test_pack["y"],
        classes=classes,
        target_acc=target_acc,
        thresholds=thresholds,
    )
    if val_pack is None:
        abstain["note"] = (
            (abstain.get("note") or "")
            + " WARNING: no val split; gate was derived from test for structure only "
            "and must not be trusted for deployment."
        )
        abstain["reached"] = False

    # Plain vs TTA comparison when TTA requested: also compute non-TTA test top1.
    report["tta"] = {"n": tta_n, "enabled": tta_n > 1}
    if tta_n > 1:
        # Non-TTA baseline on test for the first member / ensemble via loaders.
        plain_probs_list = []
        for model, scaler, _c, _p in loaded:
            p, y_p, g_p, s_p = collect_member_probs(
                model, scaler, loaders["test"], dev
            )
            plain_probs_list.append(p)
        plain = np.mean(np.stack(plain_probs_list, 0), 0).astype(np.float32)
        plain_top1, plain_top5 = _metrics_from_probs(plain, test_pack["y"])
        report["tta"]["plain_test_top1"] = plain_top1
        report["tta"]["plain_test_top5"] = plain_top5
        report["tta"]["tta_test_top1"] = test_pack["top1"]
        report["tta"]["tta_test_top5"] = test_pack["top5"]
        report["tta"]["selective_at_target"] = test_pack["thr_target"]

    conf_thr = abstain.get("confidence_threshold") or 0.5
    margin_thr = abstain.get("margin_threshold")
    report["risky_pairs"] = risky_pair_report(
        test_pack["probs"],
        test_pack["y"],
        classes,
        conf_thr=float(conf_thr),
        margin_thr=float(margin_thr) if margin_thr is not None else None,
    )
    # Extend abstain.json with window-vote friendly defaults (TASK 5b may overwrite).
    abstain.setdefault(
        "window_vote",
        {
            "window_len": 64,
            "hop": 8,
            "k_consecutive": 3,
            "confidence_threshold": float(conf_thr),
            "margin_threshold": float(margin_thr) if margin_thr is not None else 0.1,
            "cooldown_windows": 4,
            "note": "Defaults; refined by sign_to_speech/inference/window_vote.py",
        },
    )

    return report, abstain


def evaluate(
    run_dir: Path,
    manifest: Path,
    *,
    features_dir: Path = DEFAULT_FEATURES,
    batch_size: int = 128,
    num_workers: int = 0,
    device: Optional[str] = None,
    target_answered_accuracy: float = 0.85,
) -> Dict[str, Any]:
    report, _abstain = evaluate_runs(
        [run_dir],
        manifest,
        features_dir=features_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        target_answered_accuracy=target_answered_accuracy,
        eval_members=False,
    )
    return report


def write_md(report: Dict[str, Any], path: Path) -> None:
    t = report["test"]
    lines: List[str] = []
    lines.append("# Selective evaluation (common words)")
    lines.append("")
    lines.append(report["note"])
    lines.append("")
    if report.get("ensemble"):
        lines.append(f"Ensemble runs: `{report['run_dirs']}`")
        lines.append(f"Method: `{report.get('ensemble_method')}`")
    else:
        lines.append(f"Run: `{report.get('run_dir') or (report.get('run_dirs') or [''])[0]}`")
    lines.append(f"Manifest: `{report['manifest']}`")
    lines.append("")
    lines.append("## Test @ coverage 100%")
    lines.append("")
    lines.append(
        f"- top-1: **{t['coverage_100']['top1']:.4f}**  "
        f"top-5: **{t['coverage_100']['top5']:.4f}**  "
        f"(n={t['num_examples']})"
    )
    lines.append("")
    lines.append("## Val-chosen operating point (reported on test)")
    lines.append("")
    op = t["val_chosen_operating_threshold"]
    at = t["test_at_val_chosen_threshold"]
    lines.append(
        f"- threshold (from val): **{op:.2f}**  "
        f"test coverage: **{at['coverage']:.4f}**  "
        f"test answered accuracy: **{at['accuracy_answered']}**  "
        f"(answered={at['answered']})"
    )
    lines.append("")
    v = report.get("val") or {}
    for label, key in (
        ("target", "threshold_for_target_answered_acc"),
        ("85%", "threshold_for_85_answered_acc"),
        ("95%", "threshold_for_95_answered_acc"),
    ):
        row = v.get(key) if v else None
        if not row:
            lines.append(f"- val threshold for {label} answered acc: (no val)")
            continue
        if row.get("reached"):
            lines.append(
                f"- val first reaches {label} answered acc at thr={row['threshold']:.2f} "
                f"(val coverage={row['coverage']:.4f})"
            )
        else:
            lines.append(
                f"- val never reaches {label} answered accuracy"
                + (f" ({row.get('note')})" if row.get("note") else "")
            )
    lines.append("")
    if report.get("members"):
        lines.append("## Member models (alone)")
        lines.append("")
        lines.append("| run | test top1 | val-chosen thr | test coverage | test answered acc |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for m in report["members"]:
            at_m = m["test"]["test_at_val_chosen_threshold"]
            lines.append(
                f"| `{m['run_dir']}` | {m['test']['coverage_100']['top1']:.4f} | "
                f"{m['test']['val_chosen_operating_threshold']:.2f} | "
                f"{at_m['coverage']:.4f} | {at_m['accuracy_answered']} |"
            )
        lines.append("")
    lines.append("## Test selective curve (for reference; do not tune on this)")
    lines.append("")
    for target, key in (("85%", "answered_acc_85_on_test_curve"), ("95%", "answered_acc_95_on_test_curve")):
        row = t[key]
        if row.get("reached"):
            lines.append(
                f"- test curve first hits {target} at thr={row['threshold']:.2f} "
                f"(coverage={row['coverage']:.4f}) -- informational only"
            )
        else:
            lines.append(f"- test curve never reaches {target} answered accuracy")
    lines.append("")
    lines.append("## Train source breakdown")
    lines.append("")
    for src, n in sorted(report["train_source_breakdown"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- {src}: {n}")
    lines.append("")
    lines.append("## Weakest 30 classes (answered recall)")
    lines.append("")
    lines.append("| gloss | precision | recall | answered_n |")
    lines.append("| --- | ---: | ---: | ---: |")
    for r in t["weakest_30_answered"]:
        p = "-" if r["precision"] is None else f"{r['precision']:.3f}"
        rc = "-" if r["recall"] is None else f"{r['recall']:.3f}"
        lines.append(f"| {r['gloss']} | {p} | {rc} | {r['answered_n']} |")
    lines.append("")
    lines.append("## Top confusion pairs (answered)")
    lines.append("")
    lines.append("| true | pred | n |")
    lines.append("| --- | --- | ---: |")
    for r in t["top_confusion_pairs"]:
        lines.append(f"| {r['true']} | {r['pred']} | {r['n']} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=None,
        help="One or more run dirs; when >1, evaluate the probability ensemble.",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json",
    )
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument(
        "--target-answered-accuracy",
        type=float,
        default=0.85,
        help="Val target for abstain gate / operating threshold (default 0.85).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Default: <run-dir>/selective_eval.json (or first run dir).",
    )
    ap.add_argument(
        "--skip-members",
        action="store_true",
        help="When using --runs, skip per-member comparison blocks.",
    )
    ap.add_argument(
        "--tta",
        type=int,
        default=0,
        help="Average calibrated probs over N cheap TTA variants (0/1 = off).",
    )
    ap.add_argument(
        "--tta-mirror",
        action="store_true",
        help="Allow mirror TTA (only when hand_swap-style training was used).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.runs:
        run_dirs = [Path(p) for p in args.runs]
    elif args.run_dir is not None:
        run_dirs = [Path(args.run_dir)]
    else:
        ap.error("one of --run-dir or --runs is required")

    report, abstain = evaluate_runs(
        run_dirs,
        args.manifest,
        features_dir=args.features_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        target_answered_accuracy=args.target_answered_accuracy,
        eval_members=(len(run_dirs) > 1) and (not args.skip_members),
        tta=int(args.tta),
        allow_mirror_tta=bool(args.tta_mirror),
    )

    if args.out_json is not None:
        out_json = args.out_json
    elif len(run_dirs) == 1:
        out_json = run_dirs[0] / "selective_eval.json"
    else:
        out_json = run_dirs[0].parent / "selective_eval_ensemble.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md = out_json.with_suffix(".md")
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_md(report, out_md)

    abstain_path = out_json.parent / "abstain.json"
    abstain_path.write_text(json.dumps(abstain, indent=2) + "\n", encoding="utf-8")

    t = report["test"]
    print(
        f"test top1={t['coverage_100']['top1']:.4f} top5={t['coverage_100']['top5']:.4f} "
        f"n={t['num_examples']}"
        + (" (ensemble)" if report.get("ensemble") else "")
    )
    at = t["test_at_val_chosen_threshold"]
    print(
        f"val-chosen thr={t['val_chosen_operating_threshold']:.2f} "
        f"test coverage={at['coverage']:.4f} answered_acc={at['accuracy_answered']}"
    )
    print(
        f"abstain reached={abstain.get('reached')} "
        f"rule={abstain.get('rule')} conf_thr={abstain.get('confidence_threshold')} "
        f"margin_thr={abstain.get('margin_threshold')}"
    )
    v = report.get("val") or {}
    for label, key in (("85%", "threshold_for_85_answered_acc"), ("95%", "threshold_for_95_answered_acc")):
        row = v.get(key) if v else None
        if row and row.get("reached"):
            print(f"val reaches {label} at thr={row['threshold']:.2f} coverage={row['coverage']:.4f}")
        else:
            print(f"val never reaches {label} answered accuracy")
    print("wrote", out_json)
    print("wrote", out_md)
    print("wrote", abstain_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
