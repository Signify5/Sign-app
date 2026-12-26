"""Eval-only selective-classification study on SAVED probabilities.

Compares gates on VAL (tune), reports on TEST. Never tunes on test.

  venv/Scripts/python.exe -m sign_to_speech.train.gate_eval ^
    --runs sign_to_speech/train/runs/h741_s42 ^
           sign_to_speech/train/runs/h741_s43 ^
           sign_to_speech/train/runs/h741_s44 ^
    --manifest sign_to_speech/dataset/common741/lexical_741_holdout.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    filter_clips_with_features,
    load_manifest,
    split_clips,
)
from sign_to_speech.train.eval_selective import (  # noqa: E402
    collect_member_probs,
    collect_probs_tta,
    load_run,
    make_loader,
)
from sign_to_speech.train.features_vel2 import install_patches as install_vel2_patches  # noqa: E402

TARGET_ACC = 0.85


# ---------------------------------------------------------------------------
# Prob cache
# ---------------------------------------------------------------------------


def _cache_path(out_dir: Path) -> Path:
    return out_dir / "gate_eval_probs.npz"


def _source_group(clip_id: str, source: str) -> str:
    if str(clip_id).startswith("aslc-") or str(source).startswith("asl_citizen"):
        return "asl_citizen"
    return "original"


def collect_split_probs(
    run_dirs: Sequence[Path],
    clips: Sequence[dict],
    classes: Sequence[str],
    *,
    device: torch.device,
    feature_set: str,
    batch_size: int,
    tta: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], List[str], List[Optional[str]]]:
    """Return member_probs (M,N,C), mean_probs (N,C), y, glosses, sources, clip_ids, signer_ids."""
    class_to_idx = {g: i for i, g in enumerate(classes)}
    clips = [c for c in clips if c["gloss"] in class_to_idx]
    if not clips:
        z = np.zeros((0, len(classes)), np.float32)
        return (
            np.zeros((len(run_dirs), 0, len(classes)), np.float32),
            z,
            np.zeros((0,), np.int64),
            [],
            [],
            [],
            [],
        )

    loaded = [load_run(Path(d), device) for d in run_dirs]
    member: List[np.ndarray] = []
    y = glosses = sources = None
    if tta and int(tta) > 1:
        for model, scaler, _c, _p in loaded:
            probs, y, glosses, sources = collect_probs_tta(
                model,
                scaler,
                clips,
                class_to_idx,
                device,
                feature_set=feature_set,
                tta=int(tta),
                batch_size=batch_size,
            )
            member.append(probs)
    else:
        loader = make_loader(
            clips, class_to_idx, batch_size=batch_size, num_workers=0, feature_set=feature_set
        )
        for model, scaler, _c, _p in loaded:
            probs, y, glosses, sources = collect_member_probs(model, scaler, loader, device)
            member.append(probs)

    member_arr = np.stack(member, axis=0).astype(np.float32)
    mean = member_arr.mean(axis=0).astype(np.float32)
    clip_ids = [str(c["clip_id"]) for c in clips]
    signer_ids = [c.get("signer_id") for c in clips]
    # Align lengths if loader dropped any.
    if len(glosses) != len(clip_ids):
        # rebuild meta from y order via glosses/sources only
        clip_ids = [f"idx-{i}" for i in range(len(glosses))]
        signer_ids = [None] * len(glosses)
    return member_arr, mean, np.asarray(y, np.int64), list(glosses), list(sources), clip_ids, signer_ids


def load_or_build_cache(
    out_dir: Path,
    run_dirs: Sequence[Path],
    manifest: Path,
    features_dir: Path,
    *,
    device: torch.device,
    batch_size: int,
    tta: int,
    force: bool = False,
) -> Dict[str, Any]:
    cache_p = _cache_path(out_dir)
    if cache_p.is_file() and not force:
        data = np.load(cache_p, allow_pickle=True)
        meta = json.loads(str(data["meta_json"]))
        return {
            "val_member": data["val_member"],
            "val_mean": data["val_mean"],
            "val_y": data["val_y"],
            "val_glosses": list(data["val_glosses"]),
            "val_sources": list(data["val_sources"]),
            "val_clip_ids": list(data["val_clip_ids"]),
            "val_signers": list(data["val_signers"]),
            "test_member": data["test_member"],
            "test_mean": data["test_mean"],
            "test_y": data["test_y"],
            "test_glosses": list(data["test_glosses"]),
            "test_sources": list(data["test_sources"]),
            "test_clip_ids": list(data["test_clip_ids"]),
            "test_signers": list(data["test_signers"]),
            "classes": list(data["classes"]),
            "meta": meta,
        }

    install_vel2_patches()
    loaded0 = load_run(Path(run_dirs[0]), device)
    classes = loaded0[2]
    feature_set = str(loaded0[3].get("_feature_set") or "base")
    clips = filter_clips_with_features(load_manifest(manifest), features_dir)
    clips = [c for c in clips if c["gloss"] in set(classes)]
    by = split_clips(clips)

    def _pack(split: str):
        return collect_split_probs(
            run_dirs,
            by.get(split, []),
            classes,
            device=device,
            feature_set=feature_set,
            batch_size=batch_size,
            tta=tta,
        )

    vm, vmean, vy, vg, vs, vc, vsi = _pack("val")
    tm, tmean, ty, tg, ts, tc, tsi = _pack("test")
    meta = {
        "runs": [str(p) for p in run_dirs],
        "manifest": str(manifest),
        "feature_set": feature_set,
        "tta": int(tta),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_p,
        val_member=vm,
        val_mean=vmean,
        val_y=vy,
        val_glosses=np.asarray(vg, dtype=object),
        val_sources=np.asarray(vs, dtype=object),
        val_clip_ids=np.asarray(vc, dtype=object),
        val_signers=np.asarray(vsi, dtype=object),
        test_member=tm,
        test_mean=tmean,
        test_y=ty,
        test_glosses=np.asarray(tg, dtype=object),
        test_sources=np.asarray(ts, dtype=object),
        test_clip_ids=np.asarray(tc, dtype=object),
        test_signers=np.asarray(tsi, dtype=object),
        classes=np.asarray(list(classes), dtype=object),
        meta_json=np.asarray(json.dumps(meta)),
    )
    return {
        "val_member": vm,
        "val_mean": vmean,
        "val_y": vy,
        "val_glosses": vg,
        "val_sources": vs,
        "val_clip_ids": vc,
        "val_signers": vsi,
        "test_member": tm,
        "test_mean": tmean,
        "test_y": ty,
        "test_glosses": tg,
        "test_sources": ts,
        "test_clip_ids": tc,
        "test_signers": tsi,
        "classes": list(classes),
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Gate masks
# ---------------------------------------------------------------------------


def _margin(probs: np.ndarray) -> np.ndarray:
    part = np.partition(probs, -2, axis=1)
    return probs.max(axis=1) - part[:, -2]


def _entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def ensemble_agree(member_probs: np.ndarray) -> np.ndarray:
    """True where all members share the same argmax. member_probs (M,N,C)."""
    if member_probs.ndim != 3 or member_probs.shape[0] == 0:
        return np.ones((member_probs.shape[1],), dtype=bool)
    preds = member_probs.argmax(axis=-1)  # (M, N)
    return (preds == preds[0:1]).all(axis=0)


def gate_mask(
    probs: np.ndarray,
    *,
    kind: str,
    threshold: float,
    member_probs: Optional[np.ndarray] = None,
    per_class_thr: Optional[np.ndarray] = None,
) -> np.ndarray:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    if kind == "maxprob":
        return conf >= float(threshold)
    if kind == "margin":
        return _margin(probs) >= float(threshold)
    if kind == "entropy":
        # Lower entropy = more confident; answer when entropy <= threshold.
        return _entropy(probs) <= float(threshold)
    if kind == "disagree":
        agree = (
            ensemble_agree(member_probs)
            if member_probs is not None
            else np.ones(len(probs), dtype=bool)
        )
        return agree & (conf >= float(threshold))
    if kind == "per_class":
        assert per_class_thr is not None
        thr = per_class_thr[pred]
        return conf >= thr
    raise ValueError(f"unknown gate kind {kind!r}")


def answered_stats(
    probs: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, Any]:
    n = int(len(y))
    answered = int(mask.sum())
    if answered == 0:
        return {
            "coverage": 0.0,
            "answered": 0,
            "accuracy_answered": float("nan"),
            "top1": float((probs.argmax(1) == y).mean()) if n else float("nan"),
        }
    pred = probs.argmax(axis=1)
    acc = float((pred[mask] == y[mask]).mean())
    return {
        "coverage": answered / max(n, 1),
        "answered": answered,
        "accuracy_answered": acc,
        "top1": float((pred == y).mean()) if n else float("nan"),
    }


def pick_threshold_for_target(
    scores: np.ndarray,
    correct: np.ndarray,
    *,
    target_acc: float = TARGET_ACC,
    higher_is_more_confident: bool = True,
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Sweep thresholds on a 1-D confidence score; pick first that hits target."""
    if grid is None:
        if higher_is_more_confident:
            grid = np.unique(np.round(np.linspace(0.05, 0.99, 95), 4))
        else:
            grid = np.unique(np.round(np.linspace(0.01, 4.0, 80), 4))
    best = None
    chosen = None
    for thr in grid:
        mask = scores >= thr if higher_is_more_confident else scores <= thr
        st = {
            "threshold": float(thr),
            "coverage": float(mask.mean()) if len(mask) else 0.0,
            "answered": int(mask.sum()),
            "accuracy_answered": (
                float(correct[mask].mean()) if mask.any() else float("nan")
            ),
        }
        ok = (
            st["answered"] > 0
            and st["accuracy_answered"] == st["accuracy_answered"]
            and st["accuracy_answered"] >= target_acc
        )
        if ok and chosen is None:
            chosen = st
        if best is None or (
            st["answered"] > 0
            and (
                best["accuracy_answered"] != best["accuracy_answered"]
                or st["accuracy_answered"] > best["accuracy_answered"]
                or (
                    abs(st["accuracy_answered"] - best["accuracy_answered"]) < 1e-12
                    and st["coverage"] > best["coverage"]
                )
            )
        ):
            best = st
    if chosen is not None:
        chosen = dict(chosen)
        chosen["reached"] = True
        return float(chosen["threshold"]), chosen
    best = dict(best or {"threshold": None, "coverage": 0, "answered": 0, "accuracy_answered": float("nan")})
    best["reached"] = False
    return float(best["threshold"]) if best["threshold"] is not None else 0.5, best


def fit_per_class_thresholds(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    global_thr: float,
    target_acc: float = TARGET_ACC,
    k_shrink: float = 10.0,
    min_count: int = 5,
    hard_only: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Per-predicted-class conf thresholds shrunk toward global.

    shrink weight = n/(n+k). Classes with n < min_count (or not in hard_only)
    use the global value.
    """
    n_classes = probs.shape[1]
    thr = np.full(n_classes, float(global_thr), dtype=np.float64)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y
    hard_set = set(int(x) for x in hard_only) if hard_only is not None else None
    for c in range(n_classes):
        if hard_set is not None and c not in hard_set:
            continue
        idx = np.flatnonzero(pred == c)
        n = int(idx.size)
        if n < int(min_count):
            continue
        # Pick class-specific thr on those predicted-as-c clips.
        local_thr, _ = pick_threshold_for_target(
            conf[idx], correct[idx], target_acc=target_acc
        )
        w = n / (n + float(k_shrink))
        thr[c] = w * float(local_thr) + (1.0 - w) * float(global_thr)
    return thr.astype(np.float64)


# ---------------------------------------------------------------------------
# Bootstrap / Wilson
# ---------------------------------------------------------------------------


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2 * n)
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return ((centre - half) / denom, (centre + half) / denom)


def signer_clusters(
    signers: Sequence[Any],
    sources: Sequence[str],
    clip_ids: Sequence[str],
) -> np.ndarray:
    keys = []
    for sid, src, cid in zip(signers, sources, clip_ids):
        if sid is not None and str(sid) not in ("", "None", "null"):
            keys.append(f"signer:{sid}")
        else:
            keys.append(f"src:{src}")
    uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.asarray([uniq[k] for k in keys], dtype=np.int64)


def clustered_bootstrap(
    probs: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    tops, covs, accs = [], [], []
    pred = probs.argmax(axis=1)
    for _ in range(int(n_boot)):
        # Resample clusters with replacement.
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(clusters == c) for c in chosen])
        if idx.size == 0:
            continue
        tops.append(float((pred[idx] == y[idx]).mean()))
        m = mask[idx]
        covs.append(float(m.mean()))
        if m.any():
            accs.append(float((pred[idx][m] == y[idx][m]).mean()))
        else:
            accs.append(float("nan"))
    def _ci(arr):
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
        return {
            "mean": float(a.mean()),
            "lo": float(np.percentile(a, 2.5)),
            "hi": float(np.percentile(a, 97.5)),
        }

    return {
        "top1": _ci(tops),
        "coverage": _ci(covs),
        "accuracy_answered": _ci(accs),
        "n_boot": int(n_boot),
    }


def per_word_wilson(
    probs: np.ndarray,
    y: np.ndarray,
    glosses: Sequence[str],
    classes: Sequence[str],
    mask: np.ndarray,
    *,
    min_clips: int = 3,
) -> Dict[str, Any]:
    pred = probs.argmax(axis=1)
    by: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(glosses):
        by[g].append(i)
    rows = []
    macros = []
    for g, idxs in sorted(by.items()):
        if len(idxs) < min_clips:
            continue
        ii = np.asarray(idxs)
        n = len(ii)
        k = int((pred[ii] == y[ii]).sum())
        lo, hi = wilson_interval(k, n)
        m = mask[ii]
        ans_n = int(m.sum())
        ans_k = int((pred[ii][m] == y[ii][m]).sum()) if ans_n else 0
        row = {
            "gloss": g,
            "n": n,
            "top1": k / n,
            "wilson_lo": lo,
            "wilson_hi": hi,
            "answered_n": ans_n,
            "answered_acc": (ans_k / ans_n) if ans_n else float("nan"),
        }
        rows.append(row)
        macros.append(row["top1"])
    return {
        "min_clips": min_clips,
        "n_words": len(rows),
        "macro_top1": float(np.mean(macros)) if macros else float("nan"),
        "words": rows,
    }


def by_source_group(
    probs: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    clip_ids: Sequence[str],
    sources: Sequence[str],
) -> Dict[str, Any]:
    out = {}
    groups = np.asarray(
        [_source_group(cid, src) for cid, src in zip(clip_ids, sources)]
    )
    for g in sorted(set(groups.tolist())):
        idx = groups == g
        out[g] = answered_stats(probs[idx], y[idx], mask[idx])
        out[g]["n"] = int(idx.sum())
    return out


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------


def run_gate_study(
    cache: Dict[str, Any],
    *,
    target_acc: float = TARGET_ACC,
    k_shrink: float = 10.0,
    min_count: int = 5,
    hard_list: Optional[Sequence[str]] = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    classes = list(cache["classes"])
    class_to_idx = {g: i for i, g in enumerate(classes)}

    def _eval_gate(name: str, kind: str, thr, per_class=None, use_member=False):
        def _one(split: str):
            probs = cache[f"{split}_mean"]
            y = cache[f"{split}_y"]
            member = cache[f"{split}_member"] if use_member else None
            mask = gate_mask(
                probs,
                kind=kind,
                threshold=float(thr) if not isinstance(thr, np.ndarray) else 0.0,
                member_probs=member,
                per_class_thr=per_class,
            )
            if kind == "per_class":
                # threshold unused; per_class_thr drives mask
                pass
            st = answered_stats(probs, y, mask)
            st["by_source_group"] = by_source_group(
                probs,
                y,
                mask,
                cache[f"{split}_clip_ids"],
                cache[f"{split}_sources"],
            )
            return st, mask

        val_st, _ = _one("val")
        test_st, test_mask = _one("test")
        clusters = signer_clusters(
            cache["test_signers"], cache["test_sources"], cache["test_clip_ids"]
        )
        boot = clustered_bootstrap(
            cache["test_mean"],
            cache["test_y"],
            test_mask,
            clusters,
            n_boot=n_boot,
            seed=seed,
        )
        words = per_word_wilson(
            cache["test_mean"],
            cache["test_y"],
            cache["test_glosses"],
            classes,
            test_mask,
        )
        return {
            "name": name,
            "kind": kind,
            "threshold": (
                thr.tolist()
                if isinstance(thr, np.ndarray)
                else (float(thr) if thr is not None else None)
            ),
            "val": val_st,
            "test": test_st,
            "test_bootstrap": boot,
            "per_word": {
                "macro_top1": words["macro_top1"],
                "n_words": words["n_words"],
                "min_clips": words["min_clips"],
            },
        }

    results = []
    # (a) global max-prob
    conf = cache["val_mean"].max(axis=1)
    correct = cache["val_mean"].argmax(1) == cache["val_y"]
    thr_a, pick_a = pick_threshold_for_target(conf, correct, target_acc=target_acc)
    results.append(_eval_gate("global_maxprob", "maxprob", thr_a))

    # (b) margin
    mar = _margin(cache["val_mean"])
    thr_b, pick_b = pick_threshold_for_target(mar, correct, target_acc=target_acc)
    results.append(_eval_gate("margin", "margin", thr_b))

    # (c) ensemble disagreement + threshold
    agree = ensemble_agree(cache["val_member"])
    # Among agreeing clips, sweep conf.
    scores = np.where(agree, conf, -1.0)
    thr_c, pick_c = pick_threshold_for_target(scores, correct, target_acc=target_acc)
    results.append(
        _eval_gate("ensemble_agree_maxprob", "disagree", thr_c, use_member=True)
    )

    # (d) mean entropy (lower better)
    ent = _entropy(cache["val_mean"])
    thr_d, pick_d = pick_threshold_for_target(
        ent, correct, target_acc=target_acc, higher_is_more_confident=False
    )
    results.append(_eval_gate("mean_entropy", "entropy", thr_d))

    # (e) per-class shrunk
    per_thr = fit_per_class_thresholds(
        cache["val_mean"],
        cache["val_y"],
        global_thr=thr_a,
        target_acc=target_acc,
        k_shrink=k_shrink,
        min_count=min_count,
    )
    results.append(_eval_gate("per_class_shrunk", "per_class", per_thr, per_class=per_thr))

    # (f) per-class only for hard list
    hard_idx = None
    if hard_list:
        hard_idx = [class_to_idx[g] for g in hard_list if g in class_to_idx]
    per_thr_hard = fit_per_class_thresholds(
        cache["val_mean"],
        cache["val_y"],
        global_thr=thr_a,
        target_acc=target_acc,
        k_shrink=k_shrink,
        min_count=min_count,
        hard_only=hard_idx if hard_idx else [],
    )
    results.append(
        _eval_gate(
            "per_class_hard_list",
            "per_class",
            per_thr_hard,
            per_class=per_thr_hard,
        )
    )

    # thresholds.json in abstain spirit
    overrides = {
        classes[i]: float(per_thr[i])
        for i in range(len(classes))
        if abs(float(per_thr[i]) - float(thr_a)) > 1e-6
    }
    thresholds_doc = {
        "version": 1,
        "target_answered_accuracy": float(target_acc),
        "confidence_threshold": float(thr_a),
        "margin_threshold": float(thr_b),
        "entropy_threshold": float(thr_d),
        "ensemble_disagreement": True,
        "ensemble_agree_confidence_threshold": float(thr_c),
        "per_class_overrides": overrides,
        "shrink_k": float(k_shrink),
        "min_count": int(min_count),
        "note": (
            "Val-tuned gates from gate_eval.py. Compatible in spirit with "
            "abstain.json; review before shipping."
        ),
        "val_picks": {
            "maxprob": pick_a,
            "margin": pick_b,
            "disagree": pick_c,
            "entropy": pick_d,
        },
    }

    report = {
        "version": 1,
        "target_answered_accuracy": float(target_acc),
        "meta": cache.get("meta"),
        "gates": results,
    }
    return report, thresholds_doc


def write_md(report: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Gate eval",
        "",
        f"Target answered accuracy (VAL): {report['target_answered_accuracy']}",
        "",
        "| gate | val cov | val ans_acc | test cov | test ans_acc | test top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in report["gates"]:
        v, t = g["val"], g["test"]
        lines.append(
            f"| {g['name']} | {v['coverage']:.4f} | {v['accuracy_answered']} | "
            f"{t['coverage']:.4f} | {t['accuracy_answered']} | {t['top1']:.4f} |"
        )
    lines.extend(["", "## Test bootstrap 95% CI (signer-clustered)", ""])
    for g in report["gates"]:
        b = g["test_bootstrap"]
        lines.append(f"### {g['name']}")
        for key in ("top1", "coverage", "accuracy_answered"):
            ci = b[key]
            lines.append(
                f"- {key}: mean={ci['mean']:.4f} lo={ci['lo']:.4f} hi={ci['hi']:.4f}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "sign_to_speech" / "dataset" / "common741" / "lexical_741_holdout.json",
    )
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--extra-manifest", type=Path, nargs="*", default=None)
    ap.add_argument("--extra-features-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--target-answered-accuracy", type=float, default=TARGET_ACC)
    ap.add_argument("--shrink-k", type=float, default=10.0)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument(
        "--hard-list",
        type=Path,
        default=None,
        help="JSON list of glosses or {glosses:[...]} for per-class-hard gate.",
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-recompute", action="store_true")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <first_run_parent>/gate_eval or first run dir.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    run_dirs = [Path(p) for p in args.runs]
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = (
            run_dirs[0].parent / "gate_eval"
            if len(run_dirs) > 1
            else run_dirs[0] / "gate_eval"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    # extra-manifest accepted for CLI parity; selective eval uses holdout
    # val/test from the main manifest only (extras are train-only).
    if args.extra_manifest:
        print(
            "note: --extra-manifest ignored for gate_eval (val/test come from "
            "--manifest only)",
            flush=True,
        )

    cache = load_or_build_cache(
        out_dir,
        run_dirs,
        args.manifest,
        args.features_dir,
        device=device,
        batch_size=args.batch_size,
        tta=int(args.tta),
        force=bool(args.force_recompute),
    )

    hard_list = None
    if args.hard_list is not None and Path(args.hard_list).is_file():
        doc = json.loads(Path(args.hard_list).read_text(encoding="utf-8"))
        if isinstance(doc, list):
            hard_list = [str(x) for x in doc]
        else:
            hard_list = [str(x) for x in doc.get("glosses", doc.get("hard", []))]

    report, thr_doc = run_gate_study(
        cache,
        target_acc=float(args.target_answered_accuracy),
        k_shrink=float(args.shrink_k),
        min_count=int(args.min_count),
        hard_list=hard_list,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )

    (out_dir / "gate_eval.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_md(report, out_dir / "gate_eval.md")
    (out_dir / "thresholds.json").write_text(
        json.dumps(thr_doc, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'gate_eval.json'}")
    print(f"wrote {out_dir / 'gate_eval.md'}")
    print(f"wrote {out_dir / 'thresholds.json'}")
    for g in report["gates"]:
        print(
            f"  {g['name']}: test_cov={g['test']['coverage']:.4f} "
            f"ans_acc={g['test']['accuracy_answered']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
