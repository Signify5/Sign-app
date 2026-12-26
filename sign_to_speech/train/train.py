"""Train lexical landmark-sequence classifier (Section 4 / 4b / 4d).

Example smoke test (do not run full training from the agent prompt):

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --limit 200 --epochs 2 --out-dir sign_to_speech/train/runs/smoke

Section 4d generalization smoke:

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --limit 200 --epochs 2 --source-balance --dann --dann-weight 0.1 ^
    --out-dir sign_to_speech/train/runs/smoke_4d

Stronger aug + synth (Section 4b smoke):

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --limit 200 --epochs 2 --aug-strong ^
    --synth-manifest sign_to_speech/synth/synth_manifest.json --synth-weight 0.5 ^
    --out-dir sign_to_speech/train/runs/smoke_4b

Aug level 2 + synth v2 smoke:

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --limit 200 --epochs 2 --aug-level 2 ^
    --synth-manifest sign_to_speech/synth/synth_manifest_v2.json --synth-weight 0.5 ^
    --out-dir sign_to_speech/train/runs/smoke_synth_v2

Full run (owner):

  venv/Scripts/python.exe -m sign_to_speech.train.train ^
    --epochs 40 --two-stage --aug-strong --source-balance --dann ^
    --synth-manifest sign_to_speech/synth/synth_manifest.json --synth-weight 0.5 ^
    --extra-manifest sign_to_speech/landmarks/degraded/degraded_manifest.json ^
    --out-dir sign_to_speech/train/runs/B
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.normalize import FEAT_DIM, NORM_VERSION, SEQ_LEN  # noqa: E402
from sign_to_speech.train.augment import (  # noqa: E402
    AUG_EXTRA_CHOICES,
    cutmix_time_batch,
    mixup_batch,
)
from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    DEFAULT_MANIFEST,
    DEFAULT_SOURCE_MAX_SHARE,
    LandmarkDataset,
    apply_drop_list,
    build_class_index,
    build_source_index,
    class_balanced_sampler,
    classes_with_min_train,
    filter_clips_with_features,
    limit_clips,
    load_drop_list,
    load_manifest,
    merge_extra_train_only,
    merge_synth_train_only,
    split_clips,
    train_clip_counts,
)
from sign_to_speech.train.export_onnx import (  # noqa: E402
    benchmark_onnx_cpu,
    export_onnx,
    write_model_card,
)
from sign_to_speech.train.features_extra import FEATURE_SETS, feat_dim_for  # noqa: E402
from sign_to_speech.train.metrics import (  # noqa: E402
    collect_logits,
    fit_temperature,
    metrics_report,
    per_class_doc,
)
from sign_to_speech.train.model import (  # noqa: E402
    ARCH_CHOICES,
    PhonologicalHeads,
    SourceClassifier,
    TemperatureScaler,
    build_model,
    count_parameters,
)

DEFAULT_PHON = ROOT / "sign_to_speech" / "dataset" / "phon_labels.json"
DEFAULT_DEGRADED = (
    ROOT / "sign_to_speech" / "landmarks" / "degraded" / "degraded_manifest.json"
)

DEFAULT_OUT = Path(__file__).resolve().parent / "runs" / "default"


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    logger = logging.getLogger("sign_to_speech.train")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _collate(batch):
    xs, ys, glosses, sources = zip(*batch)
    return (
        torch.stack(xs, 0),
        torch.tensor(ys, dtype=torch.long),
        list(glosses),
        list(sources),
    )


def make_loaders(
    clips: Sequence[dict],
    class_to_idx: Dict[str, int],
    *,
    batch_size: int,
    seed: int,
    allowed_classes: Optional[Sequence[str]] = None,
    num_workers: int = 0,
    aug_strong: bool = False,
    aug_level: int = 0,
    aug_extra: Optional[Sequence[str]] = None,
    feature_set: str = "base",
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    samples_per_epoch: Optional[int] = None,
) -> Dict[str, DataLoader]:
    by = split_clips(clips)
    level = int(aug_level) if aug_level else (1 if aug_strong else 0)
    train_ds = LandmarkDataset(
        by.get("train", []),
        class_to_idx,
        augment=True,
        aug_level=level,
        aug_extra=aug_extra,
        feature_set=feature_set,
        seed=seed,
        allowed_classes=allowed_classes,
    )
    val_ds = LandmarkDataset(
        by.get("val", []),
        class_to_idx,
        augment=False,
        feature_set=feature_set,
        seed=seed,
        allowed_classes=allowed_classes,
    )
    test_ds = LandmarkDataset(
        by.get("test", []),
        class_to_idx,
        augment=False,
        feature_set=feature_set,
        seed=seed,
        allowed_classes=None,
    )
    loaders: Dict[str, DataLoader] = {}
    if len(train_ds):
        sampler = class_balanced_sampler(
            train_ds,
            seed=seed,
            synth_weight=synth_weight,
            degraded_weight=degraded_weight,
            source_balance=source_balance,
            source_max_share=source_max_share,
            num_samples=samples_per_epoch,
        )
        loaders["train"] = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=_collate,
        )
    if len(val_ds):
        loaders["val"] = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate
        )
    if len(test_ds):
        loaders["test"] = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate
        )
    return loaders


def _dann_lambda(epoch: int, epochs: int) -> float:
    """Ramp GRL lambda from 0 -> 1 over training (Ganin schedule, simplified)."""
    if epochs <= 1:
        return 1.0
    p = float(epoch - 1) / float(max(epochs - 1, 1))
    return float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)


def _phon_targets(
    glosses: Sequence[str],
    phon_labels: Dict[str, Dict[str, int]],
    attrs: Sequence[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for a in attrs:
        ids = [int(phon_labels.get(g, {}).get(a, -1)) for g in glosses]
        out[a] = torch.tensor(ids, dtype=torch.long, device=device)
    return out


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    *,
    label_smoothing: float,
    log: logging.Logger,
    tag: str,
    source_head: Optional[SourceClassifier] = None,
    source_to_idx: Optional[Dict[str, int]] = None,
    dann_weight: float = 0.0,
    dann_lambda: float = 0.0,
    aug_level: int = 0,
    mixup_alpha: float = 0.0,
    cutmix_prob: float = 0.0,
    mixup_rng: Optional[np.random.Generator] = None,
    phon_heads: Optional[PhonologicalHeads] = None,
    phon_labels: Optional[Dict[str, Dict[str, int]]] = None,
    phon_weight: float = 0.0,
) -> float:
    train = optimizer is not None
    model.train(train)
    if source_head is not None:
        source_head.train(train)
    if phon_heads is not None:
        phon_heads.train(train)
    total_loss = 0.0
    n = 0
    correct = 0
    phon_correct: Dict[str, int] = {}
    phon_total: Dict[str, int] = {}
    rng = mixup_rng if mixup_rng is not None else np.random.default_rng(0)
    for x, y, glosses, sources in loader:
        y_primary = y
        soft_yb = None
        lam = 1.0
        if train and aug_level >= 2 and x.size(0) >= 2 and mixup_alpha > 0:
            x_np = x.numpy()
            y_np = y.numpy()
            if rng.random() < float(cutmix_prob):
                x_np, ya, yb, lam = cutmix_time_batch(x_np, y_np, rng, alpha=mixup_alpha)
            else:
                x_np, ya, yb, lam = mixup_batch(x_np, y_np, rng, alpha=mixup_alpha)
            x = torch.from_numpy(x_np)
            y_primary = torch.from_numpy(ya.astype(np.int64))
            soft_yb = torch.from_numpy(yb.astype(np.int64))
        x = x.to(device)
        y_primary = y_primary.to(device)
        logits, emb = model(x)
        if soft_yb is not None and lam < 1.0:
            soft_yb = soft_yb.to(device)
            # Soft labels: lam * CE(y_a) + (1-lam) * CE(y_b); no label_smoothing on mix.
            loss = lam * F.cross_entropy(logits, y_primary) + (1.0 - lam) * F.cross_entropy(
                logits, soft_yb
            )
        else:
            loss = F.cross_entropy(logits, y_primary, label_smoothing=label_smoothing)
        if (
            train
            and source_head is not None
            and source_to_idx is not None
            and dann_weight > 0
        ):
            src_ids = torch.tensor(
                [source_to_idx.get(s, 0) for s in sources],
                dtype=torch.long,
                device=device,
            )
            src_logits = source_head(emb, lambd=dann_lambda)
            loss = loss + float(dann_weight) * F.cross_entropy(src_logits, src_ids)
        if phon_heads is not None and phon_labels is not None and float(phon_weight) > 0:
            targets = _phon_targets(glosses, phon_labels, phon_heads.attrs, device)
            phon_logits = phon_heads(emb)
            phon_losses = []
            for a in phon_heads.attrs:
                t = targets[a]
                pl = phon_logits[a]
                phon_losses.append(F.cross_entropy(pl, t, ignore_index=-1))
                mask = t >= 0
                if int(mask.sum()) > 0:
                    phon_correct[a] = phon_correct.get(a, 0) + int(
                        (pl.argmax(-1)[mask] == t[mask]).sum().item()
                    )
                    phon_total[a] = phon_total.get(a, 0) + int(mask.sum().item())
            if phon_losses:
                loss = loss + float(phon_weight) * torch.stack(phon_losses).mean()
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            params = list(model.parameters())
            if source_head is not None:
                params += list(source_head.parameters())
            if phon_heads is not None:
                params += list(phon_heads.parameters())
            nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
        total_loss += float(loss.item()) * y_primary.size(0)
        n += y_primary.size(0)
        correct += int((logits.argmax(dim=-1) == y_primary).sum().item())
    avg = total_loss / max(n, 1)
    acc = correct / max(n, 1)
    if phon_total:
        bits = " ".join(
            f"{a}={phon_correct.get(a, 0) / max(phon_total.get(a, 1), 1):.3f}"
            for a in sorted(phon_total)
        )
        log.info("%s loss=%.4f acc=%.4f n=%d phon[%s]", tag, avg, acc, n, bits)
    else:
        log.info("%s loss=%.4f acc=%.4f n=%d", tag, avg, acc, n)
    return avg


def _build_scheduler(
    opt: torch.optim.Optimizer,
    *,
    epochs: int,
    warmup_epochs: int = 0,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Cosine over `epochs`; optional linear warmup for the first warmup_epochs."""
    epochs = max(int(epochs), 1)
    warm = max(int(warmup_epochs), 0)
    if warm <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    warm = min(warm, epochs)
    cosine_epochs = max(epochs - warm, 1)
    warm_sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1e-3, end_factor=1.0, total_iters=warm
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cosine_epochs)
    if warm >= epochs:
        return warm_sched
    return torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warm_sched, cosine], milestones=[warm]
    )


def train_loop(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    label_smoothing: float,
    log: logging.Logger,
    stage_name: str,
    source_head: Optional[SourceClassifier] = None,
    source_to_idx: Optional[Dict[str, int]] = None,
    dann_weight: float = 0.0,
    aug_level: int = 0,
    mixup_alpha: float = 0.0,
    cutmix_prob: float = 0.0,
    seed: int = 0,
    warmup_epochs: int = 0,
    phon_heads: Optional[PhonologicalHeads] = None,
    phon_labels: Optional[Dict[str, Dict[str, int]]] = None,
    phon_weight: float = 0.0,
) -> Dict[str, Any]:
    params = list(model.parameters())
    if source_head is not None:
        params += list(source_head.parameters())
    if phon_heads is not None:
        params += list(phon_heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = _build_scheduler(opt, epochs=epochs, warmup_epochs=warmup_epochs)
    history: List[Dict[str, float]] = []
    best_val = -1.0
    best_state = None
    best_src_state = None
    best_phon_state = None
    mixup_rng = np.random.default_rng(seed + 17)
    phon_kw = dict(
        phon_heads=phon_heads,
        phon_labels=phon_labels,
        phon_weight=phon_weight,
    )
    for ep in range(1, epochs + 1):
        lam = _dann_lambda(ep, epochs) if source_head is not None else 0.0
        tr = run_epoch(
            model, loaders["train"], device, opt,
            label_smoothing=label_smoothing, log=log,
            tag=f"{stage_name} epoch {ep}/{epochs} train",
            source_head=source_head,
            source_to_idx=source_to_idx,
            dann_weight=dann_weight,
            dann_lambda=lam,
            aug_level=aug_level,
            mixup_alpha=mixup_alpha,
            cutmix_prob=cutmix_prob,
            mixup_rng=mixup_rng,
            **phon_kw,
        )
        row: Dict[str, float] = {
            "epoch": ep,
            "train_loss": tr,
            "dann_lambda": lam,
            "lr": float(opt.param_groups[0]["lr"]),
        }
        if "val" in loaders:
            va = run_epoch(
                model, loaders["val"], device, None,
                label_smoothing=0.0, log=log,
                tag=f"{stage_name} epoch {ep}/{epochs} val",
                **phon_kw,
            )
            row["val_loss"] = va
            # Track best by val accuracy (recomputed quickly).
            model.eval()
            correct = 0
            n = 0
            with torch.no_grad():
                for x, y, _g, _s in loaders["val"]:
                    x = x.to(device)
                    y = y.to(device)
                    logits, _ = model(x)
                    correct += int((logits.argmax(-1) == y).sum().item())
                    n += y.size(0)
            val_acc = correct / max(n, 1)
            row["val_acc"] = val_acc
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if source_head is not None:
                    best_src_state = {
                        k: v.detach().cpu().clone() for k, v in source_head.state_dict().items()
                    }
                if phon_heads is not None:
                    best_phon_state = {
                        k: v.detach().cpu().clone() for k, v in phon_heads.state_dict().items()
                    }
        history.append(row)
        sched.step()
    if best_state is not None:
        model.load_state_dict(best_state)
        if source_head is not None and best_src_state is not None:
            source_head.load_state_dict(best_src_state)
        if phon_heads is not None and best_phon_state is not None:
            phon_heads.load_state_dict(best_phon_state)
        log.info("%s restored best val_acc=%.4f weights", stage_name, best_val)
    return {"history": history, "best_val_acc": best_val}


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    classes: Sequence[str],
    train_counts: Dict[str, int],
    scaler: Optional[TemperatureScaler],
    min_clips: int,
) -> Dict[str, Any]:
    logits, y, glosses, sources = collect_logits(model, loader, device, scaler=scaler)
    return metrics_report(
        logits, y, glosses, classes, train_counts,
        min_clips=min_clips, sources=sources,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="Cap clips for smoke tests.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="RNG seed for --limit subsampling (default: same as --seed). "
        "Ensemble drivers may pin this so members share the same clip subset.",
    )
    ap.add_argument("--head", choices=("cosine", "linear"), default="cosine")
    ap.add_argument("--two-stage", action="store_true",
                    help="Pretrain on classes with >=5 train clips, then fine-tune all.")
    ap.add_argument("--min-clips-pretrain", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument(
        "--aug-strong",
        action="store_true",
        help="Alias for --aug-level 1 (Model B). Default off keeps Model A reproducible.",
    )
    ap.add_argument(
        "--aug-level",
        type=int,
        choices=(1, 2),
        default=None,
        help="1 = current --aug-strong; 2 = wider ranges + mixup/cutmix/temporal mask/joint noise.",
    )
    ap.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.4,
        help="Beta(alpha,alpha) for mixup/cutmix when --aug-level 2 (default 0.4).",
    )
    ap.add_argument(
        "--cutmix-prob",
        type=float,
        default=0.5,
        help="Prob of temporal cutmix vs mixup when --aug-level 2 (default 0.5).",
    )
    ap.add_argument(
        "--synth-manifest",
        type=Path,
        default=None,
        help="Synthetic feature manifest; clips are merged into TRAIN only.",
    )
    ap.add_argument(
        "--synth-weight",
        type=float,
        default=0.5,
        help="Down-weight synthetic clips in the balanced sampler (default 0.5).",
    )
    ap.add_argument(
        "--extra-manifest",
        type=Path,
        default=None,
        help="Extra feature manifest (e.g. degraded); merged into TRAIN only.",
    )
    ap.add_argument(
        "--extra-features-dir",
        type=Path,
        default=None,
        help=(
            "Features dir for --extra-manifest rows that lack a resolvable feature_path. "
            "Default: same as --features-dir. Existing --extra-manifest behavior unchanged "
            "when feature_path is set or features live under --features-dir."
        ),
    )
    ap.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
        help=(
            "Number of sampler draws per training epoch (default: all train clips + "
            "merged synth/extra in the train pool)."
        ),
    )
    ap.add_argument(
        "--lr-scale-with-batch",
        action="store_true",
        help=(
            "Linear LR scaling vs batch 64 (lr *= batch_size/64) with 2-epoch warmup. "
            "Default off keeps prior schedules."
        ),
    )
    ap.add_argument(
        "--source-balance",
        action="store_true",
        help="Cap per-source epoch mass (default max 50%%) and prefer real signers.",
    )
    ap.add_argument(
        "--source-max-share",
        type=float,
        default=DEFAULT_SOURCE_MAX_SHARE,
        help="Max fraction of sampler mass from any one source when --source-balance.",
    )
    ap.add_argument(
        "--dann",
        action="store_true",
        help="Domain-adversarial training (GRL + source head). Training-only; not exported.",
    )
    ap.add_argument(
        "--dann-weight",
        type=float,
        default=0.1,
        help="Weight on source-classification CE when --dann is set (default 0.1).",
    )
    ap.add_argument(
        "--feature-set",
        choices=FEATURE_SETS,
        default="base",
        help="On-the-fly feature expansion (default base = on-disk 92-d).",
    )
    ap.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="gru",
        help="Model architecture (default gru = TemporalConvGRU).",
    )
    ap.add_argument(
        "--phon-weight",
        type=float,
        default=0.0,
        help="Phonological multi-task weight (0 = off, identical prior behaviour).",
    )
    ap.add_argument(
        "--phon-labels",
        type=Path,
        default=DEFAULT_PHON,
        help="phon_labels.json path (used only when --phon-weight > 0).",
    )
    ap.add_argument(
        "--drop-list",
        type=Path,
        default=None,
        help="JSON/text clip_id drop list; removes those ids from TRAIN only.",
    )
    ap.add_argument(
        "--aug-extra",
        type=str,
        default="",
        help=(
            "Comma list of optional augs (hand_swap,small_rot,speed,frame_drop,"
            "hand_dropout,joint_noise). Empty = off; does not change aug-level."
        ),
    )
    ap.add_argument(
        "--degraded-manifest",
        type=Path,
        default=None,
        help=(
            "Degraded-feature manifest (degrade_extract.py format); merged train-only. "
            "Fails clearly if the path does not exist."
        ),
    )
    ap.add_argument(
        "--degraded-weight",
        type=float,
        default=0.5,
        help="Sampler weight multiplier for degraded clips (via source=original).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    set_seeds(args.seed)
    out_dir: Path = args.out_dir
    log = setup_logging(out_dir)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    log.info(
        "device=%s torch=%s cuda=%s seed=%d norm=%s input=(%d,%d)",
        device, torch.__version__, torch.cuda.is_available(), args.seed,
        NORM_VERSION, SEQ_LEN, FEAT_DIM,
    )
    if device.type == "cuda":
        log.info("gpu=%s", torch.cuda.get_device_name(0))

    clips_all = load_manifest(args.manifest)
    clips = filter_clips_with_features(clips_all, args.features_dir)
    log.info("manifest clips=%d with_features=%d", len(clips_all), len(clips))

    drop_n = 0
    if args.drop_list is not None:
        drop_ids = load_drop_list(Path(args.drop_list))
        before = len(clips)
        clips = apply_drop_list(clips, drop_ids, train_only=True)
        drop_n = before - len(clips)
        log.info("drop-list=%s removed %d train clips", args.drop_list, drop_n)

    synth_n = 0
    if args.synth_manifest is not None:
        synth_all = load_manifest(args.synth_manifest)
        # Synth rows already carry feature_path; still run through the filter.
        synth = filter_clips_with_features(synth_all, args.features_dir)
        # Guard: never let synthetic rows pollute val/test even if the file says so.
        before = len(clips)
        clips = merge_synth_train_only(clips, synth)
        synth_n = len(clips) - before
        log.info(
            "merged synth manifest=%s synth_clips=%d synth_weight=%.3f (train only)",
            args.synth_manifest, synth_n, args.synth_weight,
        )

    extra_n = 0
    if args.extra_manifest is not None:
        extra_all = load_manifest(args.extra_manifest)
        extra_feat_dir = (
            args.extra_features_dir
            if args.extra_features_dir is not None
            else args.features_dir
        )
        extra = filter_clips_with_features(extra_all, extra_feat_dir)
        before = len(clips)
        clips = merge_extra_train_only(clips, extra)
        extra_n = len(clips) - before
        log.info(
            "merged extra manifest=%s extra_features_dir=%s extra_clips=%d (train only)",
            args.extra_manifest, extra_feat_dir, extra_n,
        )

    degraded_n = 0
    if args.degraded_manifest is not None:
        deg_path = Path(args.degraded_manifest)
        if not deg_path.is_file():
            log.error(
                "--degraded-manifest %s does not exist. Run degrade_extract.py first "
                "(do not invent paths). Default expected: %s",
                deg_path,
                DEFAULT_DEGRADED,
            )
            return 2
        deg_all = load_manifest(deg_path)
        # Prefer feature_path on rows; else features next to the manifest.
        deg_feat_dir = deg_path.parent / "features"
        if not deg_feat_dir.is_dir():
            deg_feat_dir = args.features_dir
        deg = filter_clips_with_features(deg_all, deg_feat_dir)
        before = len(clips)
        clips = merge_extra_train_only(clips, deg)
        degraded_n = len(clips) - before
        log.info(
            "merged degraded manifest=%s degraded_clips=%d weight=%.3f (train only)",
            deg_path, degraded_n, float(args.degraded_weight),
        )

    data_seed = int(args.data_seed) if args.data_seed is not None else int(args.seed)
    if args.limit is not None:
        clips = limit_clips(clips, args.limit, seed=data_seed)
        log.info("limited to %d clips (data_seed=%d)", len(clips), data_seed)
    if not clips:
        log.error("no clips with features; abort")
        return 2

    classes, class_to_idx = build_class_index(clips)
    sources_list, source_to_idx = build_source_index(clips)
    train_counts = train_clip_counts(clips)
    if args.aug_level is not None:
        aug_level = int(args.aug_level)
    elif args.aug_strong:
        aug_level = 1
    else:
        aug_level = 0
    mixup_alpha = float(args.mixup_alpha) if aug_level >= 2 else 0.0
    cutmix_prob = float(args.cutmix_prob) if aug_level >= 2 else 0.0
    aug_extra = [
        s.strip() for s in str(args.aug_extra or "").split(",") if s.strip()
    ]
    for name in aug_extra:
        if name not in AUG_EXTRA_CHOICES:
            log.error("unknown --aug-extra %r; choices=%s", name, AUG_EXTRA_CHOICES)
            return 2
    feature_set = str(args.feature_set)
    feat_dim = feat_dim_for(feature_set)
    arch = str(args.arch)
    lr_eff = float(args.lr)
    warmup_epochs = 0
    if args.lr_scale_with_batch:
        lr_eff = float(args.lr) * (float(args.batch_size) / 64.0)
        warmup_epochs = 2
        log.info(
            "lr-scale-with-batch: base_lr=%.6g batch=%d -> lr=%.6g warmup_epochs=%d",
            args.lr, args.batch_size, lr_eff, warmup_epochs,
        )
    log.info(
        "classes=%d train_glosses=%d aug_level=%d aug_strong=%s mixup_alpha=%.3f "
        "cutmix_prob=%.3f source_balance=%s dann=%s sources=%s samples_per_epoch=%s "
        "lr=%.6g arch=%s feature_set=%s feat_dim=%d aug_extra=%s",
        len(classes), len(train_counts), aug_level, bool(aug_level >= 1),
        mixup_alpha, cutmix_prob,
        bool(args.source_balance), bool(args.dann), sources_list,
        args.samples_per_epoch, lr_eff, arch, feature_set, feat_dim, aug_extra,
    )

    # gru_large ignores --hidden/--embed-dim by design (fixed 256/192).
    model = build_model(
        len(classes),
        head=args.head,
        hidden=args.hidden,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        feat_dim=feat_dim,
        arch=arch,
    ).to(device)
    n_params = count_parameters(model)
    log.info("model arch=%s params=%d", arch, n_params)

    source_head: Optional[SourceClassifier] = None
    dann_w = 0.0
    embed_dim_eff = int(getattr(model, "embed_dim", args.embed_dim))
    if args.dann:
        if len(sources_list) < 2:
            log.warning("--dann requested but only %d source(s); disabling DANN", len(sources_list))
        else:
            source_head = SourceClassifier(
                embed_dim=embed_dim_eff, num_sources=len(sources_list)
            ).to(device)
            dann_w = float(args.dann_weight)
            log.info(
                "DANN enabled: num_sources=%d dann_weight=%.3f (source head is training-only)",
                len(sources_list), dann_w,
            )

    phon_heads: Optional[PhonologicalHeads] = None
    phon_label_map: Optional[Dict[str, Dict[str, int]]] = None
    phon_w = float(args.phon_weight)
    if phon_w > 0:
        phon_path = Path(args.phon_labels)
        if not phon_path.is_file():
            log.error(
                "--phon-weight>0 but phon labels missing at %s; run "
                "python -m sign_to_speech.dataset.phon_labels",
                phon_path,
            )
            return 2
        phon_doc = json.loads(phon_path.read_text(encoding="utf-8"))
        phon_label_map = phon_doc["labels"]
        phon_heads = PhonologicalHeads(
            embed_dim=embed_dim_eff,
            attr_num_classes=phon_doc["num_classes"],
        ).to(device)
        log.info(
            "phon multi-task weight=%.3f attrs=%s (training-only heads)",
            phon_w, list(phon_doc["num_classes"].keys()),
        )

    t0 = time.time()
    stage_info: Dict[str, Any] = {}
    loader_kw = dict(
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        aug_level=aug_level,
        aug_extra=aug_extra or None,
        feature_set=feature_set,
        synth_weight=float(args.synth_weight) if args.synth_manifest is not None else 1.0,
        degraded_weight=float(args.degraded_weight) if degraded_n else 1.0,
        source_balance=bool(args.source_balance),
        source_max_share=float(args.source_max_share),
        samples_per_epoch=args.samples_per_epoch,
    )
    train_kw = dict(
        source_head=source_head,
        source_to_idx=source_to_idx if source_head is not None else None,
        dann_weight=dann_w,
        aug_level=aug_level,
        mixup_alpha=mixup_alpha,
        cutmix_prob=cutmix_prob,
        seed=args.seed,
        warmup_epochs=warmup_epochs,
        phon_heads=phon_heads,
        phon_labels=phon_label_map,
        phon_weight=phon_w,
    )

    if args.two_stage:
        ge5 = classes_with_min_train(clips, args.min_clips_pretrain)
        # Restrict to classes present in the (possibly limited) set.
        ge5 = [g for g in ge5 if g in class_to_idx]
        log.info("stage1 pretrain on %d classes with >=%d train clips",
                 len(ge5), args.min_clips_pretrain)
        e1_done = 0
        if len(ge5) >= 2:
            loaders1 = make_loaders(
                clips, class_to_idx, allowed_classes=ge5, **loader_kw,
            )
            if "train" in loaders1:
                # Head stays full-inventory sized; stage1 only samples ge5 labels.
                e1 = max(1, args.epochs // 2)
                stage_info["stage1"] = train_loop(
                    model, loaders1, device, epochs=e1, lr=lr_eff,
                    label_smoothing=args.label_smoothing, log=log, stage_name="stage1",
                    **train_kw,
                )
                e1_done = e1
            else:
                log.warning("stage1 skipped: no train loader")
        else:
            log.warning("stage1 skipped: fewer than 2 eligible classes")

        loaders2 = make_loaders(
            clips, class_to_idx, allowed_classes=None, **loader_kw,
        )
        e2 = max(1, args.epochs - e1_done)
        log.info("stage2 fine-tune full inventory epochs=%d", e2)
        if "train" not in loaders2:
            log.error("no train split after filters")
            return 2
        stage_info["stage2"] = train_loop(
            model, loaders2, device, epochs=e2, lr=lr_eff * 0.5,
            label_smoothing=args.label_smoothing, log=log, stage_name="stage2",
            **train_kw,
        )
        loaders = loaders2
    else:
        loaders = make_loaders(clips, class_to_idx, **loader_kw)
        if "train" not in loaders:
            log.error("no train split")
            return 2
        stage_info["single"] = train_loop(
            model, loaders, device, epochs=args.epochs, lr=lr_eff,
            label_smoothing=args.label_smoothing, log=log, stage_name="train",
            **train_kw,
        )

    # Temperature scaling on VAL only (never test).
    temperature = 1.0
    scaler: Optional[TemperatureScaler] = None
    if "val" in loaders and len(loaders["val"].dataset) > 0:
        scaler = fit_temperature(model, loaders["val"], device)
        temperature = float(scaler.temperature.detach().cpu())
        log.info("fitted temperature on val: T=%.4f", temperature)
    else:
        log.warning("no val set; temperature left at 1.0")

    metrics: Dict[str, Any] = {
        "norm_version": NORM_VERSION,
        "head": args.head,
        "temperature": temperature,
        "limit": args.limit,
        "epochs": args.epochs,
        "two_stage": bool(args.two_stage),
        "aug_strong": bool(aug_level >= 1),
        "aug_level": aug_level,
        "aug_extra": aug_extra or None,
        "mixup_alpha": mixup_alpha if aug_level >= 2 else None,
        "cutmix_prob": cutmix_prob if aug_level >= 2 else None,
        "synth_manifest": str(args.synth_manifest) if args.synth_manifest else None,
        "synth_weight": float(args.synth_weight) if args.synth_manifest else None,
        "synth_clips_merged": synth_n,
        "extra_manifest": str(args.extra_manifest) if args.extra_manifest else None,
        "extra_clips_merged": extra_n,
        "degraded_manifest": (
            str(args.degraded_manifest) if args.degraded_manifest else None
        ),
        "degraded_clips_merged": degraded_n,
        "degraded_weight": float(args.degraded_weight) if degraded_n else None,
        "drop_list": str(args.drop_list) if args.drop_list else None,
        "drop_list_removed": drop_n,
        "source_balance": bool(args.source_balance),
        "source_max_share": float(args.source_max_share) if args.source_balance else None,
        "dann": bool(source_head is not None),
        "dann_weight": dann_w if source_head is not None else None,
        "sources": sources_list,
        "seed": args.seed,
        "device": str(device),
        "lr": lr_eff,
        "lr_scale_with_batch": bool(args.lr_scale_with_batch),
        "warmup_epochs": warmup_epochs,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": int(args.batch_size),
        "extra_features_dir": (
            str(args.extra_features_dir) if args.extra_features_dir else None
        ),
        "arch": arch,
        "feature_set": feature_set,
        "feat_dim": feat_dim,
        "param_count": n_params,
        "phon_weight": phon_w,
        "train_seconds": round(time.time() - t0, 2),
        "note": "Hyperparameters and temperature fitted without the test split.",
    }

    # Val metrics (for sanity; not the gate).
    if "val" in loaders:
        metrics["val"] = evaluate_split(
            model, loaders["val"], device, classes, train_counts, scaler,
            min_clips=args.min_clips_pretrain,
        )
        # Drop bulky per_class from the nested summary log; keep in file.
        log.info(
            "val top1=%.4f top5=%.4f top1_ge5=%.4f by_source=%s",
            metrics["val"]["top1"], metrics["val"]["top5"],
            metrics["val"]["top1_classes_ge5_train"],
            {k: round(v["top1"], 4) for k, v in metrics["val"].get("by_source", {}).items()},
        )

    # Held-out test-signer metrics (report only; do not tune on these).
    if "test" in loaders and len(loaders["test"].dataset) > 0:
        metrics["test"] = evaluate_split(
            model, loaders["test"], device, classes, train_counts, scaler,
            min_clips=args.min_clips_pretrain,
        )
        log.info(
            "test top1=%.4f top5=%.4f top1_ge5=%.4f by_source=%s (held-out signers; not used for tuning)",
            metrics["test"]["top1"], metrics["test"]["top5"],
            metrics["test"]["top1_classes_ge5_train"],
            {k: round(v["top1"], 4) for k, v in metrics["test"].get("by_source", {}).items()},
        )
        per_class_path = out_dir / "per_class_accuracy.json"
        doc = per_class_doc(
            metrics["test"]["per_class"],
            split="test",
            metric="top1_accuracy",
            extra={
                "top1": metrics["test"]["top1"],
                "top5": metrics["test"]["top5"],
                "top1_classes_ge5_train": metrics["test"]["top1_classes_ge5_train"],
                "top5_classes_ge5_train": metrics["test"]["top5_classes_ge5_train"],
            },
        )
        per_class_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        log.info("wrote %s", per_class_path)
    else:
        log.warning("no test split examples; skipping held-out metrics")

    # Save weights (lexical classifier only; DANN source head is training-only).
    weights_path = out_dir / "model.pt"
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "sources": sources_list,
        "source_to_idx": source_to_idx,
        "head": args.head,
        "temperature": temperature,
        "norm_version": NORM_VERSION,
        "arch": arch,
        "feature_set": feature_set,
        "feat_dim": feat_dim,
        "param_count": n_params,
        "embed_dim": embed_dim_eff,
        "phon_weight": phon_w,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "stage_info": {
            k: {kk: vv for kk, vv in v.items() if kk != "history"} | {"history_len": len(v.get("history", []))}
            for k, v in stage_info.items()
        },
    }
    if source_head is not None:
        # Kept for resume/debug only; export_onnx never sees this head.
        payload["source_head_state_dict"] = source_head.state_dict()
    if phon_heads is not None:
        # Training-only; never exported.
        payload["phon_heads_state_dict"] = phon_heads.state_dict()
    torch.save(payload, weights_path)
    log.info("wrote %s (%.1f KB)", weights_path, weights_path.stat().st_size / 1024)

    # Strip per_class from metrics.json to keep it smaller; full rows live in per_class_accuracy.json
    metrics_slim = json.loads(json.dumps(metrics))
    for split_key in ("val", "test"):
        if split_key in metrics_slim and "per_class" in metrics_slim[split_key]:
            metrics_slim[split_key] = {
                k: v for k, v in metrics_slim[split_key].items() if k != "per_class"
            }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_slim, indent=2) + "\n", encoding="utf-8"
    )

    onnx_path = None
    onnx_bytes = None
    onnx_bench = None
    if not args.skip_onnx:
        onnx_path = out_dir / "model.onnx"
        export_onnx(model, onnx_path, temperature=temperature, feat_dim=feat_dim)
        onnx_bytes = onnx_path.stat().st_size
        log.info("exported ONNX %s (%.1f KB)", onnx_path, onnx_bytes / 1024)
        try:
            onnx_bench = benchmark_onnx_cpu(onnx_path, feat_dim=feat_dim)
            log.info(
                "onnxruntime CPU inference mean=%.2f ms p50=%.2f ms (input 1x%dx%d)",
                onnx_bench["ms_mean"], onnx_bench["ms_p50"], SEQ_LEN, feat_dim,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("onnx benchmark failed: %s", exc)

    write_model_card(
        out_dir / "model_card.json",
        classes=classes,
        metrics=metrics_slim,
        onnx_path=onnx_path,
        onnx_bytes=onnx_bytes,
        onnx_bench=onnx_bench,
        temperature=temperature,
        head=args.head,
        seed=args.seed,
    )
    log.info("wrote model_card.json")
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
