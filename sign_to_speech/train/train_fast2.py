"""Single-knob recipe variants on top of train_fast (new entry point only).

All new flags default OFF so behaviour matches train_fast. Does not edit
train_fast.py / fast_data.py / model.py. Output layout stays compatible with
eval_selective.py, export_onnx.py and abstain.json.

  venv/Scripts/python.exe -m sign_to_speech.train.train_fast2 ^
    --limit 200 --epochs 2 --device cpu --skip-onnx ^
    --out-dir sign_to_speech/train/runs/next_smoke/fast2_control
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.normalize import NORM_VERSION  # noqa: E402
from sign_to_speech.train.augment import AUG_EXTRA_CHOICES  # noqa: E402
from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    DEFAULT_MANIFEST,
    DEFAULT_SOURCE_MAX_SHARE,
    apply_drop_list,
    build_class_index,
    build_source_index,
    classes_with_min_train,
    filter_clips_with_features,
    limit_clips,
    load_drop_list,
    load_manifest,
    merge_extra_train_only,
    merge_synth_train_only,
    train_clip_counts,
)
from sign_to_speech.train.export_onnx import (  # noqa: E402
    benchmark_onnx_cpu,
    export_onnx,
    write_model_card,
)
from sign_to_speech.train import fast_data as fd  # noqa: E402
from sign_to_speech.train.fast_data import (  # noqa: E402
    build_or_load_cache,
    make_fast_loaders,
)
from sign_to_speech.train import features_extra as fe  # noqa: E402
from sign_to_speech.train.features_extra import FEATURE_SETS  # noqa: E402
from sign_to_speech.train.features_vel2 import (  # noqa: E402
    FEATURE_SET as VEL2_NAME,
    install_patches as install_vel2_patches,
)
from sign_to_speech.train.metrics import (  # noqa: E402
    fit_temperature,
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
from sign_to_speech.train.train import (  # noqa: E402
    DEFAULT_DEGRADED,
    evaluate_split,
    set_seeds,
    setup_logging,
    train_loop,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "runs" / "next_smoke" / "fast2_smoke"

# Patchable feature-set registry (local; does not mutate FEATURE_SETS tuple permanently
# beyond this process).
_EXTRA_SETS = FEATURE_SETS + (VEL2_NAME,)


def parse_source_weights(spec: Optional[str]) -> Dict[str, float]:
    if not spec:
        return {}
    out: Dict[str, float] = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad --source-weights item {part!r}; expected name=float")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def effective_num_weights(counts: Sequence[int], beta: float) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    beta = float(beta)
    eff = (1.0 - np.power(beta, counts)) / max(1.0 - beta, 1e-12)
    w = 1.0 / np.clip(eff, 1e-12, None)
    w = w / w.mean()
    return w.astype(np.float64)


def class_weight_vector(
    train_counts: Dict[str, int],
    classes: Sequence[str],
    mode: str,
    beta: float,
) -> Optional[torch.Tensor]:
    mode = str(mode).lower()
    if mode in ("", "none"):
        return None
    counts = [int(train_counts.get(g, 1)) for g in classes]
    if mode == "inv":
        w = 1.0 / np.clip(np.asarray(counts, dtype=np.float64), 1.0, None)
        w = w / w.mean()
    elif mode == "effective":
        w = effective_num_weights(counts, beta=beta)
    else:
        raise ValueError(f"unknown --class-weight {mode!r}")
    return torch.tensor(w, dtype=torch.float32)


def apply_margin_to_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    kind: str,
    margin: float,
    logit_scale: float,
) -> torch.Tensor:
    """CosFace / ArcFace on the target logit only (training)."""
    kind = str(kind).lower()
    if kind in ("", "none"):
        return logits
    # logits = s * cos_theta  (cosine head). Recover cos, apply margin, rescale.
    s = float(logit_scale)
    cos = (logits / max(s, 1e-6)).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    one_hot = F.one_hot(y, num_classes=logits.size(-1)).to(dtype=cos.dtype)
    if kind == "cosface":
        cos_m = cos - margin * one_hot
        return cos_m * s
    if kind == "arcface":
        theta = torch.acos(cos)
        target = torch.cos(theta + margin)
        cos_m = cos * (1.0 - one_hot) + target * one_hot
        return cos_m * s
    raise ValueError(f"unknown --margin-loss {kind!r}")


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                self.shadow[k] = v.detach().clone()
                continue
            self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


def _set_dropout_p(model: nn.Module, p: float) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(p)


def _awp_perturb(model: nn.Module, eps: float) -> Dict[str, torch.Tensor]:
    """Perturb weights in the direction of the current gradient; return backup."""
    backup = {}
    # Collect grad norms.
    norms = []
    for p in model.parameters():
        if p.grad is None:
            continue
        norms.append(p.grad.detach().norm())
    if not norms:
        return backup
    gnorm = torch.norm(torch.stack(norms)) + 1e-12
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        backup[name] = p.data.clone()
        p.data.add_(p.grad.detach() * (float(eps) / gnorm))
    return backup


def _awp_restore(model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in backup:
                p.data.copy_(backup[name])


def sample_weights_extended(
    indices: Sequence[int],
    index: fd.ClipIndex,
    clips_meta: Sequence[dict],
    *,
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    source_weights: Optional[Dict[str, float]] = None,
    signer_balance: bool = False,
) -> torch.Tensor:
    """Base fast_data weights plus optional source / signer multipliers."""
    w = fd.sample_weights_for_indices(
        indices,
        index,
        synth_weight=synth_weight,
        degraded_weight=degraded_weight,
        source_balance=source_balance,
        source_max_share=source_max_share,
    ).clone()
    meta_by_id = {c["clip_id"]: c for c in clips_meta}
    # Map cache row -> clip meta via clip_id.
    if source_weights:
        for local_i, gi in enumerate(indices):
            src = index.source[int(gi)]
            w[local_i] *= float(source_weights.get(src, 1.0))
    if signer_balance:
        # Within each gloss, inverse to signer count.
        by_gloss_signer: Dict[str, Counter] = {}
        signer_of: Dict[int, str] = {}
        for gi in indices:
            gi = int(gi)
            gloss = index.gloss[gi]
            cid = index.clip_id[gi]
            meta = meta_by_id.get(cid, {})
            sid = meta.get("signer_id")
            if sid is None or str(sid) in ("", "None", "null"):
                sk = f"nosigner:{cid}"
            else:
                sk = f"signer:{sid}"
            signer_of[gi] = sk
            by_gloss_signer.setdefault(gloss, Counter())[sk] += 1
        for local_i, gi in enumerate(indices):
            gi = int(gi)
            gloss = index.gloss[gi]
            sk = signer_of[gi]
            n = by_gloss_signer[gloss][sk]
            w[local_i] *= 1.0 / float(max(n, 1))
    return w


def make_fast_loaders_ext(
    cache: fd.FastCache,
    clips_meta: Sequence[dict],
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
    allowed_classes: Optional[Sequence[str]] = None,
    aug_level: int = 0,
    aug_extra: Optional[Sequence[str]] = None,
    feature_set: str = "base",
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    samples_per_epoch: Optional[int] = None,
    source_weights: Optional[Dict[str, float]] = None,
    signer_balance: bool = False,
) -> Dict[str, fd.FastLoader]:
    """Like make_fast_loaders but with source_weights / signer_balance."""
    if not source_weights and not signer_balance:
        return make_fast_loaders(
            cache,
            batch_size=batch_size,
            seed=seed,
            device=device,
            allowed_classes=allowed_classes,
            aug_level=aug_level,
            aug_extra=aug_extra,
            feature_set=feature_set,
            synth_weight=synth_weight,
            degraded_weight=degraded_weight,
            source_balance=source_balance,
            source_max_share=source_max_share,
            samples_per_epoch=samples_per_epoch,
        )
    by = fd.split_indices(cache.index)
    loaders: Dict[str, fd.FastLoader] = {}
    if "train" in by:
        train_idx = fd.filter_indices_by_classes(by["train"], cache.index, allowed_classes)
        if train_idx.numel() > 0:
            weights = sample_weights_extended(
                [int(i) for i in train_idx.tolist()],
                cache.index,
                clips_meta,
                synth_weight=synth_weight,
                degraded_weight=degraded_weight,
                source_balance=source_balance,
                source_max_share=source_max_share,
                source_weights=source_weights,
                signer_balance=signer_balance,
            )
            loaders["train"] = fd.FastLoader(
                cache,
                train_idx,
                batch_size=batch_size,
                device=device,
                augment=True,
                aug_level=aug_level,
                aug_extra=aug_extra,
                feature_set=feature_set,
                seed=seed,
                sample_weights=weights,
                samples_per_epoch=samples_per_epoch,
                shuffle_sample=True,
            )
    if "val" in by:
        val_idx = fd.filter_indices_by_classes(by["val"], cache.index, allowed_classes)
        if val_idx.numel() > 0:
            loaders["val"] = fd.FastLoader(
                cache, val_idx, batch_size=batch_size, device=device,
                augment=False, feature_set=feature_set, seed=seed,
            )
    if "test" in by:
        test_idx = by["test"]
        if test_idx.numel() > 0:
            loaders["test"] = fd.FastLoader(
                cache, test_idx, batch_size=batch_size, device=device,
                augment=False, feature_set=feature_set, seed=seed,
            )
    return loaders


def train_loop2(
    model: nn.Module,
    loaders: Dict[str, Any],
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    label_smoothing: float,
    log: logging.Logger,
    stage_name: str,
    class_weights: Optional[torch.Tensor] = None,
    margin_loss: str = "none",
    margin: float = 0.0,
    logit_scale_fixed: Optional[float] = None,
    ema_decay: Optional[float] = None,
    awp_eps: float = 0.0,
    awp_start_epoch: int = 1,
    late_dropout: float = 0.0,
    late_dropout_epoch: int = 10_000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Extended train loop. When all extras off, matches train.train_loop CE path."""
    # Freeze / set logit scale if requested (cosine head).
    if logit_scale_fixed is not None and hasattr(model, "logit_scale"):
        with torch.no_grad():
            model.logit_scale.fill_(float(logit_scale_fixed))
        model.logit_scale.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Match train._build_scheduler cosine-ish: StepLR-free; use CosineAnnealing.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ema = ModelEMA(model, ema_decay) if ema_decay is not None else None
    history: List[Dict[str, float]] = []
    best_val = -1.0
    best_state = None
    best_ema_state = None
    cw = class_weights.to(device) if class_weights is not None else None
    base_dropouts = [
        (m, float(m.p)) for m in model.modules() if isinstance(m, nn.Dropout)
    ]

    for ep in range(1, epochs + 1):
        if late_dropout > 0 and ep >= int(late_dropout_epoch):
            _set_dropout_p(model, late_dropout)
        elif base_dropouts:
            for m, p0 in base_dropouts:
                m.p = p0

        model.train()
        total_loss = 0.0
        n = 0
        for x, y, _g, _s in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            scale = float(
                logit_scale_fixed
                if logit_scale_fixed is not None
                else (
                    float(model.logit_scale.detach().clamp(min=1e-2))
                    if hasattr(model, "logit_scale")
                    else 1.0
                )
            )
            logits_m = apply_margin_to_logits(
                logits, y, kind=margin_loss, margin=margin, logit_scale=scale
            )
            loss = F.cross_entropy(
                logits_m, y, weight=cw, label_smoothing=label_smoothing
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if awp_eps > 0 and ep >= int(awp_start_epoch):
                backup = _awp_perturb(model, awp_eps)
                logits2, _ = model(x)
                logits2_m = apply_margin_to_logits(
                    logits2, y, kind=margin_loss, margin=margin, logit_scale=scale
                )
                loss2 = F.cross_entropy(
                    logits2_m, y, weight=cw, label_smoothing=label_smoothing
                )
                opt.zero_grad(set_to_none=True)
                loss2.backward()
                _awp_restore(model, backup)
                loss = loss2
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            total_loss += float(loss.item()) * y.size(0)
            n += y.size(0)
        row: Dict[str, float] = {
            "epoch": ep,
            "train_loss": total_loss / max(n, 1),
            "lr": float(opt.param_groups[0]["lr"]),
        }

        if "val" in loaders:
            # Eval with EMA weights when enabled.
            eval_model = model
            swapped = False
            if ema is not None:
                raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ema.copy_to(model)
                swapped = True
            model.eval()
            correct = 0
            vn = 0
            vloss = 0.0
            with torch.no_grad():
                for x, y, _g, _s in loaders["val"]:
                    x = x.to(device)
                    y = y.to(device)
                    logits, _ = model(x)
                    vloss += float(F.cross_entropy(logits, y).item()) * y.size(0)
                    correct += int((logits.argmax(-1) == y).sum().item())
                    vn += y.size(0)
            val_acc = correct / max(vn, 1)
            row["val_loss"] = vloss / max(vn, 1)
            row["val_acc"] = val_acc
            if val_acc >= best_val:
                best_val = val_acc
                if ema is not None:
                    best_ema_state = {
                        k: v.detach().cpu().clone() for k, v in ema.shadow.items()
                    }
                    best_state = raw
                else:
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
            if swapped:
                model.load_state_dict(raw)
                # keep ema shadow
        history.append(row)
        sched.step()
        log.info(
            "%s epoch %d/%d train_loss=%.4f val_acc=%s",
            stage_name,
            ep,
            epochs,
            row["train_loss"],
            f"{row.get('val_acc', float('nan')):.4f}" if "val_acc" in row else "n/a",
        )

    if ema is not None and best_ema_state is not None:
        model.load_state_dict(best_ema_state)
        raw_final = best_state
    elif best_state is not None:
        model.load_state_dict(best_state)
        raw_final = None
    else:
        raw_final = None
        if ema is not None:
            ema.copy_to(model)
            raw_final = None
    return {
        "history": history,
        "best_val_acc": best_val,
        "raw_state": raw_final,
        "used_ema": ema is not None,
    }


def needs_extended_loop(args: argparse.Namespace) -> bool:
    return any(
        [
            args.ema is not None,
            str(args.margin_loss).lower() not in ("", "none"),
            str(args.class_weight).lower() not in ("", "none"),
            args.awp is not None and float(args.awp) > 0,
            args.late_dropout is not None and float(args.late_dropout) > 0,
            args.logit_scale is not None,
        ]
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    install_vel2_patches()

    ap = argparse.ArgumentParser(description=__doc__)
    # --- train_fast parity ---
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--head", choices=("cosine", "linear"), default="cosine")
    ap.add_argument("--two-stage", action="store_true")
    ap.add_argument("--min-clips-pretrain", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--aug-strong", action="store_true")
    ap.add_argument("--aug-level", type=int, choices=(1, 2), default=None)
    ap.add_argument("--mixup-alpha", type=float, default=0.4)
    ap.add_argument("--cutmix-prob", type=float, default=0.5)
    ap.add_argument("--synth-manifest", type=Path, default=None)
    ap.add_argument("--synth-weight", type=float, default=0.5)
    ap.add_argument("--extra-manifest", type=Path, default=None)
    ap.add_argument("--extra-features-dir", type=Path, default=None)
    ap.add_argument("--samples-per-epoch", type=int, default=None)
    ap.add_argument("--lr-scale-with-batch", action="store_true")
    ap.add_argument("--source-balance", action="store_true")
    ap.add_argument("--source-max-share", type=float, default=DEFAULT_SOURCE_MAX_SHARE)
    ap.add_argument("--dann", action="store_true")
    ap.add_argument("--dann-weight", type=float, default=0.1)
    ap.add_argument(
        "--feature-set",
        choices=list(_EXTRA_SETS),
        default="base",
    )
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="gru")
    ap.add_argument("--phon-weight", type=float, default=0.0)
    ap.add_argument("--drop-list", type=Path, default=None)
    ap.add_argument("--aug-extra", type=str, default="")
    ap.add_argument("--degraded-manifest", type=Path, default=None)
    ap.add_argument("--degraded-weight", type=float, default=0.5)
    ap.add_argument("--data-on-gpu", type=str, default="auto")
    ap.add_argument("--cache-workers", type=int, default=8)
    # --- new knobs (default OFF) ---
    ap.add_argument("--ema", type=float, default=None, help="EMA decay; off if omitted.")
    ap.add_argument(
        "--margin-loss",
        choices=("none", "cosface", "arcface"),
        default="none",
    )
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument(
        "--logit-scale",
        type=float,
        default=None,
        help="Fixed cosine logit scale S (disables learned scale).",
    )
    ap.add_argument(
        "--class-weight",
        choices=("none", "inv", "effective"),
        default="none",
    )
    ap.add_argument("--beta", type=float, default=0.999, help="effective-number beta.")
    ap.add_argument(
        "--source-weights",
        type=str,
        default=None,
        help="e.g. hf_asl=0.25,wlasl=1,kaggle_asl_signs=1",
    )
    ap.add_argument("--init-backbone-from", type=Path, default=None, help="model.pt from a run with a DIFFERENT class list; copy every tensor whose name and shape match (backbone), leave the head fresh.")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="model.pt of a finished run with the same class list; fine-tune from its weights.")
    ap.add_argument("--awp", type=float, default=None, help="AWP eps; off if omitted.")
    ap.add_argument("--awp-start-epoch", type=int, default=5)
    ap.add_argument("--late-dropout", type=float, default=None)
    ap.add_argument("--late-dropout-epoch", type=int, default=20)
    ap.add_argument("--signer-balance", action="store_true")
    ap.add_argument("--subcenters", type=int, default=1, help="centres per class in the cosine head.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    set_seeds(args.seed)
    out_dir: Path = args.out_dir
    log = setup_logging(out_dir)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    log.info(
        "train_fast2 device=%s seed=%d feature_set=%s ema=%s margin_loss=%s "
        "class_weight=%s awp=%s late_dropout=%s signer_balance=%s source_weights=%s",
        device,
        args.seed,
        args.feature_set,
        args.ema,
        args.margin_loss,
        args.class_weight,
        args.awp,
        args.late_dropout,
        args.signer_balance,
        args.source_weights,
    )

    if args.aug_level is not None:
        aug_level = int(args.aug_level)
    elif args.aug_strong:
        aug_level = 1
    else:
        aug_level = 0
    if aug_level >= 2:
        log.error("train_fast2 does not implement aug-level 2")
        return 2

    clips_all = load_manifest(args.manifest)
    clips = filter_clips_with_features(clips_all, args.features_dir)
    drop_n = 0
    if args.drop_list is not None:
        drop_ids = load_drop_list(Path(args.drop_list))
        before = len(clips)
        clips = apply_drop_list(clips, drop_ids, train_only=True)
        drop_n = before - len(clips)

    manifest_paths: List[Optional[Path]] = [Path(args.manifest)]
    synth_n = 0
    if args.synth_manifest is not None:
        synth = filter_clips_with_features(
            load_manifest(args.synth_manifest), args.features_dir
        )
        before = len(clips)
        clips = merge_synth_train_only(clips, synth)
        synth_n = len(clips) - before
        manifest_paths.append(Path(args.synth_manifest))

    extra_n = 0
    if args.extra_manifest is not None:
        extra_feat_dir = (
            args.extra_features_dir
            if args.extra_features_dir is not None
            else args.features_dir
        )
        extra = filter_clips_with_features(
            load_manifest(args.extra_manifest), extra_feat_dir
        )
        before = len(clips)
        clips = merge_extra_train_only(clips, extra)
        extra_n = len(clips) - before
        manifest_paths.append(Path(args.extra_manifest))

    degraded_n = 0
    if args.degraded_manifest is not None:
        deg_path = Path(args.degraded_manifest)
        if not deg_path.is_file():
            log.error("--degraded-manifest missing: %s", deg_path)
            return 2
        deg_feat_dir = deg_path.parent / "features"
        if not deg_feat_dir.is_dir():
            deg_feat_dir = args.features_dir
        deg = filter_clips_with_features(load_manifest(deg_path), deg_feat_dir)
        before = len(clips)
        clips = merge_extra_train_only(clips, deg)
        degraded_n = len(clips) - before
        manifest_paths.append(deg_path)

    data_seed = int(args.data_seed) if args.data_seed is not None else int(args.seed)
    if args.limit is not None:
        clips = limit_clips(clips, args.limit, seed=data_seed)
    if not clips:
        log.error("no clips; abort")
        return 2

    classes, class_to_idx = build_class_index(clips)
    sources_list, source_to_idx = build_source_index(clips)
    train_counts = train_clip_counts(clips)
    feature_set = str(args.feature_set)
    feat_dim = fe.feat_dim_for(feature_set)
    arch = str(args.arch)
    lr_eff = float(args.lr)
    warmup_epochs = 0
    if args.lr_scale_with_batch:
        lr_eff = float(args.lr) * (float(args.batch_size) / 64.0)
        warmup_epochs = 2

    aug_extra = [s.strip() for s in str(args.aug_extra or "").split(",") if s.strip()]
    for name in aug_extra:
        if name not in AUG_EXTRA_CHOICES:
            log.error("unknown --aug-extra %r", name)
            return 2

    source_weights = parse_source_weights(args.source_weights)
    cache = build_or_load_cache(
        clips,
        class_to_idx,
        manifest_paths=manifest_paths,
        device=device,
        data_on_gpu=str(args.data_on_gpu),
        max_workers=int(args.cache_workers),
    )
    if cache.n == 0:
        log.error("empty cache")
        return 2

    # gru_large ignores --hidden/--embed-dim (build_model sets them).
    model = build_model(
        len(classes),
        head=args.head,
        hidden=args.hidden,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        feat_dim=feat_dim,
        arch=arch,
        subcenters=args.subcenters,
    ).to(device)
    n_params = count_parameters(model)
    log.info("model arch=%s params=%d feat_dim=%d", arch, n_params, feat_dim)
    if getattr(args, "init_backbone_from", None):
        ck = torch.load(args.init_backbone_from, map_location=device)
        own = model.state_dict()
        keep = {k: v for k, v in ck["state_dict"].items() if k in own and own[k].shape == v.shape}
        skipped = [k for k in ck["state_dict"] if k not in keep]
        model.load_state_dict(keep, strict=False)
        log.info("backbone initialised from %s: %d tensors copied, skipped %s", args.init_backbone_from, len(keep), skipped)
    if getattr(args, "init_from", None):
        ck = torch.load(args.init_from, map_location=device)
        if list(ck["classes"]) != list(classes):
            raise SystemExit("--init-from class list differs from this run")
        model.load_state_dict(ck["state_dict"])
        log.info("initialised from %s", args.init_from)

    if args.dann:
        log.warning("train_fast2: --dann ignored in extended path; use train_fast")
    if float(args.phon_weight) > 0:
        log.warning("train_fast2: --phon-weight ignored; use train_fast")

    loader_kw = dict(
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
        aug_level=aug_level,
        aug_extra=aug_extra or None,
        feature_set=feature_set,
        synth_weight=float(args.synth_weight) if args.synth_manifest is not None else 1.0,
        degraded_weight=float(args.degraded_weight) if degraded_n else 1.0,
        source_balance=bool(args.source_balance),
        source_max_share=float(args.source_max_share),
        samples_per_epoch=args.samples_per_epoch,
        source_weights=source_weights or None,
        signer_balance=bool(args.signer_balance),
    )

    cw = class_weight_vector(
        train_counts, classes, args.class_weight, beta=float(args.beta)
    )
    use_ext = needs_extended_loop(args)

    def _run_stage(allowed, epochs, lr, name):
        loaders = make_fast_loaders_ext(
            cache, clips, allowed_classes=allowed, **loader_kw
        )
        if "train" not in loaders:
            return None, loaders
        if use_ext:
            info = train_loop2(
                model,
                loaders,
                device,
                epochs=epochs,
                lr=lr,
                label_smoothing=args.label_smoothing,
                log=log,
                stage_name=name,
                class_weights=cw,
                margin_loss=args.margin_loss,
                margin=float(args.margin),
                logit_scale_fixed=(
                    float(args.logit_scale) if args.logit_scale is not None else None
                ),
                ema_decay=float(args.ema) if args.ema is not None else None,
                awp_eps=float(args.awp or 0.0),
                awp_start_epoch=int(args.awp_start_epoch),
                late_dropout=float(args.late_dropout or 0.0),
                late_dropout_epoch=int(args.late_dropout_epoch),
                seed=args.seed,
            )
        else:
            info = train_loop(
                model,
                loaders,
                device,
                epochs=epochs,
                lr=lr,
                label_smoothing=args.label_smoothing,
                log=log,
                stage_name=name,
                seed=args.seed,
                warmup_epochs=warmup_epochs,
            )
            info["raw_state"] = None
            info["used_ema"] = False
        return info, loaders

    t0 = time.time()
    stage_info: Dict[str, Any] = {}
    loaders: Dict[str, Any] = {}
    raw_state = None

    if args.two_stage:
        ge5 = [g for g in classes_with_min_train(clips, args.min_clips_pretrain) if g in class_to_idx]
        e1_done = 0
        if len(ge5) >= 2:
            info, loaders = _run_stage(ge5, max(1, args.epochs // 2), lr_eff, "stage1")
            if info is not None:
                stage_info["stage1"] = {k: v for k, v in info.items() if k != "raw_state"}
                e1_done = max(1, args.epochs // 2)
                if info.get("raw_state") is not None:
                    raw_state = info["raw_state"]
        e2 = max(1, args.epochs - e1_done)
        info, loaders = _run_stage(None, e2, lr_eff * 0.5, "stage2")
        if info is None:
            log.error("no train loader")
            return 2
        stage_info["stage2"] = {k: v for k, v in info.items() if k != "raw_state"}
        if info.get("raw_state") is not None:
            raw_state = info["raw_state"]
    else:
        info, loaders = _run_stage(None, args.epochs, lr_eff, "train")
        if info is None:
            log.error("no train loader")
            return 2
        stage_info["single"] = {k: v for k, v in info.items() if k != "raw_state"}
        raw_state = info.get("raw_state")

    # Temperature on final saved weights (EMA if used).
    temperature = 1.0
    scaler: Optional[TemperatureScaler] = None
    if "val" in loaders and len(loaders["val"].dataset) > 0:
        scaler = fit_temperature(model, loaders["val"], device)
        temperature = float(scaler.temperature.detach().cpu())
        log.info("fitted temperature on val: T=%.4f", temperature)

    metrics: Dict[str, Any] = {
        "norm_version": NORM_VERSION,
        "head": args.head,
        "temperature": temperature,
        "limit": args.limit,
        "epochs": args.epochs,
        "two_stage": bool(args.two_stage),
        "aug_level": aug_level,
        "arch": arch,
        "feature_set": feature_set,
        "feat_dim": feat_dim,
        "param_count": n_params,
        "seed": args.seed,
        "device": str(device),
        "fast_data": True,
        "train_fast2": True,
        "ema": args.ema,
        "margin_loss": args.margin_loss,
        "margin": float(args.margin) if args.margin_loss != "none" else None,
        "logit_scale": args.logit_scale,
        "class_weight": args.class_weight,
        "source_weights": source_weights or None,
        "signer_balance": bool(args.signer_balance),
        "awp": args.awp,
        "late_dropout": args.late_dropout,
        "drop_list_removed": drop_n,
        "synth_clips_merged": synth_n,
        "extra_clips_merged": extra_n,
        "degraded_clips_merged": degraded_n,
        "train_seconds": round(time.time() - t0, 2),
        "note": "train_fast2 single-knob variants; temperature on final weights.",
    }
    if "val" in loaders:
        metrics["val"] = evaluate_split(
            model, loaders["val"], device, classes, train_counts, scaler,
            min_clips=args.min_clips_pretrain,
        )
    if "test" in loaders and len(loaders["test"].dataset) > 0:
        metrics["test"] = evaluate_split(
            model, loaders["test"], device, classes, train_counts, scaler,
            min_clips=args.min_clips_pretrain,
        )
        doc = per_class_doc(
            metrics["test"]["per_class"],
            split="test",
            metric="top1_accuracy",
            extra={
                "top1": metrics["test"]["top1"],
                "top5": metrics["test"]["top5"],
            },
        )
        (out_dir / "per_class_accuracy.json").write_text(
            json.dumps(doc, indent=2) + "\n", encoding="utf-8"
        )

    # Save EMA (or final) as model.pt; keep raw as model_raw.pt when EMA used.
    if raw_state is not None and args.ema is not None:
        torch.save(
            {
                "state_dict": raw_state,
                "classes": classes,
                "note": "raw (non-EMA) weights",
            },
            out_dir / "model_raw.pt",
        )
        log.info("wrote model_raw.pt")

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
        "embed_dim": int(getattr(model, "embed_dim", args.embed_dim)),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "stage_info": {
            k: {
                kk: vv
                for kk, vv in v.items()
                if kk not in ("history", "raw_state")
            }
            | {"history_len": len(v.get("history", []))}
            for k, v in stage_info.items()
        },
        "train_fast2": True,
    }
    torch.save(payload, out_dir / "model.pt")
    log.info("wrote %s", out_dir / "model.pt")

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
        try:
            onnx_bench = benchmark_onnx_cpu(onnx_path, feat_dim=feat_dim)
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
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
