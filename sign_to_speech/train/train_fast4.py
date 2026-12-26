"""Loss knobs on top of train_fast2. New file only; defaults match train_fast2.

Three knobs, each off unless the flag is passed. Stack on the current best
recipe (strict drop list, wlasl=3, ms_asl=3, CosFace 0.15, scale 24). One knob
per run.

  --orig-hardneg W   On wlasl and ms_asl rows, add W * softplus(logit_hard - logit_true)
                     using the pre-margin logits. The hard class is the strongest
                     wrong class. Starts at epoch epochs//2 of each stage so early
                     epochs stay plain CosFace (CurricularFace: hard mining too
                     early hurts). W=0.5 is the first test.
  --focal-gamma G    Replace smoothed CE with hard-label focal loss
                     -(1-pt)^G * log(pt) on the margin logits (Lin et al.;
                     Mukhoti et al. use this for calibration). G=2 is the first
                     test. This also turns label smoothing off; that effect is
                     the separate --label-smoothing 0 run.
  --rdrop A          Two dropout forwards. Task loss is their mean. Add
                     A * 0.5 * (KL(p1||p2) + KL(p2||p1)) on the raw logits.
                     A=0.5 is the first test. About 2x step time.

  --seq-mixup A         Mix pairs of input sequences and their labels with a
                     Beta(A, A) weight.
  --phon-weight W       Auxiliary ASL-LEX heads on the embedding (labels from
                     --phon-labels), training only; adds W * mean CE.

  venv/Scripts/python.exe -m sign_to_speech.train.train_fast4 ^
    --limit 200 --epochs 2 --device cpu --skip-onnx ^
    --orig-hardneg 0.5 ^
    --out-dir sign_to_speech/train/runs/next_smoke/fast4_hardneg
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sign_to_speech.train import train_fast2 as tf2
from sign_to_speech.train.model import PhonologicalHeads

ORIG_SOURCES = ("wlasl", "ms_asl")
_ORIG_LOOP = tf2.train_loop2
_ORIG_NEEDS = tf2.needs_extended_loop
CKPT_DIR: Optional[Path] = None
DEFAULT_PHON = Path(__file__).resolve().parents[1] / "dataset" / "phon_labels.json"


def orig_mask(sources: Sequence[str], device: torch.device) -> torch.Tensor:
    flags = [1 if str(s) in ORIG_SOURCES else 0 for s in sources]
    return torch.tensor(flags, dtype=torch.bool, device=device)


def focal_nll(logits: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    """Per-row focal loss. Gamma 0 is plain NLL. Grad flows through pt."""
    log_pt = F.log_softmax(logits, dim=-1).gather(1, y[:, None]).squeeze(1)
    pt = log_pt.exp().clamp(0.0, 1.0)
    weight = (1.0 - pt).clamp(min=0.0).pow(float(gamma))
    return -(weight * log_pt)


def task_nll(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    margin_loss: str,
    margin: float,
    logit_scale: float,
    label_smoothing: float,
    class_weights: Optional[torch.Tensor],
    focal_gamma: float,
) -> torch.Tensor:
    """Mean task loss on one forward. Focal replaces smoothed CE when gamma > 0."""
    logits_m = tf2.apply_margin_to_logits(
        logits, y, kind=margin_loss, margin=margin, logit_scale=logit_scale
    )
    if float(focal_gamma) > 0.0:
        per = focal_nll(logits_m, y, float(focal_gamma))
        if class_weights is not None:
            per = per * class_weights[y]
        return per.mean()
    return F.cross_entropy(
        logits_m, y, weight=class_weights, label_smoothing=float(label_smoothing)
    )


def orig_hardneg_term(
    logits: torch.Tensor,
    y: torch.Tensor,
    sources: Sequence[str],
    weight: float,
) -> Tuple[torch.Tensor, int]:
    """W * mean softplus(hard - true) over orig rows. Zero when W is 0 or no orig rows.

    logits are pre-margin. The hard index is the argmax of the other classes.
    """
    w = float(weight)
    if w <= 0.0 or logits.size(-1) < 2 or not sources:
        return logits.new_zeros(()), 0
    mask = orig_mask(sources, logits.device)
    n = int(mask.sum().item())
    if n == 0:
        return logits.new_zeros(()), 0
    z = logits[mask]
    yy = y[mask]
    very_neg = torch.full(
        (z.size(0), 1),
        torch.finfo(z.dtype).min / 4,
        device=z.device,
        dtype=z.dtype,
    )
    filled = z.scatter(1, yy[:, None], very_neg)
    hard = filled.max(dim=1).values
    true = z.gather(1, yy[:, None]).squeeze(1)
    return w * F.softplus(hard - true).mean(), n


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """0.5 * (KL(p_a||p_b) + KL(p_b||p_a)), batch-mean, on raw logits."""
    log_a = F.log_softmax(logits_a, dim=-1)
    log_b = F.log_softmax(logits_b, dim=-1)
    p_a = log_a.exp()
    p_b = log_b.exp()
    kl_ab = (p_a * (log_a - log_b)).sum(dim=-1).mean()
    kl_ba = (p_b * (log_b - log_a)).sum(dim=-1).mean()
    return 0.5 * (kl_ab + kl_ba)


def _logit_scale_value(model: nn.Module, fixed: Optional[float]) -> float:
    if fixed is not None:
        return float(fixed)
    if hasattr(model, "logit_scale"):
        return float(model.logit_scale.detach().clamp(min=1e-2))
    return 1.0


class Knobs:
    def __init__(self, orig_hardneg: float, focal_gamma: float, rdrop: float, bf16: bool = False,
                 ckpt: bool = False, plateau: bool = False, patience: int = 5,
                 delta: float = 0.002, decay_epochs: int = 8) -> None:
        self.bf16 = bool(bf16)
        self.ckpt = bool(ckpt)
        self.plateau = bool(plateau)
        self.patience = int(patience)
        self.delta = float(delta)
        self.decay_epochs = max(1, int(decay_epochs))
        self.orig_hardneg = float(orig_hardneg)
        self.focal_gamma = float(focal_gamma)
        self.rdrop = float(rdrop)
        self.distill_dirs: List[str] = []
        self.distill_alpha = 0.5
        self.distill_temp = 2.0
        self.teachers: Optional[List[nn.Module]] = None
        self.seq_mixup = 0.0
        self.phon_weight = 0.0
        self.phon_labels = DEFAULT_PHON
        self.phon_heads: Optional[nn.Module] = None
        self.phon_map: Dict[str, Dict[str, int]] = {}
        self.stats: Dict[str, Any] = {"hardneg_rows": 0, "rdrop_steps": 0}

    def enabled(self) -> bool:
        return (self.orig_hardneg > 0.0 or self.focal_gamma > 0.0 or self.rdrop > 0.0 or self.bf16
                or self.ckpt or self.plateau or bool(self.distill_dirs)
                or self.seq_mixup > 0.0 or self.phon_weight > 0.0)


def _kd_mix(loss: torch.Tensor, logits_a: torch.Tensor, x: torch.Tensor, knobs: "Knobs") -> torch.Tensor:
    """Online ensemble distillation: (1-a)*task loss + a*T^2*KL(teacher avg || student)."""
    if knobs.teachers is None:
        from sign_to_speech.train.eval_selective import load_run

        ts = []
        for d in knobs.distill_dirs:
            m = load_run(Path(d), x.device)[0]
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            ts.append(m)
        knobs.teachers = ts
    T = float(knobs.distill_temp)
    with torch.no_grad():
        pt = torch.stack([F.softmax(t(x)[0] / T, dim=-1) for t in knobs.teachers], 0).mean(0)
    kl = F.kl_div(F.log_softmax(logits_a / T, dim=-1), pt, reduction="batchmean") * (T * T)
    a = float(knobs.distill_alpha)
    return (1.0 - a) * loss + a * kl


def _init_phon(knobs: "Knobs", model: nn.Module, device: torch.device) -> None:
    """Create the ASL-LEX heads once; later stages reuse them."""
    if knobs.phon_heads is not None:
        return
    doc = json.loads(Path(knobs.phon_labels).read_text(encoding="utf-8"))
    knobs.phon_map = doc["labels"]
    knobs.phon_heads = PhonologicalHeads(int(model.embed_dim), doc["num_classes"]).to(device)


def phon_term(knobs: "Knobs", emb: torch.Tensor, glosses: Sequence[str]) -> torch.Tensor:
    """Mean CE over the attributes that have at least one labelled row (-1 = unlabelled)."""
    losses = []
    for attr, logits in knobs.phon_heads(emb).items():
        t = torch.tensor([int(knobs.phon_map.get(g, {}).get(attr, -1)) for g in glosses], device=emb.device)
        if bool((t >= 0).any()):
            losses.append(F.cross_entropy(logits, t, ignore_index=-1))
    return torch.stack(losses).mean() if losses else emb.new_zeros(())


def _batch_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    sources: Sequence[str],
    *,
    knobs: Knobs,
    epoch: int,
    epochs: int,
    margin_loss: str,
    margin: float,
    scale: float,
    label_smoothing: float,
    class_weights: Optional[torch.Tensor],
    glosses: Sequence[str] = (),
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Return loss, first-pass raw logits (for train acc), and orig rows used by hardneg."""
    y2, lam = y, 1.0
    if knobs.seq_mixup > 0.0:
        lam = float(torch.distributions.Beta(knobs.seq_mixup, knobs.seq_mixup).sample())
        perm = torch.randperm(x.size(0), device=x.device)
        x, y2 = lam * x + (1.0 - lam) * x[perm], y[perm]

    def _task(logits: torch.Tensor) -> torch.Tensor:
        def _nll(target: torch.Tensor) -> torch.Tensor:
            return task_nll(
                logits,
                target,
                margin_loss=margin_loss,
                margin=margin,
                logit_scale=scale,
                label_smoothing=label_smoothing,
                class_weights=class_weights,
                focal_gamma=knobs.focal_gamma,
            )

        if lam >= 1.0:
            return _nll(y)
        return lam * _nll(y) + (1.0 - lam) * _nll(y2)

    logits_a, emb = model(x)
    loss = _task(logits_a)
    n_hn = 0
    hn_on = knobs.orig_hardneg > 0.0 and int(epoch) >= max(1, int(epochs) // 2)
    if hn_on:
        extra, n_hn = orig_hardneg_term(logits_a, y, sources, knobs.orig_hardneg)
        loss = loss + extra
    if knobs.rdrop > 0.0:
        logits_b, _emb_b = model(x)
        loss = 0.5 * (loss + _task(logits_b)) + float(knobs.rdrop) * symmetric_kl(logits_a, logits_b)
    if knobs.phon_heads is not None:
        term = phon_term(knobs, emb, glosses)
        if lam < 1.0:  # both source clips keep their own attributes
            term = lam * term + (1.0 - lam) * phon_term(knobs, emb, [glosses[i] for i in perm.tolist()])
        loss = loss + float(knobs.phon_weight) * term
    if knobs.distill_dirs:
        loss = _kd_mix(loss, logits_a, x, knobs)
    return loss, logits_a, n_hn


def _save_ckpt(path: Path, obj: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_loop4(
    model: nn.Module,
    loaders: Dict[str, Any],
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    label_smoothing: float,
    log: logging.Logger,
    stage_name: str,
    knobs: Knobs,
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
    """train_loop2 plus the three knobs. Scheduler and weight decay match train_loop2."""
    if knobs.bf16:
        _orig_fwd = model.forward

        def _fwd_bf16(*a: Any, **k: Any) -> Any:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = _orig_fwd(*a, **k)
            return tuple(o.float() if torch.is_tensor(o) else o for o in out)

        model.forward = _fwd_bf16  # type: ignore[assignment]
        log.info("%s bf16 autocast ON", stage_name)
    del seed  # dropout noise is the torch RNG; the data seed is set by the caller
    if logit_scale_fixed is not None and hasattr(model, "logit_scale"):
        with torch.no_grad():
            model.logit_scale.fill_(float(logit_scale_fixed))
        model.logit_scale.requires_grad_(False)

    params = list(model.parameters())
    if knobs.phon_weight > 0.0:
        _init_phon(knobs, model, device)
        params += list(knobs.phon_heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ema = tf2.ModelEMA(model, ema_decay) if ema_decay is not None else None
    history: List[Dict[str, float]] = []
    best_val = -1.0
    best_state = None
    best_ema_state = None
    cw = class_weights.to(device) if class_weights is not None else None
    base_dropouts = [
        (m, float(m.p)) for m in model.modules() if isinstance(m, nn.Dropout)
    ]
    hn_start = max(1, int(epochs) // 2)
    log.info(
        "%s train_fast4 orig_hardneg=%s hardneg_start_epoch=%s focal_gamma=%s rdrop=%s",
        stage_name,
        knobs.orig_hardneg if knobs.orig_hardneg > 0 else None,
        hn_start if knobs.orig_hardneg > 0 else None,
        knobs.focal_gamma if knobs.focal_gamma > 0 else None,
        knobs.rdrop if knobs.rdrop > 0 else None,
    )
    if knobs.focal_gamma > 0.0 and float(label_smoothing) > 0.0:
        log.info("%s focal loss replaces label smoothing %.3f", stage_name, label_smoothing)

    base_lr = float(lr)
    pl = {"phase": "hold", "best": -1.0, "since": 0, "k": 0}
    start_ep = 1
    ck_path = (CKPT_DIR / f"ckpt_{stage_name}.pt") if (knobs.ckpt and CKPT_DIR is not None) else None
    if ck_path is not None and ck_path.is_file():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("done"):
            log.info("%s resumed: stage already finished (checkpoint), skipping", stage_name)
            return ck["result"]
        if knobs.phon_heads is not None:
            knobs.phon_heads.load_state_dict(ck["phon"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        history = ck["history"]
        best_val = ck["best_val"]
        best_state = ck["best_state"]
        best_ema_state = ck["best_ema_state"]
        pl = ck["pl"]
        start_ep = int(ck["epoch"]) + 1
        log.info("%s resumed from checkpoint after epoch %d", stage_name, start_ep - 1)
    if knobs.plateau:
        log.info("%s plateau schedule: hold lr until val_acc stalls %d epochs (delta %.4f), then cosine decay over %d epochs; cap %d",
                 stage_name, knobs.patience, knobs.delta, knobs.decay_epochs, epochs)

    for ep in range(start_ep, epochs + 1):
        if knobs.plateau:
            if pl["phase"] == "hold":
                lr_now = base_lr
            else:
                lr_now = base_lr * max(0.02, 0.5 * (1.0 + math.cos(math.pi * pl["k"] / knobs.decay_epochs)))
            for g in opt.param_groups:
                g["lr"] = lr_now
        if late_dropout > 0 and ep >= int(late_dropout_epoch):
            tf2._set_dropout_p(model, late_dropout)
        elif base_dropouts:
            for mod, p0 in base_dropouts:
                mod.p = p0

        model.train()
        total_loss = 0.0
        n = 0
        correct = 0
        for x, y, glosses, sources in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            scale = _logit_scale_value(model, logit_scale_fixed)
            loss, logits_a, n_hn = _batch_loss(
                model,
                x,
                y,
                sources,
                knobs=knobs,
                epoch=ep,
                epochs=epochs,
                margin_loss=margin_loss,
                margin=margin,
                scale=scale,
                label_smoothing=label_smoothing,
                class_weights=cw,
                glosses=glosses,
            )
            knobs.stats["hardneg_rows"] = int(knobs.stats.get("hardneg_rows", 0)) + int(n_hn)
            if knobs.rdrop > 0.0:
                knobs.stats["rdrop_steps"] = int(knobs.stats.get("rdrop_steps", 0)) + 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if awp_eps > 0 and ep >= int(awp_start_epoch):
                backup = tf2._awp_perturb(model, awp_eps)
                loss2, _logits2, n_hn2 = _batch_loss(
                    model,
                    x,
                    y,
                    sources,
                    knobs=knobs,
                    epoch=ep,
                    epochs=epochs,
                    margin_loss=margin_loss,
                    margin=margin,
                    scale=_logit_scale_value(model, logit_scale_fixed),
                    label_smoothing=label_smoothing,
                    class_weights=cw,
                    glosses=glosses,
                )
                knobs.stats["hardneg_rows"] = int(knobs.stats.get("hardneg_rows", 0)) + int(n_hn2)
                opt.zero_grad(set_to_none=True)
                loss2.backward()
                tf2._awp_restore(model, backup)
                loss = loss2
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            total_loss += float(loss.detach().item()) * y.size(0)
            n += y.size(0)
            correct += int((logits_a.detach().argmax(-1) == y).sum().item())
        row: Dict[str, float] = {
            "epoch": ep,
            "train_loss": total_loss / max(n, 1),
            "train_acc": correct / max(n, 1),
            "lr": float(opt.param_groups[0]["lr"]),
        }

        if "val" in loaders:
            swapped = False
            raw = None
            if ema is not None:
                raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ema.copy_to(model)
                swapped = True
            model.eval()
            vcorrect = 0
            vn = 0
            vloss = 0.0
            with torch.no_grad():
                for x, y, _g, _s in loaders["val"]:
                    x = x.to(device)
                    y = y.to(device)
                    logits, _ = model(x)
                    vloss += float(F.cross_entropy(logits, y).item()) * y.size(0)
                    vcorrect += int((logits.argmax(-1) == y).sum().item())
                    vn += y.size(0)
            val_acc = vcorrect / max(vn, 1)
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
            if swapped and raw is not None:
                model.load_state_dict(raw)
        history.append(row)
        stop_stage = False
        if knobs.plateau:
            if pl["phase"] == "hold":
                va = row.get("val_acc")
                if va is not None:
                    if va > pl["best"] + knobs.delta:
                        pl["best"] = va
                        pl["since"] = 0
                    else:
                        pl["since"] += 1
                if pl["since"] >= knobs.patience or ep >= epochs - knobs.decay_epochs:
                    pl["phase"] = "decay"
                    pl["k"] = 0
                    log.info("%s plateau reached at epoch %d, decaying over %d epochs", stage_name, ep, knobs.decay_epochs)
            else:
                pl["k"] += 1
                if pl["k"] >= knobs.decay_epochs:
                    stop_stage = True
        else:
            sched.step()
        log.info(
            "%s epoch %d/%d train_loss=%.4f train_acc=%.4f val_acc=%s",
            stage_name,
            ep,
            epochs,
            row["train_loss"],
            row["train_acc"],
            f"{row['val_acc']:.4f}" if "val_acc" in row else "n/a",
        )
        if ck_path is not None and not stop_stage:
            _save_ckpt(ck_path, {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "phon": (knobs.phon_heads.state_dict() if knobs.phon_heads is not None else None),
                "ema": ({k: v.detach().cpu() for k, v in ema.shadow.items()} if ema is not None else None),
                "history": history, "best_val": best_val, "best_state": best_state,
                "best_ema_state": best_ema_state, "pl": pl, "epoch": ep, "done": False,
            })
        if stop_stage:
            log.info("%s plateau schedule finished at epoch %d of cap %d", stage_name, ep, epochs)
            break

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
    result = {
        "history": history,
        "best_val_acc": best_val,
        "raw_state": raw_final,
        "used_ema": ema is not None,
    }
    if ck_path is not None:
        _save_ckpt(ck_path, {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                             "done": True, "result": result})
    return result


def _split_argv(argv: Sequence[str]) -> Tuple[Knobs, List[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--orig-hardneg", type=float, default=0.0)
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--rdrop", type=float, default=0.0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--ckpt", action="store_true", help="per-epoch checkpoints in out-dir; resume if present")
    ap.add_argument("--lr-plateau", action="store_true", help="hold lr until val stalls, then cosine-decay and stop")
    ap.add_argument("--plateau-patience", type=int, default=5)
    ap.add_argument("--plateau-delta", type=float, default=0.002)
    ap.add_argument("--plateau-decay", type=int, default=8)
    ap.add_argument("--distill-from", type=str, default="", help="comma list of run dirs (teachers)")
    ap.add_argument("--distill-alpha", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--seq-mixup", type=float, default=0.0)
    ap.add_argument("--phon-weight", type=float, default=0.0)
    ap.add_argument("--phon-labels", type=Path, default=DEFAULT_PHON)
    extra, rest = ap.parse_known_args(list(argv))
    knobs = Knobs(
        orig_hardneg=float(extra.orig_hardneg or 0.0),
        focal_gamma=float(extra.focal_gamma or 0.0),
        rdrop=float(extra.rdrop or 0.0),
        bf16=bool(extra.bf16),
        ckpt=bool(extra.ckpt),
        plateau=bool(extra.lr_plateau),
        patience=int(extra.plateau_patience),
        delta=float(extra.plateau_delta),
        decay_epochs=int(extra.plateau_decay),
    )
    knobs.distill_dirs = [s.strip() for s in str(extra.distill_from or "").split(",") if s.strip()]
    knobs.distill_alpha = float(extra.distill_alpha)
    knobs.distill_temp = float(extra.distill_temp)
    knobs.seq_mixup = float(extra.seq_mixup)
    knobs.phon_weight = float(extra.phon_weight)
    knobs.phon_labels = extra.phon_labels
    return knobs, rest


def _out_dir_from_rest(rest: Sequence[str]) -> Path:
    if "--out-dir" in rest:
        i = list(rest).index("--out-dir")
        if i + 1 < len(rest):
            return Path(rest[i + 1])
    return tf2.DEFAULT_OUT


def _annotate_metrics(out_dir: Path, knobs: Knobs) -> None:
    path = out_dir / "metrics.json"
    if not path.is_file():
        return
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["train_fast4"] = True
    doc["orig_hardneg"] = knobs.orig_hardneg if knobs.orig_hardneg > 0 else None
    doc["focal_gamma"] = knobs.focal_gamma if knobs.focal_gamma > 0 else None
    doc["rdrop"] = knobs.rdrop if knobs.rdrop > 0 else None
    doc["bf16"] = knobs.bf16
    doc["seq_mixup"] = knobs.seq_mixup or None
    doc["phon_weight"] = knobs.phon_weight or None
    doc["lr_plateau"] = knobs.plateau
    if knobs.plateau:
        doc["plateau"] = {"patience": knobs.patience, "delta": knobs.delta, "decay_epochs": knobs.decay_epochs}
    doc["focal_replaces_smoothing"] = bool(knobs.focal_gamma > 0.0)
    doc["hardneg_rows"] = int(knobs.stats.get("hardneg_rows", 0))
    doc["rdrop_steps"] = int(knobs.stats.get("rdrop_steps", 0))
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv) if argv is not None else None
    if args is None:
        import sys

        args = sys.argv[1:]
    knobs, rest = _split_argv(args)
    out_dir = _out_dir_from_rest(rest)
    global CKPT_DIR
    CKPT_DIR = out_dir

    def _loop(*a: Any, **k: Any) -> Dict[str, Any]:
        k["knobs"] = knobs
        return train_loop4(*a, **k)

    def _needs(_args: argparse.Namespace) -> bool:
        return True

    try:
        if knobs.enabled():
            tf2.train_loop2 = _loop  # type: ignore[assignment]
            tf2.needs_extended_loop = _needs  # type: ignore[assignment]
        rc = tf2.main(rest)
    finally:
        tf2.train_loop2 = _ORIG_LOOP
        tf2.needs_extended_loop = _ORIG_NEEDS
    if rc == 0:
        _annotate_metrics(out_dir, knobs)
        for f in out_dir.glob("ckpt_*.pt"):
            try:
                f.unlink()
            except OSError:
                pass
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
