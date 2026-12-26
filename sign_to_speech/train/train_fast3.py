"""Orig-domain knobs on top of train_fast2. New file only; defaults match train_fast2.

Three knobs, each off unless the flag is passed:

  --group-dro ETA       two-group DRO (orig = wlasl+ms_asl vs everything else).
                        ETA is the exponentiated-gradient step (try 0.01).
                        Weight decay is raised to 1e-3 while this is on
                        (Sagawa et al. need regularization or DRO collapses to ERM).
  --orig-margin M       CosFace margin on wlasl and ms_asl rows only.
  --samegloss-mix P     With probability P, replace an embedding by a mix with
                        another batch row of the same gloss and a different source.

  venv/Scripts/python.exe -m sign_to_speech.train.train_fast3 ^
    --limit 200 --epochs 2 --device cpu --skip-onnx ^
    --group-dro 0.01 ^
    --out-dir sign_to_speech/train/runs/next_smoke/fast3_groupdro
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sign_to_speech.train import train_fast2 as tf2
from sign_to_speech.train.train import _build_scheduler

ORIG_SOURCES = ("wlasl", "ms_asl")
_ORIG_LOOP = tf2.train_loop2
_ORIG_NEEDS = tf2.needs_extended_loop


def orig_mask(sources: Sequence[str], device: torch.device) -> torch.Tensor:
    flags = [1 if str(s) in ORIG_SOURCES else 0 for s in sources]
    return torch.tensor(flags, dtype=torch.bool, device=device)


def apply_orig_margin(
    logits: torch.Tensor,
    y: torch.Tensor,
    sources: Sequence[str],
    margin: float,
    logit_scale: float,
) -> torch.Tensor:
    """Subtract M from the target cosine of orig rows only. Other rows stay put.

    logits are assumed to be scale * cosine, matching the cosine head.
    """
    m = float(margin)
    if m <= 0.0 or not sources:
        return logits
    mask = orig_mask(sources, logits.device)
    if not bool(mask.any()):
        return logits
    scale = max(float(logit_scale), 1e-6)
    idx = torch.arange(logits.shape[0], device=logits.device)[mask]
    delta = torch.zeros_like(logits)
    delta[idx, y[idx]] = m * scale
    return logits - delta


def plan_samegloss_mix(
    y: torch.Tensor,
    sources: Sequence[str],
    prob: float,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pairs (i, j, lam) with the same label and a different source.

    lam is in [0.6, 0.9] so the anchor row keeps most of its embedding.
    Empty tensors when nothing is mixed.
    """
    p = float(prob)
    empty = (
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, dtype=torch.float32),
    )
    if p <= 0.0 or y.numel() < 2:
        return empty
    y_list = [int(v) for v in y.detach().cpu().tolist()]
    buckets: Dict[int, List[Tuple[int, str]]] = {}
    for i, (yi, src) in enumerate(zip(y_list, sources)):
        buckets.setdefault(yi, []).append((i, str(src)))
    ii: List[int] = []
    jj: List[int] = []
    lams: List[float] = []
    for i, (yi, src) in enumerate(zip(y_list, sources)):
        if float(torch.rand((), generator=gen).item()) >= p:
            continue
        cands = [j for j, sj in buckets[yi] if j != i and sj != src]
        if not cands:
            continue
        pick = int(torch.randint(0, len(cands), (), generator=gen).item())
        lam = 0.6 + 0.3 * float(torch.rand((), generator=gen).item())
        ii.append(i)
        jj.append(cands[pick])
        lams.append(lam)
    if not ii:
        return empty
    return (
        torch.tensor(ii, dtype=torch.long),
        torch.tensor(jj, dtype=torch.long),
        torch.tensor(lams, dtype=torch.float32),
    )


def apply_pair_mix(
    emb: torch.Tensor,
    ii: torch.Tensor,
    jj: torch.Tensor,
    lam: torch.Tensor,
) -> torch.Tensor:
    """emb[i] <- lam * emb[i] + (1-lam) * emb[j] for each pair. Grad flows to both."""
    if ii.numel() == 0:
        return emb
    ii = ii.to(emb.device)
    jj = jj.to(emb.device)
    lam_c = lam.to(device=emb.device, dtype=emb.dtype).unsqueeze(1)
    mixed = lam_c * emb.index_select(0, ii) + (1.0 - lam_c) * emb.index_select(0, jj)
    acc = torch.index_copy(torch.zeros_like(emb), 0, ii, mixed)
    ones = torch.ones(ii.shape[0], 1, device=emb.device, dtype=emb.dtype)
    mask = torch.index_copy(torch.zeros(emb.shape[0], 1, device=emb.device, dtype=emb.dtype), 0, ii, ones)
    return torch.where(mask > 0, acc, emb)


def logits_from_embedding(model: nn.Module, emb: torch.Tensor) -> torch.Tensor:
    head = getattr(model, "head_type", "cosine")
    if head == "cosine":
        emb_n = F.normalize(emb, dim=-1)
        w_n = F.normalize(model.weight, dim=-1)
        scale = model.logit_scale.clamp(min=1e-2)
        return scale * (emb_n @ w_n.t())
    return model.fc(emb)


def group_ids_from_sources(sources: Sequence[str], device: torch.device) -> torch.Tensor:
    """0 = orig (wlasl, ms_asl), 1 = everything else."""
    ids = [0 if str(s) in ORIG_SOURCES else 1 for s in sources]
    return torch.tensor(ids, dtype=torch.long, device=device)


def dro_loss(
    per: torch.Tensor,
    group_ids: torch.Tensor,
    q: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """Weighted sum of per-group mean losses. Updates q in place (no grad).

    q is length 2. Groups missing from the batch are left unchanged and are
    not part of this step's renormalized weights.
    """
    terms: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []
    seen: Dict[int, torch.Tensor] = {}
    for g in range(int(q.numel())):
        mask = group_ids == g
        if not bool(mask.any()):
            continue
        lg = per[mask].mean()
        terms.append(lg)
        weights.append(q[g].detach())
        seen[g] = lg.detach()
    if not terms:
        return per.mean()
    w = torch.stack(weights)
    w = w / w.sum().clamp_min(1e-12)
    loss = torch.stack(terms)
    out = (w * loss).sum()
    if float(eta) > 0.0 and seen:
        with torch.no_grad():
            for g, lg in seen.items():
                step = torch.clamp(float(eta) * lg, max=5.0)
                q[g] = q[g] * torch.exp(step)
            q.clamp_(min=1e-4)
            q /= q.sum().clamp_min(1e-12)
    return out


def _logit_scale_value(model: nn.Module, fixed: Optional[float]) -> float:
    if fixed is not None:
        return float(fixed)
    if hasattr(model, "logit_scale"):
        return float(model.logit_scale.detach().clamp(min=1e-2))
    return 1.0


def _forward_logits(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    sources: Sequence[str],
    *,
    samegloss_prob: float,
    gen: torch.Generator,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    make_plan: bool = True,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int]:
    """Return logits, the mix plan (so AWP can reuse it), and how many rows mixed."""
    use_plan = plan
    if make_plan:
        if samegloss_prob > 0.0:
            use_plan = plan_samegloss_mix(y, sources, samegloss_prob, gen)
        else:
            use_plan = None
    n_mix = 0 if use_plan is None else int(use_plan[0].numel())
    if use_plan is not None and n_mix > 0:
        emb = model.encode(x)
        emb = apply_pair_mix(emb, use_plan[0], use_plan[1], use_plan[2])
        return logits_from_embedding(model, emb), use_plan, n_mix
    logits, _emb = model(x)
    return logits, use_plan, 0


def train_loop3(
    model: nn.Module,
    loaders: Dict[str, Any],
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    label_smoothing: float,
    log: logging.Logger,
    stage_name: str,
    knobs: "Knobs",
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
    """train_loop2 plus orig-domain knobs. Scheduler matches train.train_loop (no warmup)."""
    if logit_scale_fixed is not None and hasattr(model, "logit_scale"):
        with torch.no_grad():
            model.logit_scale.fill_(float(logit_scale_fixed))
        model.logit_scale.requires_grad_(False)

    head = getattr(model, "head_type", "cosine")
    if knobs.orig_margin > 0.0 and head != "cosine":
        log.warning("orig-margin ignored: head is %s, not cosine", head)

    wd = 1e-3 if knobs.group_dro > 0.0 else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = _build_scheduler(opt, epochs=epochs, warmup_epochs=0)
    ema = tf2.ModelEMA(model, ema_decay) if ema_decay is not None else None
    history: List[Dict[str, float]] = []
    best_val = -1.0
    best_state = None
    best_ema_state = None
    cw = class_weights.to(device) if class_weights is not None else None
    base_dropouts = [
        (m, float(m.p)) for m in model.modules() if isinstance(m, nn.Dropout)
    ]
    q = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 17)
    mix_rows = 0
    log.info(
        "%s train_fast3 group_dro=%s wd=%s orig_margin=%s samegloss_mix=%s",
        stage_name,
        knobs.group_dro if knobs.group_dro > 0 else None,
        wd,
        knobs.orig_margin if knobs.orig_margin > 0 else None,
        knobs.samegloss_mix if knobs.samegloss_mix > 0 else None,
    )

    for ep in range(1, epochs + 1):
        if late_dropout > 0 and ep >= int(late_dropout_epoch):
            tf2._set_dropout_p(model, late_dropout)
        elif base_dropouts:
            for mod, p0 in base_dropouts:
                mod.p = p0

        model.train()
        total_loss = 0.0
        n = 0
        correct = 0
        for x, y, _g, sources in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            logits, plan, n_mix = _forward_logits(
                model,
                x,
                y,
                sources,
                samegloss_prob=knobs.samegloss_mix,
                gen=gen,
            )
            mix_rows += n_mix
            scale = _logit_scale_value(model, logit_scale_fixed)
            logits_m = tf2.apply_margin_to_logits(
                logits, y, kind=margin_loss, margin=margin, logit_scale=scale
            )
            if knobs.orig_margin > 0.0 and head == "cosine":
                logits_m = apply_orig_margin(
                    logits_m, y, sources, knobs.orig_margin, scale
                )
            per = F.cross_entropy(
                logits_m, y, weight=cw, label_smoothing=label_smoothing, reduction="none"
            )
            if knobs.group_dro > 0.0:
                gids = group_ids_from_sources(sources, device)
                loss = dro_loss(per, gids, q, knobs.group_dro)
            else:
                loss = per.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if awp_eps > 0 and ep >= int(awp_start_epoch):
                backup = tf2._awp_perturb(model, awp_eps)
                logits2, _plan2, _n2 = _forward_logits(
                    model,
                    x,
                    y,
                    sources,
                    samegloss_prob=knobs.samegloss_mix,
                    gen=gen,
                    plan=plan,
                    make_plan=False,
                )
                scale2 = _logit_scale_value(model, logit_scale_fixed)
                logits2_m = tf2.apply_margin_to_logits(
                    logits2, y, kind=margin_loss, margin=margin, logit_scale=scale2
                )
                if knobs.orig_margin > 0.0 and head == "cosine":
                    logits2_m = apply_orig_margin(
                        logits2_m, y, sources, knobs.orig_margin, scale2
                    )
                per2 = F.cross_entropy(
                    logits2_m,
                    y,
                    weight=cw,
                    label_smoothing=label_smoothing,
                    reduction="none",
                )
                if knobs.group_dro > 0.0:
                    loss2 = dro_loss(per2, group_ids_from_sources(sources, device), q, eta=0.0)
                else:
                    loss2 = per2.mean()
                opt.zero_grad(set_to_none=True)
                loss2.backward()
                tf2._awp_restore(model, backup)
                loss = loss2
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            total_loss += float(loss.item()) * y.size(0)
            n += y.size(0)
            correct += int((logits.argmax(-1) == y).sum().item())
        row: Dict[str, float] = {
            "epoch": ep,
            "train_loss": total_loss / max(n, 1),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        if knobs.group_dro > 0.0:
            row["q_orig"] = float(q[0].detach().cpu())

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
        sched.step()
        log.info(
            "%s epoch %d/%d train_loss=%.4f train_acc=%.4f val_acc=%s q_orig=%s",
            stage_name,
            ep,
            epochs,
            row["train_loss"],
            correct / max(n, 1),
            f"{row['val_acc']:.4f}" if "val_acc" in row else "n/a",
            f"{row['q_orig']:.3f}" if "q_orig" in row else "n/a",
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
    knobs.stats["mix_rows"] = int(knobs.stats.get("mix_rows", 0)) + int(mix_rows)
    if knobs.group_dro > 0.0:
        knobs.stats["q_orig"] = float(q[0].detach().cpu())
        knobs.stats["q_rest"] = float(q[1].detach().cpu())
    knobs.stats["weight_decay"] = wd
    return {
        "history": history,
        "best_val_acc": best_val,
        "raw_state": raw_final,
        "used_ema": ema is not None,
    }


class Knobs:
    def __init__(self, group_dro: float, orig_margin: float, samegloss_mix: float) -> None:
        self.group_dro = float(group_dro)
        self.orig_margin = float(orig_margin)
        self.samegloss_mix = float(samegloss_mix)
        self.stats: Dict[str, Any] = {"mix_rows": 0}

    def enabled(self) -> bool:
        return self.group_dro > 0.0 or self.orig_margin > 0.0 or self.samegloss_mix > 0.0


def _split_argv(argv: Sequence[str]) -> Tuple[Knobs, List[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--group-dro", type=float, default=0.0)
    ap.add_argument("--orig-margin", type=float, default=0.0)
    ap.add_argument("--samegloss-mix", type=float, default=0.0)
    extra, rest = ap.parse_known_args(list(argv))
    knobs = Knobs(
        group_dro=float(extra.group_dro or 0.0),
        orig_margin=float(extra.orig_margin or 0.0),
        samegloss_mix=float(extra.samegloss_mix or 0.0),
    )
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
    doc["train_fast3"] = True
    doc["group_dro"] = knobs.group_dro if knobs.group_dro > 0 else None
    doc["orig_margin"] = knobs.orig_margin if knobs.orig_margin > 0 else None
    doc["samegloss_mix"] = knobs.samegloss_mix if knobs.samegloss_mix > 0 else None
    doc["group_dro_q_orig"] = knobs.stats.get("q_orig")
    doc["samegloss_mix_rows"] = int(knobs.stats.get("mix_rows", 0))
    doc["train_fast3_weight_decay"] = knobs.stats.get("weight_decay")
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv) if argv is not None else None
    if args is None:
        import sys
        args = sys.argv[1:]
    knobs, rest = _split_argv(args)
    out_dir = _out_dir_from_rest(rest)

    def _loop(*a: Any, **k: Any) -> Dict[str, Any]:
        k["knobs"] = knobs
        return train_loop3(*a, **k)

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
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
