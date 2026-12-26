"""Fast in-memory training entry point (same flags/outputs as train.py).

  venv/Scripts/python.exe -m sign_to_speech.train.train_fast ^
    --limit 200 --epochs 2 --device cpu ^
    --out-dir sign_to_speech/train/runs/fastdata_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.normalize import FEAT_DIM, NORM_VERSION, SEQ_LEN  # noqa: E402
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
from sign_to_speech.train.fast_data import (  # noqa: E402
    build_or_load_cache,
    make_fast_loaders,
)
from sign_to_speech.train.features_extra import FEATURE_SETS, feat_dim_for  # noqa: E402
from sign_to_speech.train.metrics import (  # noqa: E402
    fit_temperature,
    metrics_report,
    per_class_doc,
    collect_logits,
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
    DEFAULT_OUT,
    DEFAULT_PHON,
    evaluate_split,
    set_seeds,
    setup_logging,
    train_loop,
)

DEFAULT_FAST_OUT = Path(__file__).resolve().parent / "runs" / "fastdata_smoke"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FAST_OUT)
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
        help="RNG seed for --limit subsampling (default: same as --seed).",
    )
    ap.add_argument("--head", choices=("cosine", "linear"), default="cosine")
    ap.add_argument("--two-stage", action="store_true")
    ap.add_argument("--min-clips-pretrain", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Accepted for CLI parity with train.py; ignored (in-memory pipeline).",
    )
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
    ap.add_argument("--feature-set", choices=FEATURE_SETS, default="base")
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="gru")
    ap.add_argument("--phon-weight", type=float, default=0.0)
    ap.add_argument("--phon-labels", type=Path, default=DEFAULT_PHON)
    ap.add_argument("--drop-list", type=Path, default=None)
    ap.add_argument("--aug-extra", type=str, default="")
    ap.add_argument("--degraded-manifest", type=Path, default=None)
    ap.add_argument("--degraded-weight", type=float, default=0.5)
    ap.add_argument(
        "--data-on-gpu",
        type=str,
        default="auto",
        help="Place stacked features on GPU: auto|true|false (default auto).",
    )
    ap.add_argument(
        "--cache-workers",
        type=int,
        default=8,
        help="Thread workers for first-time npy load into cache.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    set_seeds(args.seed)
    out_dir: Path = args.out_dir
    log = setup_logging(out_dir)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    log.info(
        "fast_data device=%s torch=%s cuda=%s seed=%d norm=%s input=(%d,%d) data_on_gpu=%s",
        device, torch.__version__, torch.cuda.is_available(), args.seed,
        NORM_VERSION, SEQ_LEN, FEAT_DIM, args.data_on_gpu,
    )
    if device.type == "cuda":
        log.info("gpu=%s", torch.cuda.get_device_name(0))
    if args.num_workers:
        log.info("--num-workers=%d ignored (in-memory FastLoader)", args.num_workers)

    if args.aug_level is not None:
        aug_level = int(args.aug_level)
    elif args.aug_strong:
        aug_level = 1
    else:
        aug_level = 0
    if aug_level >= 2:
        log.error(
            "train_fast does not implement aug-level 2 (mixup/cutmix). "
            "Use sign_to_speech.train.train for level 2."
        )
        return 2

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

    manifest_paths: List[Optional[Path]] = [Path(args.manifest)]
    synth_n = 0
    if args.synth_manifest is not None:
        synth_all = load_manifest(args.synth_manifest)
        synth = filter_clips_with_features(synth_all, args.features_dir)
        before = len(clips)
        clips = merge_synth_train_only(clips, synth)
        synth_n = len(clips) - before
        manifest_paths.append(Path(args.synth_manifest))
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
        manifest_paths.append(Path(args.extra_manifest))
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
        deg_feat_dir = deg_path.parent / "features"
        if not deg_feat_dir.is_dir():
            deg_feat_dir = args.features_dir
        deg = filter_clips_with_features(deg_all, deg_feat_dir)
        before = len(clips)
        clips = merge_extra_train_only(clips, deg)
        degraded_n = len(clips) - before
        manifest_paths.append(deg_path)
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

    mixup_alpha = 0.0
    cutmix_prob = 0.0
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
        "classes=%d train_glosses=%d aug_level=%d source_balance=%s dann=%s "
        "samples_per_epoch=%s lr=%.6g arch=%s feature_set=%s feat_dim=%d aug_extra=%s",
        len(classes), len(train_counts), aug_level,
        bool(args.source_balance), bool(args.dann),
        args.samples_per_epoch, lr_eff, arch, feature_set, feat_dim, aug_extra,
    )

    t_cache = time.time()
    cache = build_or_load_cache(
        clips,
        class_to_idx,
        manifest_paths=manifest_paths,
        device=device,
        data_on_gpu=str(args.data_on_gpu),
        max_workers=int(args.cache_workers),
    )
    log.info(
        "cache ready key=%s n=%d on_gpu=%s in %.2fs counts=%s",
        cache.cache_key, cache.n, cache.on_gpu, time.time() - t_cache, cache.load_counts,
    )
    if cache.n == 0:
        log.error("no valid feature tensors after load; abort")
        return 2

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
                "DANN enabled: num_sources=%d dann_weight=%.3f",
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
            "phon multi-task weight=%.3f attrs=%s",
            phon_w, list(phon_doc["num_classes"].keys()),
        )

    t0 = time.time()
    stage_info: Dict[str, Any] = {}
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
        ge5 = [g for g in ge5 if g in class_to_idx]
        log.info(
            "stage1 pretrain on %d classes with >=%d train clips",
            len(ge5), args.min_clips_pretrain,
        )
        e1_done = 0
        if len(ge5) >= 2:
            loaders1 = make_fast_loaders(cache, allowed_classes=ge5, **loader_kw)
            if "train" in loaders1:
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

        loaders2 = make_fast_loaders(cache, allowed_classes=None, **loader_kw)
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
        loaders = make_fast_loaders(cache, **loader_kw)
        if "train" not in loaders:
            log.error("no train split")
            return 2
        stage_info["single"] = train_loop(
            model, loaders, device, epochs=args.epochs, lr=lr_eff,
            label_smoothing=args.label_smoothing, log=log, stage_name="train",
            **train_kw,
        )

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
        "mixup_alpha": None,
        "cutmix_prob": None,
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
        "fast_data": True,
        "data_on_gpu": cache.on_gpu,
        "cache_key": cache.cache_key,
        "train_seconds": round(time.time() - t0, 2),
        "note": "Hyperparameters and temperature fitted without the test split. fast_data pipeline.",
    }

    if "val" in loaders:
        metrics["val"] = evaluate_split(
            model, loaders["val"], device, classes, train_counts, scaler,
            min_clips=args.min_clips_pretrain,
        )
        log.info(
            "val top1=%.4f top5=%.4f top1_ge5=%.4f by_source=%s",
            metrics["val"]["top1"], metrics["val"]["top5"],
            metrics["val"]["top1_classes_ge5_train"],
            {k: round(v["top1"], 4) for k, v in metrics["val"].get("by_source", {}).items()},
        )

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
            k: {kk: vv for kk, vv in v.items() if kk != "history"}
            | {"history_len": len(v.get("history", []))}
            for k, v in stage_info.items()
        },
    }
    if source_head is not None:
        payload["source_head_state_dict"] = source_head.state_dict()
    if phon_heads is not None:
        payload["phon_heads_state_dict"] = phon_heads.state_dict()
    torch.save(payload, weights_path)
    log.info("wrote %s (%.1f KB)", weights_path, weights_path.stat().st_size / 1024)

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
