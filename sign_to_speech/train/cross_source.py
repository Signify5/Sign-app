"""Cross-source evaluation for lexical models (Section 4d).

Given a trained run dir and a manifest, evaluate on clips from one `source`
(restricted to classes the model knows). Useful for:

  - train on WLASL+Signbank, test on hf_asl
  - train including hf_asl, test on held-out WLASL signers (use train.py test
    metrics / this script with --source wlasl --split test)

Commands (from repo root):

  # Eval a run on a random 5k-clip sample of hf_asl (known classes only):
  venv/Scripts/python.exe -m sign_to_speech.train.cross_source ^
    --run-dir sign_to_speech/train/runs/A12 ^
    --manifest sign_to_speech/dataset/lexical_manifest.json ^
    --source hf_asl --sample 5000 --out sign_to_speech/train/runs/A12/cross_hf_asl.json

  # Eval on all Signbank clips the model knows:
  venv/Scripts/python.exe -m sign_to_speech.train.cross_source ^
    --run-dir sign_to_speech/train/runs/A12 ^
    --source signbank

  # Reverse check: sample WLASL train clips (style of the training domain):
  venv/Scripts/python.exe -m sign_to_speech.train.cross_source ^
    --run-dir sign_to_speech/train/runs/A12 ^
    --source wlasl --split train --sample 5000

Notes:
  - Only clips with existing feature .npy files are evaluated.
  - Classes not in the checkpoint are dropped (reported as skipped_unknown_class).
  - Does not tune anything; report-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sign_to_speech.landmarks.normalize import FEAT_DIM, NORM_VERSION, SEQ_LEN  # noqa: E402
from sign_to_speech.train.data import (  # noqa: E402
    DEFAULT_FEATURES,
    DEFAULT_MANIFEST,
    LandmarkDataset,
    filter_clips_with_features,
    load_manifest,
)
from sign_to_speech.train.metrics import collect_logits, topk_accuracy  # noqa: E402
from sign_to_speech.train.model import TemperatureScaler, build_model  # noqa: E402
from sign_to_speech.train.train import _collate  # noqa: E402


def _load_checkpoint(run_dir: Path, device: torch.device):
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes: List[str] = list(ckpt["classes"])
    class_to_idx: Dict[str, int] = dict(ckpt["class_to_idx"])
    head = str(ckpt.get("head") or "cosine")
    temperature = float(ckpt.get("temperature") or 1.0)
    args = ckpt.get("args") or {}
    model = build_model(
        len(classes),
        head=head,
        hidden=int(args.get("hidden") or 128),
        embed_dim=int(args.get("embed_dim") or 128),
        dropout=float(args.get("dropout") or 0.3),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = TemperatureScaler(temperature).to(device)
    # Freeze T (already fitted); used only for calibrated logits.
    for p in scaler.parameters():
        p.requires_grad_(False)
    return model, scaler, classes, class_to_idx, temperature, ckpt


def _sample_clips(clips: Sequence[dict], sample: Optional[int], seed: int) -> List[dict]:
    if sample is None or sample >= len(clips):
        return list(clips)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(clips), size=int(sample), replace=False)
    return [clips[int(i)] for i in idx]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="Trained run dir with model.pt")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--source", type=str, required=True, help="Clip source to evaluate (wlasl|signbank|hf_asl|...)")
    ap.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional split filter (train|val|test). Default: all splits for that source.",
    )
    ap.add_argument("--sample", type=int, default=None, help="Random sample size (e.g. 5000).")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, scaler, classes, class_to_idx, temperature, ckpt = _load_checkpoint(
        args.run_dir, device
    )
    known = set(classes)

    all_clips = load_manifest(args.manifest)
    matched = [
        c for c in all_clips
        if str(c.get("source") or "") == args.source
        and (args.split is None or c.get("split") == args.split)
    ]
    with_feat = filter_clips_with_features(matched, args.features_dir)
    known_clips = [c for c in with_feat if c.get("gloss") in known]
    skipped_unknown = len(with_feat) - len(known_clips)
    eval_clips = _sample_clips(known_clips, args.sample, seed=args.seed)

    report: Dict[str, Any] = {
        "run_dir": str(args.run_dir).replace("\\", "/"),
        "manifest": str(args.manifest).replace("\\", "/"),
        "source": args.source,
        "split": args.split,
        "sample": args.sample,
        "seed": args.seed,
        "norm_version": ckpt.get("norm_version") or NORM_VERSION,
        "temperature": temperature,
        "num_model_classes": len(classes),
        "num_source_clips_manifest": len(matched),
        "num_with_features": len(with_feat),
        "skipped_unknown_class": skipped_unknown,
        "num_eval": len(eval_clips),
        "input_shape": [SEQ_LEN, FEAT_DIM],
        "device": str(device),
    }

    if not eval_clips:
        report["error"] = "no_eval_clips"
        report["top1"] = None
        report["top5"] = None
        text = json.dumps(report, indent=2) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        print(text)
        return 2

    ds = LandmarkDataset(eval_clips, class_to_idx, augment=False, seed=args.seed)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate
    )
    logits, y, glosses, sources = collect_logits(model, loader, device, scaler=scaler)
    k5 = min(5, logits.shape[1])
    report["top1"] = topk_accuracy(logits, y, 1)
    report["top5"] = topk_accuracy(logits, y, k5)
    report["num_examples"] = int(len(y))
    # Per-gloss rollup for debugging domain shift.
    from collections import defaultdict

    correct_by: Dict[str, int] = defaultdict(int)
    n_by: Dict[str, int] = defaultdict(int)
    pred = np.argmax(logits, axis=1)
    for g, yi, pi in zip(glosses, y.tolist(), pred.tolist()):
        n_by[g] += 1
        if yi == pi:
            correct_by[g] += 1
    report["num_glosses_eval"] = len(n_by)
    report["mean_per_class_top1"] = float(
        np.mean([correct_by[g] / n_by[g] for g in n_by]) if n_by else float("nan")
    )

    text = json.dumps(report, indent=2) + "\n"
    out_path = args.out or (args.run_dir / f"cross_source_{args.source}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
