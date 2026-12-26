"""One-command driver for the common-words model.

(a) optionally rebuilds the common subset
(b) runs train.py with recommended flags (optionally N seeds)
(c) runs selective evaluation on the held-out-signer test split
(d) ONNX export is done inside train.py (PYTHONIOENCODING=utf-8)

When --seeds N > 1, trains into <name>_s42 .. <name>_s{41+N}, then evaluates
the ensemble (mean of per-member calibrated probabilities) into
<name>_ensemble/. --seeds 1 keeps the prior single-run layout (<name>/).

Smoke (do not launch a full training run from the agent):

  venv/Scripts/python.exe -m sign_to_speech.train.run_common \\
    --epochs 2 --limit 200 --name smoke_common
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"
DEFAULT_SYNTH = ROOT / "sign_to_speech" / "dataset" / "common" / "synth_common.json"
DEFAULT_RUNS = ROOT / "sign_to_speech" / "train" / "runs"


def _py() -> str:
    return sys.executable


def seed_list(n: int, start: int = 42) -> List[int]:
    n = max(1, int(n))
    return list(range(start, start + n))


def build_train_cmd(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    seed: int,
) -> List[str]:
    cmd = [
        _py(),
        "-m",
        "sign_to_speech.train.train",
        "--two-stage",
        "--aug-level",
        "1",
        "--synth-manifest",
        str(args.synth_manifest),
        "--synth-weight",
        str(args.synth_weight),
        "--source-balance",
        "--num-workers",
        str(args.num_workers),
        "--batch-size",
        str(args.batch_size),
        "--manifest",
        str(args.manifest),
        "--out-dir",
        str(out_dir),
        "--epochs",
        str(args.epochs),
        "--seed",
        str(seed),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
        # Pin clip subset across ensemble members so class inventories match.
        if int(getattr(args, "seeds", 1)) > 1:
            cmd.extend(["--data-seed", "42"])
    if args.device:
        cmd.extend(["--device", args.device])
    if args.skip_onnx:
        cmd.append("--skip-onnx")
    if args.extra_manifest is not None:
        cmd.extend(["--extra-manifest", str(args.extra_manifest)])
    if args.extra_features_dir is not None:
        cmd.extend(["--extra-features-dir", str(args.extra_features_dir)])
    if args.samples_per_epoch is not None:
        cmd.extend(["--samples-per-epoch", str(args.samples_per_epoch)])
    if args.lr_scale_with_batch:
        cmd.append("--lr-scale-with-batch")
    if args.dann:
        cmd.append("--dann")
    if getattr(args, "arch", None):
        cmd.extend(["--arch", str(args.arch)])
    if getattr(args, "feature_set", None):
        cmd.extend(["--feature-set", str(args.feature_set)])
    if getattr(args, "phon_weight", None) is not None and float(args.phon_weight) > 0:
        cmd.extend(["--phon-weight", str(args.phon_weight)])
    if getattr(args, "aug_extra", None):
        cmd.extend(["--aug-extra", str(args.aug_extra)])
    if getattr(args, "drop_list", None) is not None:
        cmd.extend(["--drop-list", str(args.drop_list)])
    if getattr(args, "degraded_manifest", None) is not None:
        cmd.extend(["--degraded-manifest", str(args.degraded_manifest)])
        if getattr(args, "degraded_weight", None) is not None:
            cmd.extend(["--degraded-weight", str(args.degraded_weight)])
    if getattr(args, "label_smoothing", None) is not None:
        cmd.extend(["--label-smoothing", str(args.label_smoothing)])
    if getattr(args, "dropout", None) is not None:
        cmd.extend(["--dropout", str(args.dropout)])
    return cmd


def build_subset_cmd(args: argparse.Namespace) -> List[str]:
    cmd = [
        _py(),
        "-m",
        "sign_to_speech.dataset.make_common_subset",
        "--n",
        str(args.n),
        "--out-dir",
        str(args.subset_out),
    ]
    if args.legacy_subset:
        cmd.append("--legacy")
    if args.exclude_file is not None:
        cmd.extend(["--exclude-file", str(args.exclude_file)])
    if args.include_file is not None:
        cmd.extend(["--include-file", str(args.include_file)])
    return cmd


def build_eval_cmd(
    args: argparse.Namespace,
    *,
    run_dirs: Sequence[Path],
    out_json: Optional[Path] = None,
) -> List[str]:
    cmd = [
        _py(),
        "-m",
        "sign_to_speech.train.eval_selective",
        "--manifest",
        str(args.manifest),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(min(args.num_workers, 2)),
        "--target-answered-accuracy",
        str(args.target_answered_accuracy),
    ]
    if len(run_dirs) == 1:
        cmd.extend(["--run-dir", str(run_dirs[0])])
    else:
        cmd.append("--runs")
        cmd.extend(str(p) for p in run_dirs)
    if out_json is not None:
        cmd.extend(["--out-json", str(out_json)])
    if args.device:
        cmd.extend(["--device", args.device])
    if getattr(args, "tta", None):
        cmd.extend(["--tta", str(args.tta)])
    return cmd


def write_ensemble_json(
    path: Path,
    *,
    name: str,
    member_dirs: Sequence[Path],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Browser-facing ensemble card: average calibrated probs; per-member T.

    Each member ONNX already divides by its own temperature (export bakes T in).
    The browser should softmax each member's logits, then average the
    probabilities (method=mean_calibrated_probs). Per-member temperatures are
    listed so non-ONNX paths can apply the same calibration.
    """
    members: List[Dict[str, Any]] = []
    for seed, run_dir in zip(seeds, member_dirs):
        payload: Dict[str, Any] = {}
        pt = run_dir / "model.pt"
        if pt.is_file():
            try:
                import torch

                payload = torch.load(pt, map_location="cpu", weights_only=False)
            except Exception:  # noqa: BLE001
                payload = {}
        temperature = float(payload.get("temperature", 1.0))
        onnx_name = "model.onnx"
        members.append(
            {
                "seed": int(seed),
                "run_dir": str(run_dir.as_posix()),
                "weights": "model.pt",
                "onnx": onnx_name if (run_dir / onnx_name).is_file() else None,
                "temperature": temperature,
            }
        )
    doc: Dict[str, Any] = {
        "version": 1,
        "name": name,
        "method": "mean_calibrated_probs",
        "temperature_mode": "per_member",
        "note": (
            "Ensemble averages calibrated class probabilities across members. "
            "Each member keeps the temperature fitted on its own val split during "
            "training (simpler than re-fitting one shared T on averaged logits). "
            "If using ONNX exports, temperature is already baked into each graph: "
            "softmax each member output, then mean the probability vectors."
        ),
        "members": members,
        "temperatures": [m["temperature"] for m in members],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", type=str, default="common", help="Run directory name under train/runs/")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="Passthrough to train.py for smoke tests.")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--synth-weight", type=float, default=0.5)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--synth-manifest", type=Path, default=DEFAULT_SYNTH)
    ap.add_argument("--extra-manifest", type=Path, default=None)
    ap.add_argument("--extra-features-dir", type=Path, default=None)
    ap.add_argument("--samples-per-epoch", type=int, default=None)
    ap.add_argument("--lr-scale-with-batch", action="store_true")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--dann", action="store_true", help="Optional; not in the default common recipe.")
    ap.add_argument("--arch", type=str, default="gru")
    ap.add_argument("--feature-set", type=str, default="base")
    ap.add_argument("--phon-weight", type=float, default=0.0)
    ap.add_argument("--aug-extra", type=str, default="")
    ap.add_argument("--drop-list", type=Path, default=None)
    ap.add_argument("--degraded-manifest", type=Path, default=None)
    ap.add_argument("--degraded-weight", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--tta", type=int, default=0, help="Passthrough to eval_selective --tta.")
    ap.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Train N models with seeds 42..; ensemble when N>1. Default 1 = single run.",
    )
    ap.add_argument(
        "--target-answered-accuracy",
        type=float,
        default=0.85,
        help="Passthrough to eval_selective abstain gate (default 0.85).",
    )
    ap.add_argument(
        "--rebuild-subset",
        action="store_true",
        help="Rebuild common manifests before training.",
    )
    ap.add_argument(
        "--subset-out",
        type=Path,
        default=ROOT / "sign_to_speech" / "dataset" / "common",
    )
    ap.add_argument("--n", type=int, default=300, help="Vocab size when rebuilding subset.")
    ap.add_argument("--legacy-subset", action="store_true")
    ap.add_argument("--exclude-file", type=Path, default=None)
    ap.add_argument("--include-file", type=Path, default=None)
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training a seed whose run dir already has metrics.json (resume after a crash).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands that would run and exit.",
    )
    ap.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip selective evaluation after training.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    seeds = seed_list(args.seeds)
    member_dirs: List[Path]
    if len(seeds) == 1:
        member_dirs = [Path(args.out_root) / args.name]
    else:
        member_dirs = [Path(args.out_root) / f"{args.name}_s{s}" for s in seeds]
    ensemble_dir = Path(args.out_root) / f"{args.name}_ensemble"

    cmds: List[List[str]] = []

    need_subset = args.rebuild_subset or (not Path(args.manifest).is_file())
    if need_subset:
        cmds.append(build_subset_cmd(args))
    for seed, out_dir in zip(seeds, member_dirs):
        cmds.append(build_train_cmd(args, out_dir, seed=seed))
    if not args.skip_eval:
        if len(member_dirs) == 1:
            cmds.append(build_eval_cmd(args, run_dirs=member_dirs))
        else:
            cmds.append(
                build_eval_cmd(
                    args,
                    run_dirs=member_dirs,
                    out_json=ensemble_dir / "selective_eval.json",
                )
            )

    print("=== common-words driver commands ===")
    for c in cmds:
        print(subprocess.list2cmdline(c))
    print("=== end ===")

    if args.dry_run:
        return 0

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    # Ensure repo root imports resolve the same way as -m invocations.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )

    for c in cmds:
        if args.skip_existing and "--out-dir" in c:
            od = Path(c[c.index("--out-dir") + 1])
            if (od / "metrics.json").is_file():
                print("skip (metrics.json exists):", od, flush=True)
                continue
        print("running:", subprocess.list2cmdline(c), flush=True)
        r = subprocess.run(c, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            print(f"command failed with exit {r.returncode}", file=sys.stderr)
            return int(r.returncode)

    if len(member_dirs) > 1:
        ens_path = ensemble_dir / "ensemble.json"
        write_ensemble_json(
            ens_path, name=args.name, member_dirs=member_dirs, seeds=seeds
        )
        print("wrote", ens_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
