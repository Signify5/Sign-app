"""Overnight bake-off driver for common-300 experiments (YAML-free).

Runs experiments back-to-back (or --parallel 2). Resumable: skips runs whose
result JSON already exists. Selection uses VALIDATION only.

Smoke (the only agent-executable mode):

  venv/Scripts/python.exe -m sign_to_speech.train.bakeoff --smoke --dry-run
  venv/Scripts/python.exe -m sign_to_speech.train.bakeoff --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json"
DEFAULT_SYNTH = ROOT / "sign_to_speech" / "dataset" / "common" / "synth_common.json"
DEFAULT_EXTRA = ROOT / "sign_to_speech" / "dataset" / "common" / "extra_kaggle_common.json"
DEFAULT_EXTRA_FEAT = ROOT / "sign_to_speech" / "landmarks" / "features_kaggle"
DEFAULT_OUT = ROOT / "sign_to_speech" / "train" / "runs" / "bakeoff"


@dataclass
class Experiment:
    name: str
    arch: str = "gru"
    feature_set: str = "base"
    phon_weight: float = 0.0
    aug_extra: str = ""
    label_smoothing: Optional[float] = None
    dropout: Optional[float] = None
    seeds: int = 1
    tta: int = 0
    # Dynamic: filled by driver after earlier experiments.
    depends_on_best_of: Sequence[str] = field(default_factory=tuple)
    note: str = ""


def experiment_list() -> List[Experiment]:
    return [
        Experiment("01_gru_base", arch="gru", feature_set="base", note="control"),
        Experiment("02_gru_vel", arch="gru", feature_set="vel"),
        Experiment("03_gru_vel_geo", arch="gru", feature_set="vel_geo"),
        Experiment("04_tcn_vel_geo", arch="tcn", feature_set="vel_geo"),
        Experiment("05_transformer_vel_geo", arch="transformer", feature_set="vel_geo"),
        Experiment("06_gru_large_vel_geo", arch="gru_large", feature_set="vel_geo"),
        Experiment(
            "07_gru_vel_geo_phon",
            arch="gru",
            feature_set="vel_geo",
            phon_weight=0.3,
        ),
        Experiment(
            "08_best_arch_phon",
            arch="gru",  # overwritten by best of 02-06
            feature_set="vel_geo",
            phon_weight=0.3,
            depends_on_best_of=(
                "02_gru_vel",
                "03_gru_vel_geo",
                "04_tcn_vel_geo",
                "05_transformer_vel_geo",
                "06_gru_large_vel_geo",
            ),
            note="best of 2-6 by val top1 + phon 0.3",
        ),
        Experiment(
            "09_gru_vel_geo_aug_geom",
            arch="gru",
            feature_set="vel_geo",
            aug_extra="hand_swap,small_rot,speed",
        ),
        Experiment(
            "10_gru_vel_geo_aug_noise",
            arch="gru",
            feature_set="vel_geo",
            aug_extra="frame_drop,hand_dropout,joint_noise",
        ),
        Experiment(
            "11_gru_vel_geo_smooth_drop",
            arch="gru",
            feature_set="vel_geo",
            label_smoothing=0.2,
            dropout=0.4,
        ),
        Experiment(
            "12_best_ensemble_tta",
            arch="gru",
            feature_set="vel_geo",
            seeds=3,
            tta=5,
            depends_on_best_of=(
                "01_gru_base",
                "02_gru_vel",
                "03_gru_vel_geo",
                "04_tcn_vel_geo",
                "05_transformer_vel_geo",
                "06_gru_large_vel_geo",
                "07_gru_vel_geo_phon",
                "08_best_arch_phon",
                "09_gru_vel_geo_aug_geom",
                "10_gru_vel_geo_aug_noise",
                "11_gru_vel_geo_smooth_drop",
            ),
            note="best config x3 seeds + eval --tta 5",
        ),
    ]


def result_path(out_root: Path, name: str) -> Path:
    return out_root / name / "bakeoff_result.json"


def _py() -> str:
    return sys.executable


def build_cmds(
    exp: Experiment,
    *,
    out_root: Path,
    args: argparse.Namespace,
) -> List[List[str]]:
    seeds = list(range(42, 42 + max(1, int(exp.seeds))))
    cmds: List[List[str]] = []
    member_dirs = []
    for seed in seeds:
        if len(seeds) == 1:
            out_dir = out_root / exp.name
        else:
            out_dir = out_root / f"{exp.name}_s{seed}"
        member_dirs.append(out_dir)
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
            "0.5",
            "--source-balance",
            "--manifest",
            str(args.manifest),
            "--out-dir",
            str(out_dir),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--seed",
            str(seed),
            "--arch",
            exp.arch,
            "--feature-set",
            exp.feature_set,
            "--device",
            str(args.device),
        ]
        if args.extra_manifest is not None and Path(args.extra_manifest).is_file():
            cmd.extend(["--extra-manifest", str(args.extra_manifest)])
            if args.extra_features_dir is not None:
                cmd.extend(["--extra-features-dir", str(args.extra_features_dir)])
        if exp.phon_weight > 0:
            cmd.extend(["--phon-weight", str(exp.phon_weight)])
        if exp.aug_extra:
            cmd.extend(["--aug-extra", exp.aug_extra])
        if exp.label_smoothing is not None:
            cmd.extend(["--label-smoothing", str(exp.label_smoothing)])
        if exp.dropout is not None:
            cmd.extend(["--dropout", str(exp.dropout)])
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
            if len(seeds) > 1:
                cmd.extend(["--data-seed", "42"])
        if args.skip_onnx:
            cmd.append("--skip-onnx")
        cmds.append(cmd)

    # Eval
    eval_cmd = [
        _py(),
        "-m",
        "sign_to_speech.train.eval_selective",
        "--manifest",
        str(args.manifest),
        "--batch-size",
        str(min(int(args.batch_size), 128)),
        "--num-workers",
        str(min(int(args.num_workers), 2)),
        "--device",
        str(args.device),
        "--target-answered-accuracy",
        "0.85",
    ]
    if len(member_dirs) == 1:
        eval_cmd.extend(["--run-dir", str(member_dirs[0])])
        eval_out = member_dirs[0] / "selective_eval.json"
    else:
        eval_cmd.append("--runs")
        eval_cmd.extend(str(p) for p in member_dirs)
        ens = out_root / f"{exp.name}_ensemble"
        eval_out = ens / "selective_eval.json"
        eval_cmd.extend(["--out-json", str(eval_out)])
    if exp.tta and exp.tta > 1:
        eval_cmd.extend(["--tta", str(exp.tta)])
    cmds.append(eval_cmd)
    return cmds


def _read_val_top1(run_dir: Path) -> Optional[float]:
    for name in ("metrics.json", "bakeoff_result.json", "selective_eval.json"):
        p = run_dir / name
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        if "val_top1" in doc:
            return float(doc["val_top1"])
        if "val" in doc and isinstance(doc["val"], dict) and "top1" in doc["val"]:
            return float(doc["val"]["top1"])
        if name == "selective_eval.json":
            v = doc.get("val") or {}
            c = (v.get("coverage_100") or {}).get("top1")
            if c is not None:
                return float(c)
    return None


def _summarize_after(
    exp: Experiment,
    out_root: Path,
    train_seconds: float,
) -> Dict[str, Any]:
    if exp.seeds > 1:
        run_dir = out_root / f"{exp.name}_ensemble"
        member = out_root / f"{exp.name}_s42"
    else:
        run_dir = out_root / exp.name
        member = run_dir
    metrics = {}
    mp = member / "metrics.json"
    if mp.is_file():
        metrics = json.loads(mp.read_text(encoding="utf-8"))
    sel = {}
    sp = run_dir / "selective_eval.json"
    if not sp.is_file():
        sp = member / "selective_eval.json"
    if sp.is_file():
        sel = json.loads(sp.read_text(encoding="utf-8"))
    val_top1 = None
    if "val" in metrics and isinstance(metrics["val"], dict):
        val_top1 = metrics["val"].get("top1")
    test_top1 = test_top5 = None
    by_source = None
    selective = None
    if "test" in metrics and isinstance(metrics["test"], dict):
        test_top1 = metrics["test"].get("top1")
        test_top5 = metrics["test"].get("top5")
        by_source = metrics["test"].get("by_source")
    if sel:
        t = sel.get("test") or {}
        c100 = t.get("coverage_100") or {}
        test_top1 = c100.get("top1", test_top1)
        test_top5 = c100.get("top5", test_top5)
        selective = t.get("test_at_val_chosen_threshold")
        v = sel.get("val") or {}
        if val_top1 is None:
            val_top1 = (v.get("coverage_100") or {}).get("top1")
    epochs = int(metrics.get("epochs") or 1)
    sec_per_epoch = train_seconds / max(epochs, 1)
    return {
        "name": exp.name,
        "arch": exp.arch,
        "feature_set": exp.feature_set,
        "phon_weight": exp.phon_weight,
        "aug_extra": exp.aug_extra or None,
        "label_smoothing": exp.label_smoothing,
        "dropout": exp.dropout,
        "seeds": exp.seeds,
        "tta": exp.tta,
        "val_top1": val_top1,
        "test_top1": test_top1,
        "test_top5": test_top5,
        "per_source_test": by_source,
        "selective_at_85": selective,
        "param_count": metrics.get("param_count"),
        "seconds_per_epoch": sec_per_epoch,
        "train_seconds": train_seconds,
        "note": exp.note,
    }


def write_reports(out_root: Path, results: Sequence[Dict[str, Any]]) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "bakeoff_results.json").write_text(
        json.dumps({"version": 1, "results": list(results)}, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Bake-off report",
        "",
        "Selection uses VALIDATION only; test is reported once per experiment.",
        "",
        "| name | arch | feats | val top1 | test top1 | test top5 | params | s/epoch |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        def fmt(x):
            return "-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))

        lines.append(
            f"| {r['name']} | {r['arch']} | {r['feature_set']} | "
            f"{fmt(r.get('val_top1'))} | {fmt(r.get('test_top1'))} | "
            f"{fmt(r.get('test_top5'))} | {fmt(r.get('param_count'))} | "
            f"{fmt(r.get('seconds_per_epoch'))} |"
        )
    lines.append("")
    (out_root / "bakeoff_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_dynamic(exp: Experiment, results_by_name: Dict[str, Dict[str, Any]]) -> Experiment:
    if not exp.depends_on_best_of:
        return exp
    best_name = None
    best_val = -1.0
    for n in exp.depends_on_best_of:
        r = results_by_name.get(n)
        if not r or r.get("val_top1") is None:
            continue
        if float(r["val_top1"]) > best_val:
            best_val = float(r["val_top1"])
            best_name = n
    if best_name is None:
        return exp
    donor = results_by_name[best_name]
    exp = Experiment(**{**asdict(exp), "arch": donor["arch"], "feature_set": donor["feature_set"]})
    # For ensemble (12), also copy phon/aug/smoothing from best overall.
    if exp.name.startswith("12_"):
        exp.phon_weight = float(donor.get("phon_weight") or 0.0)
        exp.aug_extra = donor.get("aug_extra") or ""
        exp.label_smoothing = donor.get("label_smoothing")
        exp.dropout = donor.get("dropout")
        exp.note = f"cloned from {best_name} (val={best_val:.4f}) + seeds/tta"
    else:
        exp.note = f"arch/feats from {best_name} (val={best_val:.4f}) + phon"
    return exp


def run_one(
    exp: Experiment,
    *,
    out_root: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rp = result_path(out_root, exp.name)
    if rp.is_file() and not args.force:
        print(f"skip existing {rp}")
        return json.loads(rp.read_text(encoding="utf-8"))
    cmds = build_cmds(exp, out_root=out_root, args=args)
    if args.dry_run:
        for c in cmds:
            print(subprocess.list2cmdline(c))
        return {"name": exp.name, "dry_run": True, **asdict(exp)}

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    t0 = time.time()
    for c in cmds:
        print("running:", subprocess.list2cmdline(c), flush=True)
        r = subprocess.run(c, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            raise RuntimeError(f"{exp.name} failed: {subprocess.list2cmdline(c)}")
    train_seconds = time.time() - t0
    summary = _summarize_after(exp, out_root, train_seconds)
    out_dir = out_root / exp.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--synth-manifest", type=Path, default=DEFAULT_SYNTH)
    ap.add_argument("--extra-manifest", type=Path, default=DEFAULT_EXTRA)
    ap.add_argument("--extra-features-dir", type=Path, default=DEFAULT_EXTRA_FEAT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true", default=True)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Override to --limit 200 --epochs 1 --device cpu --num-workers 0",
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.smoke:
        args.limit = 200 if args.limit is None else args.limit
        args.epochs = 1
        args.device = "cpu"
        args.num_workers = 0
        args.skip_onnx = True

    exps = experiment_list()
    if args.only:
        exps = [e for e in exps if e.name == args.only]
        if not exps:
            print(f"unknown --only {args.only}", file=sys.stderr)
            return 2

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results_by_name: Dict[str, Dict[str, Any]] = {}
    # Load prior results for resume / dynamic deps.
    for e in experiment_list():
        rp = result_path(out_root, e.name)
        if rp.is_file():
            results_by_name[e.name] = json.loads(rp.read_text(encoding="utf-8"))

    # Experiments with depends_on must run sequentially after deps.
    pending = list(exps)
    while pending:
        ready: List[Experiment] = []
        blocked: List[Experiment] = []
        for e in pending:
            deps = list(e.depends_on_best_of)
            if deps and not all(d in results_by_name for d in deps):
                # If those deps are not in this --only set and missing, skip dynamic.
                if args.only:
                    ready.append(e)
                else:
                    blocked.append(e)
            else:
                ready.append(resolve_dynamic(e, results_by_name))
        if not ready:
            # Force progress on blocked (missing deps).
            ready = [resolve_dynamic(blocked[0], results_by_name)]
            blocked = blocked[1:]

        batch = ready if int(args.parallel) <= 1 else ready[: int(args.parallel)]
        # Never parallelize dynamic-dependent with its deps unresolved in same batch.
        batch = [batch[0]] if any(x.depends_on_best_of for x in batch) and len(batch) > 1 else batch

        if args.dry_run and args.smoke:
            for e in batch:
                print(f"=== {e.name} arch={e.arch} feats={e.feature_set} ===")
                run_one(e, out_root=out_root, args=args)
            pending = [e for e in pending if e.name not in {b.name for b in batch}]
            # Mark dry results so depends resolve.
            for b in batch:
                results_by_name[b.name] = {
                    "name": b.name,
                    "arch": b.arch,
                    "feature_set": b.feature_set,
                    "val_top1": 0.0,
                    "phon_weight": b.phon_weight,
                    "aug_extra": b.aug_extra,
                    "label_smoothing": b.label_smoothing,
                    "dropout": b.dropout,
                }
            continue

        if int(args.parallel) > 1 and len(batch) > 1 and not args.dry_run:
            with ThreadPoolExecutor(max_workers=int(args.parallel)) as ex:
                futs = {
                    ex.submit(run_one, e, out_root=out_root, args=args): e for e in batch
                }
                for fut in as_completed(futs):
                    e = futs[fut]
                    summary = fut.result()
                    results_by_name[e.name] = summary
                    write_reports(out_root, [results_by_name[x.name] for x in experiment_list() if x.name in results_by_name])
        else:
            for e in batch:
                print(f"=== {e.name} arch={e.arch} feats={e.feature_set} ===")
                summary = run_one(e, out_root=out_root, args=args)
                results_by_name[e.name] = summary
                write_reports(
                    out_root,
                    [
                        results_by_name[x.name]
                        for x in experiment_list()
                        if x.name in results_by_name
                    ],
                )

        pending = [e for e in pending if e.name not in {b.name for b in batch}]

    write_reports(
        out_root,
        [results_by_name[x.name] for x in experiment_list() if x.name in results_by_name],
    )
    print("wrote", out_root / "bakeoff_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
