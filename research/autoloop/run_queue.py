"""Sequential, resumable experiment queue. Trains each entry (single seed), evaluates it with
eval_selective on the 741 hold-out manifest, appends a result row, and writes a ranked summary.
Selection uses VAL numbers; test is reported only.

  venv\\Scripts\\python.exe research/autoloop/run_queue.py --queue research/autoloop/queue.json
Re-run any time: finished entries are skipped, failed ones are retried once per invocation.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "venv/Scripts/python.exe")
D = "sign_to_speech/dataset/common741"
RUNS = ROOT / "sign_to_speech/train/runs"
HOLD_MARK = RUNS / "h741_eval.log"

BASE = [
    "--two-stage", "--aug-level", "1",
    "--synth-manifest", f"{D}/synth_common741.json", "--synth-weight", "0.5",
    "--source-balance", "--manifest", f"{D}/lexical_741_holdout.json",
    "--epochs", "40", "--batch-size", "256", "--arch", "gru_large",
    "--feature-set", "vel_geo", "--device", "cuda", "--ckpt",
    "--extra-manifest", f"{D}/extra_kaggle_aslctrain_741.json",
    "--extra-features-dir", "sign_to_speech/landmarks/features_kaggle", "--skip-onnx",
]


def sh(cmd, log):
    with open(log, "w", encoding="utf-8") as f:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        return subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)


def group_metrics(npz, target=0.95):
    import numpy as np

    z = np.load(npz, allow_pickle=True)
    out = {}
    for name, sel in (("all", lambda s: s == s), ("orig", lambda s: s != "asl_citizen"), ("aslc", lambda s: s == "asl_citizen")):
        mv = sel(z["val_sources"]); mt = sel(z["test_sources"])
        if mv.sum() == 0 or mt.sum() == 0:
            continue
        pv, yv = z["val_mean"][mv], z["val_y"][mv]
        pt, yt = z["test_mean"][mt], z["test_y"][mt]
        cv, cp = pv.max(1), pv.argmax(1)
        best = None
        for thr in np.arange(0.05, 0.99, 0.01):
            a = cv >= thr
            if a.sum() and (cp[a] == yv[a]).mean() >= target:
                best = thr
                break
        ct, tp = pt.max(1), pt.argmax(1)
        d = {"val_top1": float((cp == yv).mean()), "test_top1": float((tp == yt).mean()), "thr": None if best is None else round(float(best), 2)}
        if best is not None:
            a = cv >= best; d["val_cov95"] = float(a.mean())
            at = ct >= best
            d["test_cov95"] = float(at.mean()); d["test_acc95"] = float((tp[at] == yt[at]).mean()) if at.sum() else 0.0
        else:
            d["val_cov95"] = 0.0; d["test_cov95"] = 0.0; d["test_acc95"] = 0.0
        out[name] = d
    return out


def metrics(sel):
    d = json.load(open(sel))

    def pick(x):
        c = x["coverage_100"]
        v = x.get("test_at_val_chosen_threshold") or x.get("val_chosen_operating_threshold")
        a = x["answered_acc_85_on_test_curve"]
        return {
            "top1": c["top1"], "top5": c["top5"], "n": x["num_examples"],
            "cov_at_valthr": (v or {}).get("coverage"), "acc_at_valthr": (v or {}).get("accuracy_answered"),
            "cov_at_85": a.get("coverage") if a.get("reached") else 0.0,
        }

    return {"val": pick(d["val"]), "test": pick(d["test"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--results", default=str(ROOT / "research/autoloop/results.jsonl"))
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()
    res_path = Path(a.results)
    done = {}
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["name"]] = r
    while not a.no_wait and not (HOLD_MARK.exists() and "HOLD741_DONE" in HOLD_MARK.read_text(errors="ignore")):
        time.sleep(60)
    queue = json.load(open(a.queue))
    for e in queue:
        name = e["name"]
        if name in done and done[name].get("ok"):
            continue
        out = RUNS / e.get("dir", f"auto_{name}")
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ok = (out / "metrics.json").exists()
        if not ok:
            mod = e.get("module", "sign_to_speech.train.train_fast")
            cmd = [PY, "-m", mod] + BASE + ["--out-dir", str(out), "--seed", str(e.get("seed", 42))] + e.get("flags", [])
            for attempt in (1, 2):
                rc = sh(cmd, out / "stdout.log")
                ok = rc == 0 and (out / "metrics.json").exists()
                if ok:
                    break
        row = {"name": name, "ok": ok, "flags": e.get("flags", []), "module": e.get("module"), "train_min": round((time.time() - t0) / 60, 1)}
        if ok:
            gd = out / "gate"
            rc = sh([PY, "-m", "sign_to_speech.train.gate_eval", "--runs", str(out), "--manifest", f"{D}/lexical_741_holdout.json",
                     "--extra-manifest", f"{D}/extra_kaggle_aslctrain_741.json",
                     "--extra-features-dir", "sign_to_speech/landmarks/features_kaggle",
                     "--tta", "5", "--target-answered-accuracy", "0.95", "--out-dir", str(gd)], out / "eval.log")
            npz = gd / "gate_eval_probs.npz"
            if rc == 0 and npz.exists():
                row["groups"] = group_metrics(npz)
            else:
                row["ok"] = False
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        done[name] = row
        rows = [r for r in done.values() if r.get("ok") and "groups" in r]
        rows.sort(key=lambda r: -(r["groups"].get("orig", {}).get("val_top1", 0) + 0.5 * r["groups"].get("orig", {}).get("val_cov95", 0)))
        lines = ["| name | orig val top1 | orig val cov95 | orig test top1 | orig test cov95/acc | aslc test top1 | aslc test cov95/acc | min |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            o, c = r["groups"].get("orig", {}), r["groups"].get("aslc", {})
            lines.append(f"| {r['name']} | {o.get('val_top1',0):.3f} | {o.get('val_cov95',0):.3f} | {o.get('test_top1',0):.3f} | {o.get('test_cov95',0):.3f}/{o.get('test_acc95',0):.3f} | {c.get('test_top1',0):.3f} | {c.get('test_cov95',0):.3f}/{c.get('test_acc95',0):.3f} | {r['train_min']} |")
        (res_path.parent / "summary.md").write_text(chr(10).join(lines) + chr(10))
        print(row, flush=True)


if __name__ == "__main__":
    main()
