"""Shared by the plan scripts: baselines, run lookup and orig (WLASL + MS-ASL) scores."""
import glob, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "sign_to_speech/train/runs"
D = "sign_to_speech/dataset/common741"
# Opus pass rule: checkpoint mean + 1 point on orig val, and orig test must also move up.
THRESHOLD = {"43": 0.745, "44": 0.752}


def all_rows():
    rows = {}
    for f in glob.glob(str(ROOT / "research/autoloop/results*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if r.get("ok") and "groups" in r:
                    rows[r["name"]] = r
    return rows


def flag(r, key):
    f = r["flags"]
    return f[f.index(key) + 1] if key in f else None


def run_dir(name):
    return RUNS / f"auto_{name}"


def baseline_runs(ck):
    """The plain 100-epoch fine-tunes of wide_pre90_s<ck> (the baseline recipe)."""
    return sorted(
        n for n, r in all_rows().items()
        if n.startswith("ft") and (flag(r, "--init-backbone-from") or "").endswith(f"wide_pre90_s{ck}/model.pt")
        and flag(r, "--epochs") == "100" and not flag(r, "--distill-from") and "--label-smoothing" not in r["flags"]
    )


def baseline_test(ck):
    rows = all_rows()
    return float(np.mean([rows[n]["groups"]["orig"]["test_top1"] for n in baseline_runs(ck)]))


def cached(name):
    z = np.load(run_dir(name) / "gate" / "gate_eval_probs.npz", allow_pickle=True)
    out = {}
    for s in ("val", "test"):
        orig = z[f"{s}_sources"] != "asl_citizen"
        out[s] = (z[f"{s}_mean"][orig], z[f"{s}_y"][orig], z[f"{s}_clip_ids"][orig])
    return out


def ensemble(names):
    """Mean of the saved temperature-scaled TTA-5 probabilities; returns orig val/test top-1."""
    members = [cached(n) for n in names]
    score = {}
    for s in ("val", "test"):
        _, y, ids = members[0][s]
        assert all((m[s][2] == ids).all() for m in members), "clip order differs between members"
        score[s] = float((np.mean([m[s][0] for m in members], axis=0).argmax(1) == y).mean())
    return score
