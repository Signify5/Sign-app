"""Near-duplicate guard for PopSign landmark features.

PopSign clips are compared (cosine distance on flattened sts_landmarks_v1 features) against
  (a) val/test clips of the 741 hold-out manifest  -> dropped as leakage
  (b) Kaggle ASL Signs train clips                 -> dropped as redundant (same recording pool)
Threshold: 1st percentile of nearest different-gloss distances among Kaggle clips (same rule as
dedupe_landmarks.py). Writes the kept PopSign manifest plus a JSON/MD report.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sign_to_speech.dataset.dedupe_landmarks import (  # noqa: E402
    _stack_features, choose_threshold, known_different_nn_distances, pairwise_min_cosine_distance)

D = ROOT / "sign_to_speech/dataset/common741"
PF = ROOT / "sign_to_speech/landmarks/features_popsign"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=D / "extra_popsign_741.json")
    ap.add_argument("--report", type=Path, default=D / "popsign_dedupe_report.json")
    ap.add_argument("--percentile", type=float, default=1.0)
    a = ap.parse_args()

    ps = []
    for f in sorted(glob.glob(str(ROOT / "research/popsign/manifests/*.json"))):
        if os.path.basename(f).startswith("_"):
            continue
        ps += json.load(open(f))["clips"]
    for c in ps:
        c["feature_path"] = f"sign_to_speech/landmarks/features_popsign/{c['clip_id']}.npy"
        c["split"] = "train"
        c.pop("path", None)
        c.pop("video_path", None)
    ps_k, ps_f = _stack_features(ps, PF)
    hold = [c for c in json.load(open(D / "lexical_741_holdout.json"))["clips"] if c.get("split") in ("val", "test")]
    hold_k, hold_f = _stack_features(hold, ROOT / "sign_to_speech/landmarks/features")
    kag = json.load(open(D / "extra_kaggle_741.json"))["clips"]
    kag_k, kag_f = _stack_features(kag, ROOT / "sign_to_speech/landmarks/features_kaggle")
    print(f"popsign={len(ps_k)}/{len(ps)} holdout val/test={len(hold_k)} kaggle={len(kag_k)}", flush=True)

    calib = known_different_nn_distances(kag_k, kag_f, max_queries=2000, batch_size=128)
    thr = choose_threshold(calib, percentile=a.percentile)
    d_hold, _ = pairwise_min_cosine_distance(ps_f, hold_f, batch_size=512)
    d_kag, _ = pairwise_min_cosine_distance(ps_f, kag_f, batch_size=512)
    leak = d_hold < thr
    red = d_kag < thr
    keep = ~(leak | red)
    kept = [c for c, k in zip(ps_k, keep) if k]
    from collections import Counter
    rep = {"threshold": thr, "percentile": a.percentile, "popsign_with_features": len(ps_k),
           "near_dup_of_holdout_valtest": int(leak.sum()), "near_dup_of_kaggle": int(red.sum()),
           "dropped_total": int((~keep).sum()), "kept": len(kept),
           "kept_by_popsign_split": dict(Counter(c.get("popsign_split") for c in kept)),
           "min_dist_holdout_p1_p5_p50": [float(np.percentile(d_hold, q)) for q in (1, 5, 50)],
           "min_dist_kaggle_p1_p5_p50": [float(np.percentile(d_kag, q)) for q in (1, 5, 50)],
           "glosses": len({c["gloss"] for c in kept})}
    a.out.write_text(json.dumps({"version": 1, "kind": "extra_popsign", "clips": kept}))
    a.report.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
