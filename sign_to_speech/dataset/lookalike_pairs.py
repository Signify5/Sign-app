"""Rank look-alike (confusable) word pairs for the risky-pairs review.

Signals (both signer-independent enough to be useful):
  1. cosine similarity of class rows in the cosine head of one or more runs
  2. observed confusions from selective_eval.json (top_confusion_pairs), optional

Writes a candidate list for HUMAN REVIEW. Does not edit safety/risky_pairs.json.

  venv\\Scripts\\python.exe -m sign_to_speech.dataset.lookalike_pairs \\
      --runs sign_to_speech/train/runs/h741_s42 ... --top 150
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def head_rows(run_dir: Path):
    m = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    classes = m["classes"]
    n = len(classes)
    cand = [
        (k, v)
        for k, v in m["state_dict"].items()
        if v.ndim == 2 and v.shape[0] == n and "weight" in k
    ]
    if not cand:
        raise SystemExit(f"no class-row weight found in {run_dir}")
    # prefer the classifier head (last one)
    w = cand[-1][1].float().numpy()
    w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
    return classes, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--selective-json", nargs="*", default=[])
    ap.add_argument("--risky", default=str(ROOT / "sign_to_speech/safety/risky_pairs.json"))
    ap.add_argument("--top", type=int, default=150)
    ap.add_argument("--out", default=str(ROOT / "sign_to_speech/dataset/common741/lookalike_pairs.json"))
    args = ap.parse_args()

    sims = None
    classes = None
    for r in args.runs:
        c, w = head_rows(Path(r))
        if classes is None:
            classes = c
        elif c != classes:
            raise SystemExit("class lists differ between runs")
        s = w @ w.T
        sims = s if sims is None else sims + s
    sims /= len(args.runs)
    np.fill_diagonal(sims, -1)

    conf = defaultdict(int)
    for p in args.selective_json:
        d = json.load(open(p))

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "top_confusion_pairs":
                        for e in v:
                            key = tuple(sorted((e["true"], e["pred"])))
                            conf[key] += int(e["n"])
                    else:
                        walk(v)

        walk(d)

    existing = set()
    try:
        for e in json.load(open(args.risky))["pairs"]:
            existing.add(tuple(sorted((e["a"], e["b"]))))
    except Exception:
        pass

    n = len(classes)
    iu = np.triu_indices(n, 1)
    order = np.argsort(-sims[iu])[: args.top * 3]
    rows = {}
    for o in order:
        i, j = int(iu[0][o]), int(iu[1][o])
        key = tuple(sorted((classes[i], classes[j])))
        rows[key] = {"a": key[0], "b": key[1], "head_cos": round(float(sims[i, j]), 4)}
    for key, cnt in conf.items():
        if key[0] in classes and key[1] in classes:
            i, j = classes.index(key[0]), classes.index(key[1])
            r = rows.setdefault(key, {"a": key[0], "b": key[1], "head_cos": round(float(sims[i, j]), 4)})
            r["observed_confusions"] = cnt
    out = []
    for key, r in rows.items():
        r["observed_confusions"] = r.get("observed_confusions", 0)
        r["already_in_risky_pairs"] = key in existing
        r["score"] = round(r["head_cos"] + 0.1 * min(r["observed_confusions"], 5), 4)
        out.append(r)
    out.sort(key=lambda r: -r["score"])
    out = out[: args.top]
    Path(args.out).write_text(json.dumps({"status": "draft_for_review", "pairs": out}, indent=1))
    print(f"wrote {args.out}: {len(out)} pairs, new (not in risky_pairs): {sum(not r['already_in_risky_pairs'] for r in out)}")
    for r in out[:40]:
        print(f"{r['a']:>14} / {r['b']:<14} cos={r['head_cos']:.2f} conf={r['observed_confusions']} {'(listed)' if r['already_in_risky_pairs'] else ''}")


if __name__ == "__main__":
    main()
