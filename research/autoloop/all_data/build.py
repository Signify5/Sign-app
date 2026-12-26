"""Manifests and queue for the all-data round. The older runs stay untouched as references.

  venv/Scripts/python.exe research/autoloop/all_data/build.py
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from sign_to_speech.dataset.dedupe_landmarks import _stack_features, pairwise_min_cosine_distance  # noqa: E402

D = "sign_to_speech/dataset/common741/"
L = "sign_to_speech/landmarks/"


def clips(path):
    return json.load(open(ROOT / path, encoding="utf-8"))["clips"]


def write(name, rows):
    ids = [c["clip_id"] for c in rows]
    assert len(ids) == len(set(ids)), f"duplicate clip ids in {name}"
    assert not set(ids) & EVAL_IDS, f"val/test clip in {name}"
    (ROOT / D / name).write_text(json.dumps({"version": 1, "kind": name[:-5], "num_clips": len(rows), "clips": rows}))


glosses = set(json.load(open(ROOT / D / "glosses.json")))
holdout = [c for c in clips(D + "lexical_741_holdout.json") if c["split"] in ("val", "test")]
EVAL_IDS = {c["clip_id"] for c in holdout}

# PopSign v2.1: built from the feature files, so chunks killed before writing a manifest are not lost
p21 = []
for f in sorted(os.listdir(ROOT / L / "features_popsign21")):
    _, split, signer, sign = f.split("-")[:4]
    p21.append({"clip_id": f[:-4], "gloss": sign, "source": "popsign", "signer_id": "popsign:" + signer, "split": "train",
                "popsign_split": split, "feature_path": f"{L}features_popsign21/{f}"})
ia = [dict(c, feature_path=f"{L}features_ia/{c['clip_id']}.npy") for c in json.load(open(ROOT / "research/data_search/2026-12/work/ia_manifest.json"))["clips"]]
new = [c for c in p21 + ia if c["gloss"] in glosses and (ROOT / c["feature_path"]).is_file()]

# drop near-copies of val/test clips, at the threshold the PopSign v1.0 check used
thr = json.load(open(ROOT / D / "popsign_dedupe_report.json"))["threshold"]
kept, vecs = _stack_features(new, ROOT / L)
_, held = _stack_features(holdout, ROOT / L / "features")
dist, _ = pairwise_min_cosine_distance(vecs, held, batch_size=512)
new = [c for c, d in zip(kept, dist) if d >= thr]
report = {"popsign21_features": len(p21), "ia_features": len(ia), "checked": len(kept), "val_test_clips": len(held),
          "dropped_near_val_test": int((dist < thr).sum()), "new_kept": len(new), "threshold": thr}

v1 = clips(D + "extra_popsign_741.json")
wide = clips(D + "wide_pretrain_full.json")
write("all_wide.json", wide + v1 + new)
# run_queue.py already adds extra_kaggle_aslctrain_741 to every fine-tune, so "ftx" keeps it and adds PopSign and IA.
# Not aslc_741_all: it holds the held-out ASL Citizen signers.
extra = clips(D + "extra_kaggle_aslctrain_741.json") + v1 + new
base_ids = {c["clip_id"] for c in clips(D + "lexical_741_holdout.json") if c["split"] == "train"}
extra = [c for c in extra if c["clip_id"] not in base_ids and c["clip_id"] not in EVAL_IDS]
write("all_extra.json", extra)
report.update(pretrain_clips=len(wide) + len(v1) + len(new), finetune_extra_clips=len(extra),
              finetune_base_train=sum(c["split"] == "train" for c in clips(D + "lexical_741_holdout.json")),
              new_by_source={s: sum(c["source"] == s for c in new) for s in ("popsign", "ia_asl")})
(HERE / "data_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# queue: copy the reference recipes and change only the data, feature set, seed and mixup
ref = {e["name"]: e for e in json.load(open(ROOT / "research/autoloop/queue_L14.json"))}
WIDE, FT = ref["wide_pre90_s43"]["flags"], ref["ft100_from_pre90_s44"]["flags"]


def setf(flags, **kv):
    out = list(flags)
    for k, v in kv.items():
        k = "--" + k.replace("_", "-")
        if k in out:
            out[out.index(k) + 1] = str(v)
        else:
            out += [k, str(v)]
    return out


def entry(name, seed, flags):
    return {"name": name, "module": "sign_to_speech.train.train_fast4", "flags": flags, "seed": seed}


def group(tag, seed, **feat):
    """One pretrain and the three fine-tune recipes that held up before: plain, seq-mixup 0.2, and mixup with PopSign/IA."""
    pre = f"all_pre{tag}_s{seed}"
    ft = setf(FT, init_backbone_from=f"sign_to_speech/train/runs/auto_{pre}/model.pt", **feat)
    mix = setf(ft, seq_mixup=0.2)
    return [entry(pre, seed, setf(WIDE, manifest=D + "all_wide.json", **feat)),
            entry(f"all_ft{tag}_s{seed}", seed, mix),
            entry(f"all_ftx{tag}_s{seed}", seed, setf(mix, extra_manifest=D + "all_extra.json")),
            entry(f"all_ftplain{tag}_s{seed}", seed, ft)]


queue = group("", 43) + group("_vel", 43, feature_set="vel") + group("", 44) + group("_vel", 44, feature_set="vel")
(HERE / "queue.json").write_text(json.dumps(queue, indent=1))
print(len(queue), "runs queued")
