"""Wide-vocabulary pretraining manifest.

All words with extracted landmarks (lexical_manifest ~3.2k classes + ASL Citizen other words + Kaggle),
with the 741 eval sets protected: for the 741 words only clips that are TRAIN in lexical_741_holdout
(or ASLC/Kaggle train extras) are kept, and every 741 val/test clip_id is excluded everywhere.
Output: common741/wide_pretrain.json (single manifest, explicit feature_path per clip).
"""
import json, os, collections
D = "sign_to_speech/dataset/"
F = "sign_to_speech/landmarks/features/"
g741 = set(json.load(open(D + "common741/glosses.json")))
hold = json.load(open(D + "common741/lexical_741_holdout.json"))["clips"]
ev_ids = {c["clip_id"] for c in hold if c["split"] in ("val", "test")}
tr741 = {c["clip_id"] for c in hold if c["split"] == "train"}
wide = json.load(open(D + "lexical_manifest.json"))["clips"]
extra = json.load(open(D + "common741/extra_kaggle_aslctrain_741.json"))["clips"]
rest = json.load(open("sign_to_speech/landmarks/tiers/aslc_more_rest.json"))["clips"]
out, seen, stats = [], set(), collections.Counter()
def add(c, tag):
    cid = c["clip_id"]
    if cid in seen or cid in ev_ids:
        return
    row = dict(c)
    if not row.get("feature_path"):
        row["feature_path"] = F + cid + ".npy"
        if not os.path.isfile(row["feature_path"]):
            stats["nofeat_" + tag] += 1; return
    seen.add(cid); out.append(row); stats[tag] += 1
for c in wide:
    if c["gloss"] in g741:
        if c["split"] == "train" and c["clip_id"] in tr741: add(dict(c, split="train"), "wide741")
    else:
        add(dict(c, split="train" if c["split"] != "val" else "val"), "wide_other")
for c in extra: add(dict(c, split="train"), "extra741")
for c in rest:
    if c["gloss"] not in g741: add(dict(c, split="train"), "aslc_other")
# monitoring val: the 741 val clips would leak into best-checkpoint choice only; use other-word val clips
print(stats, len(out), "classes", len({c["gloss"] for c in out}))
json.dump({"version": 1, "kind": "lexical_wide_pretrain", "num_clips": len(out), "clips": out}, open(D + "common741/wide_pretrain.json", "w"))
