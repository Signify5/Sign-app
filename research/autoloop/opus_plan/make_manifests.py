"""Item 10: wide pretrain plus the already-extracted ASL Citizen TRAIN clips it leaves out.

None of them is a 741-word clip (those are all either in use or held out), so the fine-tune data is unchanged.

  venv/Scripts/python.exe research/autoloop/opus_plan/make_manifests.py
"""
import csv, json, os

D = "sign_to_speech/dataset/common741/"
F = "sign_to_speech/landmarks/features/"


def clips(path):
    d = json.load(open(path, encoding="utf-8"))
    return d["clips"] if isinstance(d, dict) else d


wide = clips(D + "wide_pretrain.json")
hold = clips(D + "lexical_741_holdout.json")
eval_ids = {c["clip_id"] for c in hold if c["split"] != "train"}
eval_signers = {c.get("signer_id") for c in hold if c["split"] != "train" and c["source"] == "asl_citizen"}
train_ids = {"aslc-" + r["Video file"][:-4] for r in csv.DictReader(open("datasets/ASL_Citizen/ASL_Citizen/splits/train.csv", encoding="utf-8"))}
seen = {c["clip_id"] for c in wide}
feats = set(os.listdir(F))
g741 = set(json.load(open(D + "glosses.json")))
add = []
for c in clips("sign_to_speech/landmarks/tiers/aslc_all.json"):
    i = c["clip_id"]
    if i in train_ids and i not in seen and i not in eval_ids and i + ".npy" in feats and c["gloss"] not in g741:
        assert c.get("signer_id") not in eval_signers, i  # held-out signers stay held out
        add.append(dict(c, split="train", feature_path=F + i + ".npy"))
        seen.add(i)
out = wide + add
json.dump({"version": 1, "kind": "lexical_wide_pretrain_full", "num_clips": len(out), "clips": out}, open(D + "wide_pretrain_full.json", "w", encoding="utf-8"))
print("added", len(add), "total", len(out), "classes", len({c["gloss"] for c in out}))
