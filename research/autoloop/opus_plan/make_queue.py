"""Write queue.json: Opus items 3-8 and 10 in order (1 and 2 need no training, 9 needs Sem-Lex permission).

Every entry copies the baseline recipe and changes only what its item names.
  venv/Scripts/python.exe research/autoloop/opus_plan/make_queue.py
"""
import json
from pathlib import Path

from common import D, baseline_runs

HERE = Path(__file__).resolve().parent
AL = HERE.parent
L14 = {e["name"]: e for e in json.load(open(AL / "queue_L14.json"))}
FT, WIDE = L14["ft100_from_pre90_s44"]["flags"], L14["wide_pre90_s43"]["flags"]
R = "sign_to_speech/train/runs/"
TEACHERS = ",".join(R + "auto_" + n for ck in ("43", "44") for n in baseline_runs(ck))


def setf(flags, **kv):
    out = list(flags)
    for k, v in kv.items():
        k = "--" + k.replace("_", "-")
        if k in out:
            out[out.index(k) + 1] = str(v)
        else:
            out += [k, str(v)]
    return out


def entry(item, name, ck, flags):
    return {"item": item, "name": name, "ck": ck, "seed": int(ck), "module": "sign_to_speech.train.train_fast4", "flags": flags}


def ft(pre, **kv):
    return setf(FT, init_backbone_from=f"{R}auto_{pre}/model.pt", **kv)


q = []
for ck in ("43", "44"):
    q.append(entry("3", f"op_distill16_s{ck}", ck, ft(f"wide_pre90_s{ck}", distill_from=TEACHERS)))
for ck in ("43", "44"):
    q.append(entry("4", f"op_subc3_s{ck}", ck, ft(f"wide_pre90_s{ck}", subcenters=3)))
for ck in ("43", "44"):
    q.append(entry("5a", f"op_phonft_s{ck}", ck, ft(f"wide_pre90_s{ck}", phon_weight=0.5)))
for ck in ("43", "44"):
    q.append(entry("5b pretrain", f"op_pre90phon_s{ck}", ck, setf(WIDE, phon_weight=0.5)))
    q.append(entry("5b", f"op_phonboth_s{ck}", ck, ft(f"op_pre90phon_s{ck}", phon_weight=0.5)))
for ck in ("43", "44"):
    q.append(entry("6", f"op_ls02_s{ck}", ck, ft(f"wide_pre90_s{ck}", label_smoothing=0.2)))
for ck in ("43", "44"):
    # late-dropout start scaled with the length (28 of 90 -> 56 of 180)
    q.append(entry("7 pretrain", f"op_pre180_s{ck}", ck, setf(WIDE, epochs=180, late_dropout_epoch=56)))
    q.append(entry("7", f"op_ft180_s{ck}", ck, ft(f"op_pre180_s{ck}")))
for ck in ("43", "44"):
    q.append(entry("8", f"op_mix02_s{ck}", ck, ft(f"wide_pre90_s{ck}", seq_mixup=0.2)))
for ck in ("43", "44"):
    q.append(entry("10 pretrain", f"op_pre90full_s{ck}", ck, setf(WIDE, manifest=f"{D}/wide_pretrain_full.json")))
    q.append(entry("10", f"op_ftfull_s{ck}", ck, ft(f"op_pre90full_s{ck}")))
(HERE / "queue.json").write_text(json.dumps(q, indent=1))
print(len(q), "entries;", len(TEACHERS.split(",")), "teachers")
