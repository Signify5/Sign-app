"""Items 1 and 2 (no training): ensembles of saved runs, and test-time augmentation 1 / 3 / 5 views.

  venv/Scripts/python.exe research/autoloop/opus_plan/ensemble_tta.py
Writes ensemble_tta.json next to this file. Member groups are fixed by rule, none picked by score.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import D, ROOT, THRESHOLD, all_rows, baseline_runs, baseline_test, ensemble, run_dir
from sign_to_speech.train.data import DEFAULT_FEATURES, filter_clips_with_features, load_manifest, split_clips
from sign_to_speech.train.eval_selective import load_run, tta_variants
from sign_to_speech.train.features_extra import expand_features

HERE = Path(__file__).resolve().parent


def main():
    rows = all_rows()
    a, b = baseline_runs("43"), baseline_runs("44")
    mixed = sorted(n for n in rows if n.startswith("o2cf_noawp_f") and (run_dir(n) / "gate/gate_eval_probs.npz").exists())
    groups = {"pre90_s43": a, "pre90_s44": b, "pre90_both": a + b, "pre90_both_plus_o2cf": a + b + mixed}
    out = {"baseline_test": {k: baseline_test(k) for k in THRESHOLD}, "threshold": THRESHOLD, "ensembles": {}, "tta": {}}
    for name, members in groups.items():
        out["ensembles"][name] = dict(ensemble(members), n=len(members), members=members)
        print(name, len(members), {s: round(out["ensembles"][name][s], 4) for s in ("val", "test")}, flush=True)

    # Item 2: same orig clips, each baseline model at 1, 3 and 5 views.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = filter_clips_with_features(load_manifest(ROOT / D / "lexical_741_holdout.json"), DEFAULT_FEATURES)
    clips = [c for c in clips if c["source"] != "asl_citizen"]
    by = split_clips(clips)
    # Load and augment every clip once (views 0..4), then reuse the tensors for all models.
    X, ys, class_list = {}, {}, load_run(run_dir(a[0]), device)[2]
    c2i = {g: i for i, g in enumerate(class_list)}
    for s in ("val", "test"):
        kept = [c for c in by[s] if c["gloss"] in c2i]
        X[s] = torch.from_numpy(np.stack([[expand_features(v, "vel_geo") for v in tta_variants(np.load(c["feature_path"]).astype(np.float32), 5)] for c in kept]))
        ys[s] = np.array([c2i[c["gloss"]] for c in kept])
        print("loaded", s, X[s].shape, flush=True)
    for ck, members in (("43", a), ("44", b)):
        single = "ft100_from_pre90" if ck == "43" else "ft100_from_pre90_s44"
        assert single in members
        probs = {}
        for n in members:
            model, scaler, classes, payload = load_run(run_dir(n), device)
            assert classes == class_list and payload["_feature_set"] == "vel_geo"
            for s in ("val", "test"):
                with torch.no_grad():
                    p = torch.stack([torch.cat([F.softmax(scaler(model(x.to(device))[0]), -1).cpu() for x in X[s][:, v].split(512)]) for v in range(5)])
                for views in (1, 3, 5):
                    probs[n, views, s] = p[:views].mean(0).numpy()
            print("tta done", n, flush=True)
        for views in (1, 3, 5):
            r = {}
            for who, names in (("single", [single]), ("ensemble", members)):
                r[who] = {s: float((np.mean([probs[n, views, s] for n in names], axis=0).argmax(1) == ys[s]).mean()) for s in ("val", "test")}
            r["every_model_mean"] = {s: float(np.mean([(probs[n, views, s].argmax(1) == ys[s]).mean() for n in members])) for s in ("val", "test")}
            r["clips"] = {s: len(ys[s]) for s in ys}
            out["tta"][f"s{ck}_views{views}"] = r
            print(ck, views, r, flush=True)
        (HERE / "ensemble_tta.json").write_text(json.dumps(out, indent=2))
    (HERE / "ensemble_tta.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
