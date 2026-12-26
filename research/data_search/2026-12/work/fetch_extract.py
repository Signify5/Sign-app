"""Resumable PopSign v1.0 fetch + landmark extraction, one (sign, split) tar at a time.
Downloads with certificate checking OFF (the host's cert is untrusted here; user approved), extracts landmarks
with the project extractor, writes a manifest row per clip, then deletes the video. Videos never kept.
  venv\Scripts\python.exe research/popsign/fetch_extract.py --part 0 --parts 2 [--signs dog]
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "venv/Scripts/python.exe")
RAW = ROOT / "datasets/popsign/raw"
OUT = ROOT / "research/popsign/manifests"
FEAT = "sign_to_speech/landmarks/features_popsign"
ALIAS = {"mom": "mother", "dad": "father"}
SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--signs", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steal", action="store_true")
    ap.add_argument("--splits", nargs="*", default=SPLITS)
    ap.add_argument("--cap", type=int, default=0, help="max clips per sign-split, spread round-robin across signers")
    a = ap.parse_args()
    signs = a.signs or json.load(open(ROOT / "research/data_search/popsign_matched_signs.json"))
    allsigns = sorted(set(signs))
    signs = allsigns[a.part::a.parts]
    if a.steal:
        # after own share, work the other shares from the far end; done markers are re-checked
        # per sign-split, so anything the other machine finished (synced markers) is skipped
        for k in range(a.parts):
            if k != a.part:
                signs += allsigns[k::a.parts][::-1]
    OUT.mkdir(parents=True, exist_ok=True)
    for s in signs:
        gloss = ALIAS.get(s, s)
        for sp in a.splits:
            done = OUT / f"{s}_{sp}.json"
            if done.exists():
                continue
            d = RAW / sp
            d.mkdir(parents=True, exist_ok=True)
            tar = d / f"{s}.tar"
            url = f"https://signdata.cc.gatech.edu/data/popsign_v1_0/game/{sp}/{s}.tar"
            rc = subprocess.call(["curl", "-sk", "-L", "-f", "-C", "-", "-o", str(tar), url])
            if rc != 0 or not tar.exists():
                print("download failed", s, sp, rc, flush=True)
                tar.unlink(missing_ok=True)
                continue
            subprocess.call(["tar", "-xf", str(tar), "-C", str(d)])
            tar.unlink(missing_ok=True)
            vids = sorted((d / s).glob("*.mp4"))
            if a.cap and len(vids) > a.cap:
                by = {}
                for v in vids:
                    m = re.match(r"(.+?)-" + re.escape(s) + r"-", v.name)
                    by.setdefault(m.group(1) if m else "unknown", []).append(v)
                keep = []
                lists = [by[k] for k in sorted(by)]
                i = 0
                while len(keep) < a.cap and any(i < len(l) for l in lists):
                    keep += [l[i] for l in lists if i < len(l)]
                    i += 1
                vids = sorted(keep[: a.cap])
            clips = []
            for v in vids:
                m = re.match(r"(.+?)-" + re.escape(s) + r"-", v.name)
                signer = "popsign:" + (m.group(1) if m else "unknown")
                clips.append({"clip_id": f"popsign-{sp}-{v.stem}", "path": str(v), "video_path": str(v), "gloss": gloss,
                              "source": "popsign", "signer_id": signer, "split": "train", "popsign_split": sp,
                              "motion_path": None, "pose_path": None, "gate_set": False})
            mf = OUT / f"_tmp_{s}_{sp}.json"
            json.dump({"clips": clips}, open(mf, "w"))
            ok = []
            for attempt in range(3):
                pr = subprocess.Popen([PY, "-m", "sign_to_speech.landmarks.extract", "--manifest", str(mf), "--allow-video",
                                       "--features-dir", FEAT, "--workers", str(a.workers),
                                       "--report", str(OUT / f"_report_{s}_{sp}.json")], cwd=ROOT)
                try:
                    pr.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    print(f"extract hung for {s} {sp}; killing process tree", flush=True)
                    subprocess.call(["taskkill", "/F", "/T", "/PID", str(pr.pid)])
                ok = [c for c in clips if (ROOT / FEAT / f"{c['clip_id']}.npy").exists()]
                if len(ok) >= 0.85 * len(clips):
                    break
            if len(ok) < 0.85 * len(clips):
                print(f"EXTRACT INCOMPLETE {s} {sp}: {len(ok)}/{len(clips)}; keeping videos, not marking done", flush=True)
                mf.unlink(missing_ok=True)
                continue
            shutil.rmtree(d / s, ignore_errors=True)
            mf.unlink(missing_ok=True)
            json.dump({"clips": ok}, open(done, "w"))
            print(f"{s} {sp}: {len(ok)}/{len(clips)} clips", flush=True)


if __name__ == "__main__":
    main()
