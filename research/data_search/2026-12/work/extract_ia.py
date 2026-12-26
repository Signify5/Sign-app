"""Landmarks for the downloaded Internet Archive clips; writes ia_manifest.json (train only)."""
import json, subprocess, sys
from pathlib import Path

from fetch_ia import normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FEAT = "sign_to_speech/landmarks/features_ia"
orig = {normalize(g): g for g in json.loads((HERE / "glosses741.json").read_text())}
clips = []
for m in json.loads((HERE / "ia_matches.json").read_text()):
    v = ROOT / "datasets/ia_asl/videos" / f"{m['identifier']}.mp4"
    if v.is_file() and v.stat().st_size == m["bytes"]:
        clips.append({"clip_id": f"ia-{m['identifier']}", "path": str(v), "video_path": str(v), "gloss": orig[m["gloss"]],
                      "source": "ia_asl", "signer_id": "ia_asl:cats", "split": "train",
                      "motion_path": None, "pose_path": None, "gate_set": False})
(HERE / "ia_all.json").write_text(json.dumps({"clips": clips}))
subprocess.call([sys.executable, "-m", "sign_to_speech.landmarks.extract", "--manifest", str(HERE / "ia_all.json"), "--allow-video",
                 "--features-dir", FEAT, "--workers", "3", "--report", str(HERE / "ia_extract_report.json")], cwd=ROOT)
ok = [c for c in clips if (ROOT / FEAT / f"{c['clip_id']}.npy").exists()]
(HERE / "ia_manifest.json").write_text(json.dumps({"clips": ok}))
print(f"clips {len(clips)}, with landmarks {len(ok)}, glosses {len({c['gloss'] for c in ok})}")
