"""Build a Cursor brief containing ALL experiment results so far, then launch cursor-agent on it.
  venv\Scripts\python.exe research/autoloop/cursor_round.py [--no-launch]
Writes research/cursor_tasks/round_N.md; Cursor writes research/ideas/round_N.md (+ optional NEW scripts).
"""
import json, glob, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/autoloop"))
rows = []
for f in sorted(glob.glob(str(ROOT / "research/autoloop/results*.jsonl"))):
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            if r.get("ok") and "groups" in r:
                rows.append(r)
n = len(list((ROOT / "research/ideas").glob("round_*.md"))) + 1
tbl = ["| run | flags | orig val top1 | orig test top1 | orig test cov95 | all test top1 | all test cov95 |", "|---|---|---|---|---|---|---|"]
for r in rows:
    g = r["groups"]; o = g["orig"]; a = g["all"]
    tbl.append(f"| {r['name']} | {' '.join(r['flags'])} | {o['val_top1']:.3f} | {o['test_top1']:.3f} | {o.get('test_cov95',0):.2f} | {a['test_top1']:.3f} | {a['test_cov95']:.2f} |")
brief = f"""Read sign_to_speech/spec.md, research/ideas/merged_plan.md, research/ideas/brainstorm_a.md, brainstorm_b.md, and any research/ideas/round_*.md first. Then read the per-run cards in research/runs/INDEX.md (and the cards you care about).

GOAL: a model that answers about 85% of clips at 95% accuracy. Current best single model on the hold-out: ASL Citizen clips are near that goal; the hard part is the WLASL + MS-ASL clips ('orig', varied video): ~69% top-1 and only ~38-44% coverage at 95% accuracy. Selection metric = orig val top-1 and orig coverage at 95% (tuned on val); test is reported only. Control = h741_s42 (single seed, 741 words, gru_large, vel_geo, two-stage, aug 1, synth 0.5, source balance, 40 epochs, batch 256).

ALL RESULTS SO FAR (single seed 42 unless noted, 741 words, hold-out manifests):
{chr(10).join(tbl)}

Findings so far (orig = WLASL+MS-ASL varied video; noise is high, orig val 1241 clips, orig test 989 clips, so gaps under 2 pp are not trustworthy): dropping strict OOF-flagged label errors helped most overall (drop_strict). Upweighting wlasl and ms_asl 3x (strict_orig3) helps orig (val 0.672 to 0.693) but costs ASL Citizen accuracy. CosFace margin 0.15 scale 24 stacked on strict+orig3 (strict_orig3_cosface) is the best so far: orig val 0.708, orig test 0.708, all test 0.888, cov95 0.85. Did NOT help: group DRO, orig-margin, same-gloss mix, EMA, lag-2 motion (vel2_geo), landmark-quality drops (strictq), class-balanced loss, hf down-weighting. 15-epoch runs (about 10 min) rank recipes in the same direction as 40-epoch runs but are weaker in absolute terms, so they are usable as a screen. In flight: degraded-video extra data (6.9k phone-style re-encodes of wlasl/ms_asl train), PopSign phone video (licence CC BY 4.0, 105 matching words, extracting slowly), seed noise and margin/scale/epoch variants of the best recipe.

TASK (round {n}): Do NOT modify existing files; you may create NEW files only; no git state changes; no training or GPU use (a queue is running). 
1. Write research/ideas/round_{n}.md: 8-12 NEW ideas not already tried or listed as failed, ranked by expected gain per hour, each with what/why (evidence from the table or literature, you may search the web), expected gain, cost, risk, and the exact flags or new file to test it. Focus on the orig-domain gap (varied-video signers) and on confidence calibration so more clips can be answered at 95%.
2. For the top 3 ideas that need code, create the NEW scripts or train_fast2-style wrapper (e.g. sign_to_speech/train/train_fast3.py importing train_fast2) with CPU smoke tests (--limit 200 --epochs 2 --device cpu), and print exact queue entries (name, module, flags) as JSON I can paste into a queue file.
ASCII punctuation only. Then STOP and print a short summary.
"""
(ROOT / f"research/cursor_tasks/round_{n}.md").write_text(brief, encoding="utf-8")
print("brief", n)
if "--no-launch" not in sys.argv:
    out = ROOT / f"research/cursor_tasks/round_{n}_out.txt"
    inner = f'cursor-agent -p --force --output-format text "Read research/cursor_tasks/round_{n}.md first and follow it exactly." > {out} 2>&1'
    ps = f"Start-Process -WindowStyle Hidden -FilePath cmd.exe -ArgumentList '/c','{inner}'"
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], cwd=ROOT)
    print("launched cursor round", n)
