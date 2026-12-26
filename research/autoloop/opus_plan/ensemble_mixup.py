"""Do this queue's models improve the 16-model ensemble? Groups fixed by rule, none picked by score.

  venv/Scripts/python.exe research/autoloop/opus_plan/ensemble_mixup.py
"""
import json
from pathlib import Path

from common import baseline_runs, cached, ensemble

HERE = Path(__file__).resolve().parent
base = baseline_runs("43") + baseline_runs("44")
assert len(base) == 16, base
mix = [f"op_{k}_s{s}" for k in ("mix02", "mixfull") for s in (43, 44)]
full = [f"op_ftfull_s{s}" for s in (43, 44)]
done = [json.loads(l)["name"] for l in (HERE / "results.jsonl").read_text().splitlines() if l.strip()]
every = [n for n in done if not n.startswith("op_pre")]
groups = {"base16": base, "mixup4": mix, "base16+mixup4": base + mix, "base16+mixup4+full2": base + mix + full,
          "base16+all_queue": base + every}
out = {}
for name, m in groups.items():
    out[name] = dict(ensemble(m), n=len(m), members=m)
    print(f"{name:22s} n={len(m):2d} val {100 * out[name]['val']:.2f} test {100 * out[name]['test']:.2f}")
print("clips", {s: len(cached(base[0])[s][1]) for s in ("val", "test")})
(HERE / "ensemble_mixup.json").write_text(json.dumps(out, indent=2))
