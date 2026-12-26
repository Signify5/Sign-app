"""Score the all-data fine-tunes as an ensemble, alone and with the old best 22. Groups fixed by rule, none picked by score."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS = HERE.parent / "opus_plan"
sys.path.insert(0, str(OPUS))
from common import cached, ensemble

old = json.loads((OPUS / "ensemble_mixup.json").read_text())["base16+mixup4+full2"]["members"]
new = [f"all_{k}{v}_s{s}" for k in ("ft", "ftx", "ftplain") for v in ("", "_vel") for s in (43, 44)]
clean = [n for n in new if not n.startswith("all_ftx")]
groups = {"old22": old, "new12": new, "new8_no_ftx": clean, "old22+new12": old + new, "old22+new8": old + clean}
out = {}
for name, m in groups.items():
    out[name] = dict(ensemble(m), n=len(m), members=m)
    print(f"{name:12s} n={len(m):2d} val {100 * out[name]['val']:.2f} test {100 * out[name]['test']:.2f}")
assert len(old) == 22 and len(new) == 12 and abs(out["old22"]["test"] - 0.7907) < 0.001
print("clips", {s: len(cached(new[0])[s][1]) for s in ("val", "test")})
(HERE / "ensemble.json").write_text(json.dumps(out, indent=2))
