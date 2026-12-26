"""Write research/opus_plan_results.md from the queue results. Safe to run any time."""
import json
import time
from pathlib import Path

from common import ROOT, THRESHOLD

HERE = Path(__file__).resolve().parent
TITLES = {"3": "Distil the 16-model ensemble", "4": "Sub-center CosFace head, k=3", "5a": "Phonology heads, fine-tune only",
          "5b": "Phonology heads, pretrain and fine-tune", "6": "Label smoothing 0.2", "7": "180-epoch wide pretrain",
          "8": "Sequence mixup 0.2", "10": "Pretrain with 11,061 more ASL Citizen training clips"}


def passed(ck, val, test, base_test):
    return val > THRESHOLD[ck] and test > base_test[ck]


def main():
    ens = json.loads((HERE / "ensemble_tta.json").read_text())
    base = ens["baseline_test"]
    queue = json.loads((HERE / "queue.json").read_text())
    rows = {}
    res = HERE / "results.jsonl"
    if res.exists():
        for line in res.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["name"]] = r
    pct = lambda v: f"{100 * v:.1f}"
    md = ["# Opus experiment plan: results", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}. Orig = WLASL + MS-ASL clips (1,241 val, 989 test).",
          f"Pass: orig val above {pct(THRESHOLD['43'])} (seed 43) / {pct(THRESHOLD['44'])} (seed 44) AND orig test above the baseline mean "
          f"{pct(base['43'])} / {pct(base['44'])}. An item passes only if both seeds do.", "",
          "## Item 1: ensembles of saved models (no training)", "", "| group | models | orig val | orig test |", "|---|---|---|---|"]
    for name, e in ens["ensembles"].items():
        md.append(f"| {name} | {e['n']} | {pct(e['val'])} | {pct(e['test'])} |")
    ok1 = all(passed(ck, ens["ensembles"][f"pre90_s{ck}"]["val"], ens["ensembles"][f"pre90_s{ck}"]["test"], base) for ck in THRESHOLD)
    md += ["", f"**Item 1: {'PASS' if ok1 else 'FAIL'}.**", "", "## Item 2: test-time augmentation (no training)", "",
           "The baseline was already measured with 5 views (original, 2 time shifts, 0.9x and 1.1x speed), so this compares against 1 view.", "",
           "| checkpoint | views | mean of single models val / test | ensemble val / test |", "|---|---|---|---|"]
    for ck in THRESHOLD:
        for v in (1, 3, 5):
            t = ens["tta"][f"s{ck}_views{v}"]
            md.append(f"| s{ck} | {v} | {pct(t['every_model_mean']['val'])} / {pct(t['every_model_mean']['test'])} | {pct(t['ensemble']['val'])} / {pct(t['ensemble']['test'])} |")
    gain = [ens["tta"][f"s{ck}_views5"]["every_model_mean"]["val"] - ens["tta"][f"s{ck}_views1"]["every_model_mean"]["val"] for ck in THRESHOLD]
    md += ["", f"**Item 2: {'PASS' if min(gain) > 0.01 else 'FAIL'}** (5 views against 1: {', '.join(f'{100 * g:+.1f}' for g in gain)} points of orig val).", "",
           "## Items 3-10: training queue", "", "| item | run | state | orig val | orig test | verdict | hours |", "|---|---|---|---|---|---|---|"]
    verdicts = {}
    for e in queue:
        r = rows.get(e["name"])
        pre = e["item"].endswith("pretrain")
        if not r:
            md.append(f"| {e['item']} | {e['name']} | waiting | | | | |")
        elif not r.get("ok"):
            md.append(f"| {e['item']} | {e['name']} | FAILED (see its stdout.log) | | | | |")
        else:
            o = r["groups"]["orig"]
            verdict = "(pretrain)" if pre else ("pass" if passed(e["ck"], o["val_top1"], o["test_top1"], base) else "fail")
            if not pre:
                verdicts.setdefault(e["item"], []).append(verdict == "pass")
            md.append(f"| {e['item']} | {e['name']} | done | {pct(o['val_top1'])} | {pct(o['test_top1'])} | {verdict} | {r['train_min'] / 60:.1f} |")
    md += ["", "## Item verdicts", ""]
    for item, title in TITLES.items():
        v = verdicts.get(item, [])
        md.append(f"- {item}. {title}: " + (("PASS" if all(v) else "FAIL") if len(v) == 2 else f"not finished ({len(v)}/2 seeds)"))
    md += ["- 9. Sem-Lex: not run. It needs its terms form accepted and the authors emailed; only you can do that.", ""]
    (ROOT / "research/opus_plan_results.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
