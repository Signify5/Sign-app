"""Write one markdown card per training run (and per ensemble eval) into research/runs/, plus INDEX.md.

  venv\\Scripts\\python.exe research/autoloop/make_run_cards.py
Idempotent; safe to run repeatedly (cards are regenerated from the run dirs).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/autoloop"))
RUNS = ROOT / "sign_to_speech/train/runs"
OUT = ROOT / "research/runs"
SKIP = re.compile(r"smoke|^bakeoff_smoke|fastdata")

DATA_LINE = re.compile(r"manifest clips=|merged|classes=|drop list|train_fast2 device")


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def group_table(gate_dir):
    npz = gate_dir / "gate_eval_probs.npz"
    if not npz.exists():
        return None
    try:
        from run_queue import group_metrics

        return group_metrics(npz)
    except Exception:
        return None


def fmt_groups(g):
    if not g:
        return ""
    lines = ["", "### Held-out performance by source group (gate threshold tuned on VAL for 95% answered accuracy)", "",
             "| group | val top-1 | test top-1 | val-chosen threshold | test coverage | test answered accuracy |", "|---|---|---|---|---|---|"]
    names = {"all": "all clips", "orig": "WLASL + MS-ASL (varied video)", "aslc": "ASL Citizen (studio style)"}
    for k in ("all", "orig", "aslc"):
        if k in g:
            d = g[k]
            lines.append(f"| {names[k]} | {pct(d['val_top1'])} | {pct(d['test_top1'])} | {d['thr']} | {pct(d['test_cov95'])} | {pct(d['test_acc95'])} |")
    return "\n".join(lines)


def card_single(d: Path):
    m = load(d / "metrics.json")
    if not m:
        return None
    mc = load(d / "model_card.json") or {}
    if m.get("batch_size") is None and (d / "model.pt").exists():
        try:
            import torch

            ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
            a = ck.get("args") or {}
            a = vars(a) if not isinstance(a, dict) else a
            for k, v in a.items():
                if m.get(k) is None and v is not None:
                    m[k] = str(v) if isinstance(v, Path) else v
        except Exception:
            pass
    t = d / "train.log"
    data_lines = []
    if t.exists():
        for ln in t.read_text(errors="ignore").splitlines()[:60]:
            if "INFO" in ln and DATA_LINE.search(ln):
                data_lines.append(ln.split("INFO", 1)[1].strip())
    md = [f"# Run: {d.name}", ""]
    mt = dt.datetime.fromtimestamp((d / "metrics.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    md += [f"Finished: {mt}  |  train time: {m.get('train_seconds', 0) / 60:.1f} min  |  device: {m.get('device')}", ""]
    md += ["## Dataset", "",
           f"- Main manifest: `{m.get('manifest', 'see train.log')}`",
           f"- Extra manifest: `{m.get('extra_manifest')}` ({m.get('extra_clips_merged')} clips)",
           f"- Synthetic manifest: `{m.get('synth_manifest')}` ({m.get('synth_clips_merged')} clips, weight {m.get('synth_weight')})",
           f"- Degraded-video manifest: `{m.get('degraded_manifest')}`",
           f"- Drop list: `{m.get('drop_list')}` (removed {m.get('drop_list_removed')} clips)",
           f"- Classes: {mc.get('num_classes')}  |  sources: {', '.join(m.get('sources', []))}",
           f"- Splits are signer-disjoint (train / val / test). Source balancing: {m.get('source_balance')} (max share {m.get('source_max_share')})",
           ""]
    if data_lines:
        md += ["Data log (from train.log):", "", "```"] + data_lines[:14] + ["```", ""]
    md += ["## Model", "",
           f"- Architecture: `{m.get('arch')}` ({m.get('param_count'):,} parameters)" if m.get("param_count") else f"- Architecture: `{m.get('arch')}`",
           f"- Input: {mc.get('seq_len', 64)} frames x {m.get('feat_dim')} features (feature set `{m.get('feature_set')}`, normalization `{m.get('norm_version')}`)",
           f"- Head: {m.get('head')}  |  temperature (fit on val): {m.get('temperature'):.3f}" if m.get("temperature") else f"- Head: {m.get('head')}",
           f"- Phonological aux weight: {m.get('phon_weight')}", ""]
    md += ["## Training settings", "",
           f"- Epochs {m.get('epochs')} (two-stage: {m.get('two_stage')}), batch size {m.get('batch_size')}, lr {m.get('lr')}, seed {m.get('seed')}",
           f"- Augmentation level {m.get('aug_level')} (extra: {m.get('aug_extra')}), samples per epoch: {m.get('samples_per_epoch')}",
           f"- DANN: {m.get('dann')}", ""]
    known = {"ema", "margin_loss", "margin", "logit_scale", "class_weight", "beta", "source_weights", "awp", "awp_start_epoch",
             "late_dropout", "late_dropout_epoch", "signer_balance", "label_smoothing", "dropout"}
    extra = {k: m[k] for k in known if k in m and m[k] not in (None, False, "none")}
    if extra:
        md += ["- Extra recipe flags: " + ", ".join(f"`{k}={v}`" for k, v in extra.items()), ""]
    md += ["## Accuracy (single model, no ensemble)", "", "| split | clips | top-1 | top-5 |", "|---|---|---|---|"]
    for s in ("val", "test"):
        if s in m:
            md.append(f"| {s} | {m[s]['num_examples']} | {pct(m[s]['top1'])} | {pct(m[s]['top5'])} |")
    for s in ("val", "test"):
        bs = (m.get(s) or {}).get("by_source") or {}
        for k, v in bs.items():
            md.append(f"| {s} / {k} | {v['num_examples']} | {pct(v['top1'])} | {pct(v['top5'])} |")
    g = group_table(d / "gate")
    md.append(fmt_groups(g))
    md += ["", "## Notes", "", m.get("note", ""), ""]
    top1 = m.get("test", {}).get("top1")
    summ = {"name": d.name, "kind": "single", "arch": m.get("arch"), "features": m.get("feature_set"), "classes": mc.get("num_classes"),
            "val": (m.get("val") or {}).get("top1"), "test": top1, "orig_test": (g or {}).get("orig", {}).get("test_top1"),
            "cov95": (g or {}).get("all", {}).get("test_cov95"), "when": mt}
    return "\n".join(md), summ


def card_ens(d: Path):
    s = load(d / "selective_eval.json")
    if not s or not s.get("run_dirs"):
        return None
    mt = dt.datetime.fromtimestamp((d / "selective_eval.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    t = s["test"]
    md = [f"# Ensemble: {d.name}", "", f"Evaluated: {mt}", "",
          "## Members", ""] + [f"- `{Path(r).name}`" for r in s["run_dirs"]]
    md += ["", f"Combination: {s.get('ensemble_method')}, TTA: {s.get('tta')}", f"Manifest: `{s.get('manifest')}`", "",
           "## Accuracy", "", "| split | top-1 | top-5 | clips |", "|---|---|---|---|",
           f"| test | {pct(t['coverage_100']['top1'])} | {pct(t['coverage_100']['top5'])} | {t['num_examples']} |"]
    v = t.get("test_at_val_chosen_threshold") or {}
    md += ["", f"At the val-chosen abstain threshold {v.get('threshold')}: answers {pct(v.get('coverage'))} of test clips at {pct(v.get('accuracy_answered'))} accuracy.", ""]
    for key, lab in (("answered_acc_95_on_test_curve", "95%"),):
        a = t.get(key) or {}
        md.append(f"Test curve (informational): reaching {lab} answered accuracy needs threshold {a.get('threshold')} -> coverage {pct(a.get('coverage'))}.")
    gdir = next((p for p in RUNS.glob(d.name.replace("_ensemble", "") + "_gate*") if p.is_dir()), None)
    g = group_table(gdir) if gdir else None
    md.append(fmt_groups(g))
    md.append("")
    return "\n".join(md), {"name": d.name, "kind": "ensemble", "arch": "ensemble", "features": "", "classes": s.get("train_counts_num_classes"),
                           "val": None, "test": t["coverage_100"]["top1"], "orig_test": (g or {}).get("orig", {}).get("test_top1"),
                           "cov95": (g or {}).get("all", {}).get("test_cov95"), "when": mt}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or SKIP.search(d.name):
            continue
        res = card_single(d) if (d / "metrics.json").exists() else card_ens(d)
        if not res:
            continue
        text, summ = res
        (OUT / f"{d.name}.md").write_text(text, encoding="utf-8")
        rows.append(summ)
    rows.sort(key=lambda r: r["when"])
    lines = ["# Run index", "", "One card per run in this folder. Test = held-out signers. 'orig test' = WLASL + MS-ASL clips only (varied video); 'cov@95' = share of all test clips answered at 95% val-tuned accuracy.", "",
             "| run | when | kind | arch | features | classes | val top-1 | test top-1 | orig test top-1 | cov@95 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| [{r['name']}]({r['name']}.md) | {r['when']} | {r['kind']} | {r['arch']} | {r['features']} | {r['classes']} | {pct(r['val'])} | {pct(r['test'])} | {pct(r['orig_test'])} | {pct(r['cov95'])} |")
    carded = {r["name"] for r in rows}
    dead = [d for d in sorted(RUNS.iterdir()) if d.is_dir() and d.name not in carded and not SKIP.search(d.name)
            and not (d / "metrics.json").exists() and ((d / "train.log").exists() or (d / "stdout.log").exists())]
    lines += ["", f"## Runs with no result ({len(dead)}: stopped or failed)", "", "| run | last log write | why |", "|---|---|---|"]
    for d in dead:
        logs = [p for p in (d / "stdout.log", d / "train.log") if p.exists()]
        text = "".join(p.read_text(errors="ignore")[-4000:] for p in logs)
        why = ("Windows Application Control blocked a torch DLL" if "WinError 4551" in text
               else "out of memory" if "out of memory" in text.lower() or "MemoryError" in text
               else "error, see stdout.log" if "Traceback" in text else "stopped before finishing (no error logged)")
        when = dt.datetime.fromtimestamp(max(p.stat().st_mtime for p in logs)).strftime("%Y-%m-%d %H:%M")
        lines.append(f"| {d.name} | {when} | {why} |")
    (OUT / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} cards to {OUT}")


if __name__ == "__main__":
    main()
