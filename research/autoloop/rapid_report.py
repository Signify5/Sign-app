"""Attribution table for the 20-epoch rapid tests.
Delta vs mean of r20_base* seeds on orig val/test top-1. A change counts as real only if
|delta_val| > max(1.0, 2*std of baseline seeds) AND test delta has the same sign."""
import glob, json, statistics as st
rows = {}
for f in glob.glob("research/autoloop/results_*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("ok") and r["name"].startswith(("r20_","wide_")) and "orig" in r.get("groups", {}):
            o = r["groups"]["orig"]; a = r["groups"].get("all", {})
            rows[r["name"]] = (o["val_top1"]*100, o["test_top1"]*100, a.get("val_top1", 0)*100)
bases = [v for k, v in rows.items() if k.startswith("r20_base")]
if not bases: raise SystemExit("no baseline yet")
bv = st.mean(b[0] for b in bases); bt = st.mean(b[1] for b in bases)
sd = st.pstdev([b[0] for b in bases]) if len(bases) > 1 else 0.0
thr = max(1.0, 2*sd)
out = [f"# Rapid 20-epoch attribution\n\nBaseline (n={len(bases)} seeds): orig val {bv:.2f}, test {bt:.2f}, seed sd {sd:.2f}. Real-effect threshold: {thr:.2f} pts on val, same sign on test.\n",
       "| run | orig val | d val | orig test | d test | verdict |", "|---|---|---|---|---|---|"]
for k, (v, t, _) in sorted(rows.items(), key=lambda kv: -(kv[1][0]-bv)):
    dv, dt = v-bv, t-bt
    verdict = "-" if k.startswith("r20_base") else ("HELPS" if dv > thr and dt > 0 else "HURTS" if dv < -thr and dt < 0 else "noise")
    out.append(f"| {k} | {v:.2f} | {dv:+.2f} | {t:.2f} | {dt:+.2f} | {verdict} |")
open("research/rapid_results.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
