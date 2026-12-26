"""PopSign v2.1 (CC BY 4.0) for the 741-list words v1.0 did not give: download, extract landmarks, delete video.

TLS verification stays on. Resumable: clips with landmarks are skipped. Two passes: up to 100 train clips
per word first (spread over signers), then everything else.  python fetch_popsign21.py [--signs write --cap-only 8]
"""
import argparse, http.client, json, os, re, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = "https://signdata.cc.gatech.edu/data/popsign_v2_1/game"
RAW = ROOT / "datasets/popsign21/raw"
FEAT = "sign_to_speech/landmarks/features_popsign21"
OUT = HERE / "popsign21_manifests"
NAME = re.compile(r'href="([A-Za-z0-9_.\-]+\.mp4)/?"')


def get(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetcher"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data, size = r.read(), r.headers.get("Content-Length")
            if size and len(data) != int(size):
                raise OSError("short read")
            return data
        except http.client.IncompleteRead as e:
            # some listings arrive without exactly the 5514-byte page footer; every file row is there
            if url.endswith("/") and e.expected == 5514 and e.partial.rstrip().endswith(b"</tr>"):
                return e.partial
            err = e
            time.sleep(5 * (attempt + 1))
        except (OSError, http.client.HTTPException) as e:
            err = e
            time.sleep(5 * (attempt + 1))
    print("failed", url, err, flush=True)
    return None


def spread(names, cap):
    """First cap names, taking signers in turn."""
    by = {}
    for n in sorted(names):
        by.setdefault(n.split("-")[0], []).append(n)
    rows = [by[k] for k in sorted(by)]
    return [r[i] for i in range(max(map(len, rows), default=0)) for r in rows if i < len(r)][:cap]


assert spread(["a-x-1.mp4", "a-x-2.mp4", "b-x-1.mp4"], 2) == ["a-x-1.mp4", "b-x-1.mp4"]


def have(cid):
    return (ROOT / FEAT / f"{cid}.npy").exists()


def download(sign, split, names):
    d = RAW / split / sign / Path(names[0]).stem  # one folder per chunk: processing one must not delete the next
    d.mkdir(parents=True, exist_ok=True)

    def fetch(n):
        if (d / n).exists():
            return
        data = get(f"{BASE}/{split}/{sign}/{n}")
        if data:
            (d / n).write_bytes(data)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, names))
    return d


def process(sign, split, names, tag, d):
    clips = [{"clip_id": f"popsign21-{split}-{Path(n).stem}", "path": str(d / n), "video_path": str(d / n), "gloss": sign,
              "source": "popsign", "signer_id": "popsign:" + n.split("-")[0], "split": "train", "popsign_split": split,
              "motion_path": None, "pose_path": None, "gate_set": False} for n in names if (d / n).exists()]
    if clips:
        mf = OUT / "_tmp.json"
        mf.write_text(json.dumps({"clips": clips}))
        pr = subprocess.Popen([sys.executable, "-m", "sign_to_speech.landmarks.extract", "--manifest", str(mf), "--allow-video",
                               "--features-dir", FEAT, "--workers", os.environ.get("POPSIGN_WORKERS", "10"), "--report", str(OUT / "_report.json")], cwd=ROOT)
        try:
            pr.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            print("extract hung", sign, split, flush=True)
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(pr.pid)])
    ok = [c for c in clips if have(c["clip_id"])]
    (OUT / f"{sign}_{split}_{tag}.json").write_text(json.dumps({"clips": ok}))
    print(time.strftime("%m-%d %H:%M"), f"{sign} {split}: {len(ok)}/{len(names)} clips", flush=True)
    if len(ok) >= 0.85 * len(clips):
        shutil.rmtree(d, ignore_errors=True)
    elif len(clips) >= 20:  # extraction itself is broken: stop before downloading more
        sys.exit(f"extraction failed for {sign} {split}; videos kept in {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", nargs="*")
    ap.add_argument("--cap-only", type=int, default=0)
    a = ap.parse_args()
    signs = a.signs or json.loads((HERE / "_popsign_v21_summary.json").read_text())["exact_new_vs_matched"]
    assert all(re.fullmatch(r"[a-z0-9_]+", s) for s in signs), signs
    OUT.mkdir(exist_ok=True)
    passes = [(["train"], a.cap_only or 100)] + ([] if a.cap_only else [(["train", "val", "test"], 0)])
    def jobs():
        for splits, cap in passes:
            for sign in signs:
                for split in splits:
                    page = get(f"{BASE}/{split}/{sign}/")
                    if page is None:
                        continue
                    page = page.decode("utf-8", "replace")
                    if "</html>" not in page and not page.rstrip().endswith("</tr>"):
                        print("listing cut short", sign, split, flush=True)
                    names = sorted(set(NAME.findall(page)))
                    if cap:
                        names = spread(names, cap)
                    total = len(names)
                    names = [n for n in names if not have(f"popsign21-{split}-{Path(n).stem}")]
                    # a few misses in a split already run are clips with no detectable hands: don't retry
                    if len(names) < 0.1 * total and any(OUT.glob(f"{sign}_{split}_all_*.json")):
                        continue
                    for i in range(0, len(names), 100):
                        yield sign, split, names[i:i + 100], f"{cap or 'all'}_{i}_{int(time.time())}"

    # download the next chunk while the current one is being extracted
    with ThreadPoolExecutor(1) as pool:
        it = jobs()
        job = next(it, None)
        fut = pool.submit(download, *job[:3]) if job else None
        while job:
            d = fut.result()
            cur, job = job, next(it, None)
            fut = pool.submit(download, *job[:3]) if job else None
            process(*cur, d)
    print("POPSIGN21 DONE", flush=True)


if __name__ == "__main__":
    main()
