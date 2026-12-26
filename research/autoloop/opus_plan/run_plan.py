"""Run queue.json through run_queue.py, LANES entries at a time, refreshing the report and run cards.

  venv/Scripts/python.exe research/autoloop/opus_plan/run_plan.py
Resumable: finished entries are skipped, interrupted training resumes from its per-epoch checkpoint.
Never runs two distillations or two pretrains together (GPU / RAM), and only starts a second run
when enough memory is free. Create a file named STOP next to this script to start nothing new.
"""
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = str(ROOT / "venv/Scripts/python.exe")
RES = HERE / "results.jsonl"
LANES = 2  # runs at once; the second waits until enough memory is free
# shortcut: fixed guess at what a second run needs; tune if it is refused with memory to spare.
MIN_FREE_RAM_GB, MIN_FREE_COMMIT_GB = 5.0, 10.0


def done():
    if not RES.exists():
        return set()
    return {r["name"] for r in map(json.loads, filter(str.strip, RES.read_text().splitlines())) if r.get("ok")}


def flag(e, key):
    f = e["flags"]
    return f[len(f) - 1 - f[::-1].index(key) + 1] if key in f else ""


def heavy(e):
    """Resource class that must not run twice at once, or None."""
    if "--distill-from" in e["flags"]:
        return "distill"
    if "wide_pretrain" in flag(e, "--manifest"):
        return "pretrain"
    return None


def eligible(e, queue, finished, running):
    if e["name"] in finished or e["name"] in running:
        return False
    init = flag(e, "--init-backbone-from")
    if init:
        if not (ROOT / init).is_file():
            return False
        parent = Path(init).parent.name.removeprefix("auto_")
        if parent in {q["name"] for q in queue} and parent not in finished:
            return False
    busy = {heavy(q) for q in queue if q["name"] in running} - {None}
    return heavy(e) not in busy


def free_memory_gb():
    """(available physical RAM, available commit) in GB."""

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("phys", "avail_phys", "page", "avail_page", "virt", "avail_virt", "ext")
        ]

    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.avail_phys / 2**30, s.avail_page / 2**30


def call(*cmd):
    return subprocess.call([PY, *cmd], cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


def run_entry(e):
    nxt = HERE / f"next_{e['name']}.json"
    nxt.write_text(json.dumps([e]))
    call("research/autoloop/run_queue.py", "--queue", str(nxt), "--no-wait", "--results", str(RES))
    nxt.unlink(missing_ok=True)


def log(*msg):
    print(time.strftime("%m-%d %H:%M"), *msg, flush=True)


def main():
    try:  # ask Windows not to idle-sleep while this process runs (per process, no system setting changed)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass
    queue = json.loads((HERE / "queue.json").read_text())
    running, attempts, not_before = {}, {}, {}
    waiting_for_memory = False
    while True:
        for name, t in list(running.items()):
            if not t.is_alive():
                del running[name]
                ok = name in done()
                log("finished" if ok else "FAILED", name)
                if not ok:  # earlier runs failed when Windows briefly blocked a torch DLL
                    not_before[name] = time.time() + 300
                call(str(HERE / "report.py"))
                call("research/autoloop/make_run_cards.py")
        stop = (HERE / "STOP").exists()
        finished = done()
        todo = [e for e in queue if not stop and attempts.get(e["name"], 0) < 3 and eligible(e, queue, finished, running)]
        ready = [e for e in todo if not_before.get(e["name"], 0) <= time.time()]
        if ready and len(running) < LANES:
            e = min(ready, key=lambda e: attempts.get(e["name"], 0))
            ram, commit = free_memory_gb()
            if running and (ram < MIN_FREE_RAM_GB or commit < MIN_FREE_COMMIT_GB):
                if not waiting_for_memory:
                    log(f"second run waiting for memory: free RAM {ram:.1f} GB, free commit {commit:.1f} GB")
                waiting_for_memory = True
            else:
                waiting_for_memory = False
                name = e["name"]
                attempts[name] = attempts.get(name, 0) + 1
                log("start", name, "attempt", attempts[name], f"(free RAM {ram:.1f} GB, commit {commit:.1f} GB)")
                running[name] = threading.Thread(target=run_entry, args=(e,))
                running[name].start()
                time.sleep(180)  # let it finish loading data before judging memory again
                continue
        if not running and not todo:
            break
        time.sleep(30)
    log("STOP file found" if (HERE / "STOP").exists() else "PLAN FINISHED", len(done()), "of", len(queue))


if __name__ == "__main__":
    sys.exit(main())
