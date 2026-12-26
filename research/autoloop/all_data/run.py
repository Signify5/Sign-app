"""Run the all-data queue. Resumable: finished runs are skipped, interrupted ones resume from their checkpoint."""
import ctypes, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / sys.argv[1] if len(sys.argv) > 1 else HERE  # lane folder, each with its own queue and results
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep while this process runs
sys.exit(subprocess.call([sys.executable, "-u", "research/autoloop/run_queue.py", "--queue", str(DIR / "queue.json"),
                          "--results", str(DIR / "results.jsonl"), "--no-wait"], cwd=HERE.parents[2]))
