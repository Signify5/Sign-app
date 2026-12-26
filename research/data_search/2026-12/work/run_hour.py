import os, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
env = dict(os.environ, POPSIGN_WORKERS="14", LANDMARK_MAX_SIDE="1280", PYTHONIOENCODING="utf-8",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")  # ~1 GB -> 0.26 GB commit per worker
env.pop("SSLKEYLOGFILE", None)  # Norton's per-process pipe breaks ssl in workers
with open(here / "popsign21.log", "a") as log:
    p = subprocess.Popen([sys.executable, "-u", str(here / "fetch_popsign21.py")], stdout=log, stderr=log, env=env)
    try:
        p.wait(float(sys.argv[1]) if len(sys.argv) > 1 else 3600)
    except subprocess.TimeoutExpired:
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=log)
        print("HOUR UP, stopped", file=log)
