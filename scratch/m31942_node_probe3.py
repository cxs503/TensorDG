"""m31942 node probe v3: characterize the SIGBUS (step-count dependent).

  G  32x32 P2 t=0.25 with OMP_NUM_THREADS=1 (thread-race hypothesis)
  F1..F3  32x32 P2 t=0.25 with 16 threads (determinism / crash localization)

Each sub-run prints start/ok markers; the log localizes the crash.
"""
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.riemann_2d_cks1998 import run_riemann_2d  # noqa: E402


def run_once(tag: str) -> bool:
    print(f"RUN {tag} start (threads={os.environ.get('OMP_NUM_THREADS')})",
          flush=True)
    t0 = time.time()
    rec = run_riemann_2d(ncells=32, degree=2, final_time=0.25, cfl=0.2)
    print(f"RUN {tag} ok steps={rec['steps']} wall={time.time() - t0:.1f}s "
          f"resid={rec['max_flux_balance_residual']:.2e}", flush=True)
    return True


def main():
    import torch
    print(f"torch {torch.__version__}", flush=True)

    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        run_once("G_single_thread")
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        print("G FAILED (python-level)", flush=True)

    os.environ["OMP_NUM_THREADS"] = "16"
    torch.set_num_threads(16)
    for i in (1, 2, 3):
        try:
            run_once(f"F{i}_16_threads")
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            print(f"F{i} FAILED (python-level)", flush=True)
    print("PROBE_V3_DONE", flush=True)


if __name__ == "__main__":
    main()
