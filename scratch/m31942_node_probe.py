"""m31942 node probe v2: isolate the SIGBUS on the cluster (loong64, torch 2.13).

Stages:
  A  basic torch ops (matmul + the solver's own einsum pattern with real shapes)
  B  run_riemann_2d 8x8  P1 t=0.01
  C  run_riemann_2d 16x16 P1 t=0.05
  D  run_riemann_2d 32x32 P2 t=0.05
Each stage prints a marker; the last marker present in the log localizes the
crash.  Exit code 0 only if every stage completed.
"""
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def stage(name, fn):
    print(f"STAGE {name} start", flush=True)
    t0 = time.time()
    fn()
    print(f"STAGE {name} ok ({time.time() - t0:.1f}s)", flush=True)


def main():
    import torch
    print(f"torch {torch.__version__} threads={torch.get_num_threads()}", flush=True)

    def a():
        x = torch.randn(512, 512, dtype=torch.float64)
        y = torch.randn(512, 512, dtype=torch.float64)
        z = x @ y
        # the solver's einsum pattern: coeff (nx,ny,k,l,v), basis (a,k)
        nx, ny, k, v, a = 8, 8, 3, 4, 5
        c = torch.randn(nx, ny, k, k, v, dtype=torch.float64)
        b = torch.randn(a, k, dtype=torch.float64)
        e = torch.einsum("xyklv,ak,bl->xyabv", c, b, b)
        assert torch.isfinite(z).all() and torch.isfinite(e).all()

    stage("A_basic_ops", a)

    from benchmarks.riemann_2d_cks1998 import run_riemann_2d

    def b():
        rec = run_riemann_2d(ncells=8, degree=1, final_time=0.01, cfl=0.2)
        print(f"  8x8 P1 t=0.01 steps={rec['steps']} "
              f"resid={rec['max_flux_balance_residual']:.2e}", flush=True)

    stage("B_8x8_P1_t001", b)

    def c():
        rec = run_riemann_2d(ncells=16, degree=1, final_time=0.05, cfl=0.2)
        print(f"  16x16 P1 t=0.05 steps={rec['steps']} "
              f"resid={rec['max_flux_balance_residual']:.2e}", flush=True)

    stage("C_16x16_P1_t005", c)

    def d():
        rec = run_riemann_2d(ncells=32, degree=2, final_time=0.05, cfl=0.2)
        print(f"  32x32 P2 t=0.05 steps={rec['steps']} "
              f"resid={rec['max_flux_balance_residual']:.2e}", flush=True)

    stage("D_32x32_P2_t005", d)

    def e():
        rec = run_riemann_2d(ncells=32, degree=2, final_time=0.25, cfl=0.2)
        print(f"  32x32 P2 t=0.25 steps={rec['steps']} "
              f"resid={rec['max_flux_balance_residual']:.2e} "
              f"wall={rec['wall_seconds']:.1f}s", flush=True)

    stage("E_32x32_P2_t025", e)

    print("ALL_STAGES_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
