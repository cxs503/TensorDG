# Cluster n315: torch 2.13.0 multithreaded SIGBUS on long DG time integrations

Status: **open defect in the node environment** (not in TensorDG solver code).
Recorded 2026-12-13 by m31942 (benchmark DG-EULER-RIEMANN-2D-CONF3, R1).

## Symptom

Long single-process torch CPU time integrations (2-D Euler modal DG,
`benchmarks/riemann_2d_cks1998.run_riemann_2d`, 32x32 P2, t=0.25, ~1258
SSP-RK3 steps) crash with **SIGBUS** (rc 135) or **SIGSEGV** (rc 139) after
some number of steps when run multithreaded on cluster node **n315**
(loongarch64, 128 cores, torch **2.13.0**, numpy 2.0.1, python 3.11).

## Evidence (all jobs dispatched via the compute gate, no node pinning)

| job | config | threads | outcome |
|---|---|---|---|
| cj11056 | 32x32 P2 t=0.25 leg | 16 | SIGBUS (rc 255 in ps table; log rc=255, no python traceback) |
| cj11057 | 64x64 P2 t=0.25 leg | 32 | same failure mode |
| cj11062 | probe: import + basic ops | 16 | import and small ops OK (crash is not at import) |
| cj11065 | probe: 8x8/16x16/32x32-P2-t=0.05 all OK; 32x32 P2 t=0.25 | 16 | crash inside the t=0.25 run (step-count dependent) |
| cj11066 | probe: 32x32 P2 t=0.25 single-threaded, then 16-threaded | 1 / 16 | **1 thread: OK** (1258 steps, 144.5 s, flux-balance resid 6.0e-14); **16 threads: SIGSEGV (rc 139)** |

Short runs (<= ~250 steps) complete fine even with 16 threads; the crash
appears after many steps and is thread-count dependent. The local control
machine (loongarch64, torch **2.7.1**) runs the same workload multithreaded
without any crash, so the defect is specific to the node's torch 2.13.0
build (OpenMP path), not to the solver or the architecture.

## Workaround (verified)

Dispatch long single-process torch CPU jobs on this fleet with
`OMP_NUM_THREADS=1`. Measured cost of the affected legs at 1 thread on n315:
32x32 P2 t=0.25 = 132 s; 64x64 P2 t=0.25 = ~13-15 min (job cj11069).

## Follow-up

- Report to the fleet/infra owners: torch 2.13.0 loongarch64 OpenMP build
  corrupts memory on sustained single-process workloads.
- Re-test after any node environment change; until then, keep
  `OMP_NUM_THREADS=1` for long TensorDG legs on this fleet.
