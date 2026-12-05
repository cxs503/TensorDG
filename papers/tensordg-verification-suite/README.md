# TensorDG 2D convergence-order verification suite (m30264)

Grid-convergence study of three canonical 2D DG problems at polynomial degrees
P1/P2/P3, metric = relative L2 error against an analytic reference:

| case | problem | ladder (n) | time integrator |
|---|---|---|---|
| heat | transient diffusion, homogeneous Dirichlet, exact eigenmode | 4, 8, 16, 32 (all degrees) | Crank-Nicolson, dt = 1e-4, T = 0.01 |
| advection | periodic linear advection, trig profile, v = (1, 0.5) | 4, 8, 16, 32 (all degrees) | RK4, cfl = 0.08, T = 0.5 |
| rotation | LeVeque cosine bell, rigid rotation omega = 2 pi, one revolution | P1: 16, 32, 64, 128; P2/P3: 16, 32, 64 | RK4, cfl = 0.5, T = 1 |

Criterion: observed order (least-squares slope of log2(error) vs log2(h))
within 0.5 of the theoretical order for every (case, degree) pair.
Theoretical order = k+1 for the smooth heat/advection data; for the rotation
case it is min(k+1, 2): the cosine bell is C^1 (in H^2 but not H^3), so the
DG L2 error is regularity-limited to O(h^2) at P2/P3 (the full design order
requires u in H^{k+1}). See `case.json` for the full argument.

## Files

- `run_convergence.py` -- one driver for all cases; chunked `--run` mode
  appends to `data/partial_runs.json`, `--assemble` writes the deliverables,
  `--probe` quantifies the heat CN time error (dt vs dt/2), `--fieldfig`
  renders the bell cross-section figure.
- `case.json` -- case specification (physics, parameters, solver, metric,
  theoretical orders).
- `data/convergence_table.json` -- **mission deliverable**: all 34 runs,
  per-pair orders, verdict.
- `data/time_error_probe.json` -- heat time-error probe (P3 n=16).
- `verdict.json` -- per-pair and overall PASS/FAIL.
- `figures/*.png` -- error-vs-h plots + bell cross-section.
- `gen_report.py` -- builds the paper-grade report JSON from the suite JSON
  (every number injected, zero hand-copy).

## Reproduction

From the repo root (`PYTHONPATH=.`), run the chunks (each < 120 s locally):

```
python3 papers/tensordg-verification-suite/run_convergence.py --run heat 1 4,8,16,32
python3 papers/tensordg-verification-suite/run_convergence.py --run heat 2 4,8,16
python3 papers/tensordg-verification-suite/run_convergence.py --run heat 2 32
python3 papers/tensordg-verification-suite/run_convergence.py --run heat 3 4,8,16
python3 papers/tensordg-verification-suite/run_convergence.py --run heat 3 32   # T=0.005 (see case.json)
python3 papers/tensordg-verification-suite/run_convergence.py --probe
python3 papers/tensordg-verification-suite/run_convergence.py --run advection 1 4,8,16,32
python3 papers/tensordg-verification-suite/run_convergence.py --run advection 2 4,8,16
python3 papers/tensordg-verification-suite/run_convergence.py --run advection 2 32
python3 papers/tensordg-verification-suite/run_convergence.py --run advection 3 4,8,16
python3 papers/tensordg-verification-suite/run_convergence.py --run advection 3 32
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 1 16,32
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 2 16,32
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 3 16
python3 papers/tensordg-verification-suite/run_convergence.py --fieldfig
# heavy rotation configs (cluster, stage_dir = minimal checkout):
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 1 64,128
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 2 64
python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 3 32,64,128
python3 papers/tensordg-verification-suite/run_convergence.py --assemble
python3 papers/tensordg-verification-suite/gen_report.py
```

Notes:
- The (heat, P3, n=32) run uses T = 0.005 (halved step count); the relative
  L2 error of the eigenmode is T-invariant to O(T h^{2k}).
- rotation n = 8 is excluded (bell spans 1.2 cells, pre-asymptotic).
- rotation P2/P3 stop at n = 64: the n = 128 runs need ~4.2 h (P2) / ~8.4 h (P3)
  single-threaded on the contended cluster node, beyond the 2 h job cap; the
  3-point ladders suffice for the |observed - theoretical| < 0.5 criterion.
- rotation n = 64/128 exceed the local short-test budget (single-threaded
  ~150 s to ~22 min per config) and were run on the cluster (cj7683/cj7684/cj7685)
  with the same driver; merge their `data/partial_runs.json` before `--assemble`.
