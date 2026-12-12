# ADNUM C08: paired sparse implicit DG Burgers solver

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base commit `6a00f2c2a3ade9e6c41ef2dbf2d98e28421bebaa`. Classical numerical methods, not neural-network training.

## Formulation and reusable assets

The new operator imports the existing modal Legendre basis, quadrature and weak Rusanov Burgers RHS; the original explicit solver is unchanged. For fixed dt, Crank–Nicolson solves R(y)=y-u-dt/2 [L(y)+L(u)]=0 with Jacobian I-dt/2 dL/dy. Newton uses identical sparse direct SciPy solves, backtracking and infinity-norm tolerance 1e-11 for every backend. The implementation rejects post-shock time and fails closed on nonconvergence; no limiter or shock qualification is claimed. CPU FP64 only, SciPy dev dependency, no new mandatory import of SciPy.

Three matched paths: (A) analytically differentiate the actual Rusanov flux and volume term; (B) central FD with population-scaled step 1e-6 times max(1,|u|) and periodic stencil coloring; (C) forward-mode JVP of the original spatial RHS with the same coloring, batched via vmap. Each cell depends on its immediate neighbors and itself. The cycle-square coloring has at most five colors, three for cell counts divisible by three; P2 with three colors needs only nine directions rather than 3N. Decode sparse block entries into CSR, not a global dense matrix. All three paths have O(N (p+1)^2) structural matrix storage for fixed p. The AD path uses the max/abs branch convention of Torch (half derivative of max at equal magnitudes and zero derivative of abs at zero). Ties need not have a unique classical derivative: equality of the selected generalized/branch derivative is not proof of differentiability. FD may cross a kink; the smooth random-state tests and pre-shock runs are the measured domain.

Public entry points (exported from root):
```python
from tensordg import BurgersImplicitOperator, solve_burgers_implicit
x, u, diagnostics = solve_burgers_implicit(64, degree=2, final_time=0.1,
                                            nsteps=205, derivative_backend="ad")
```
Set derivative_backend to analytic (default), fd, or ad. No change to existing explicit API.

## Reproduction and provenance

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_burgers_implicit.py
python -m benchmarks.adnum_c08
# If interrupted, resume in the same checkout and environment only:
python -m benchmarks.adnum_c08 --resume
python benchmarks/adnum_c08_memory.py
```

Local execution used isolated source replay, not full checkout CI (GitHub DNS unavailable in execution container). Exact trimmed function excerpts of base burgers_1d.py were verified by character length/FNV-1a: initial_profile 112/9adb4053, exact_profile 841/bf8cb99, _operators 1213/985a47f6, _rhs 1008/e3346852, burgers_error 1256/bb450e56. The new operator, tests and benchmark scripts were checked against remote Git blob hashes. Root API re-export is proposed and requires full-repo public API gate. CPU AMD EPYC 9V74, x86_64, Python 3.13.5, Torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64 and one thread.

The first timed execution hit the tool time limit after eight complete solver configurations; raw completed rows were saved. A resume-only addition to the benchmark script completed the last configuration and temporal sweep, with source and preceding evidence SHA recorded. No incomplete timing sample was used. One warmup, seven local Jacobian repeats and five full-solve repeats. All 11 targeted tests passed, including analytic/FD/AD on P0–P3, cyclic stencils, mass tangent, direction FD, branch ties and zero, non-AD path, convergence and failure. The original full evidence JSON is in the CPU reproducibility package (SHA256 `d28f44e159f37a50d56cb0c89ca098a2645d62f41de2cdf54ba65e4dffd0987f`); [compact checked-in record](adnum_c08_cpu_summary.json) retains all measured timing samples rounded to ns, diagnostics and memory rows. Full numerical profiles and Newton histories are in the original JSON. No synthetic or GPU measurements.

## Quantitative results

### Correctness

63 timed local Jacobians, max relative AD vs analytic 1.048e-16; FD vs analytic 8.610e-11. 45 timed complete solves: all final state differences below 4.50e-16 relative to analytic, max final residual 2.220e-12, max average mass drift 1.111e-16. Same Newton corrections for each backend. Characteristic reference solution is independent of the numerical spatial and temporal discretization.

| Cells | Steps to t=.1 | Relative L2 | Observed combined refinement order | Corrections |
|---:|---:|---:|---:|---:|
|16|26|9.9594921848e-4|—|52|
|32|72|1.3328034478e-4|2.9016|144|
|64|205|1.8227049235e-5|2.8703|410|

dt approximately proportional to h^1.5, so temporal error is controlled at the same nominal rate as P2 spatial error; this is combined refinement, not an isolated spatial-order proof. The fixed-64-cell temporal sweep uses analytic CN with 512 steps as same-spatial-grid time reference. Relative modal-state errors at 4/8/16/32/64 steps: 2.334118e-3, 6.040537e-4, 1.523439e-4, 3.806672e-5, 9.410474e-6; pairwise temporal orders 1.950/1.987/2.001/2.016. The last finite reference introduces small reference error. No unconditional stability claim.

### Timing (median ms)

| Cells | Analytic Jacobian | Colored FD | Colored AD | AD/analytic |
|---:|---:|---:|---:|---:|
|48|0.535187|1.162584|3.654416|6.83|
|384|0.629860|1.414214|3.861178|6.13|
|3072|1.552002|6.322172|8.367659|5.39|

| Cells | Analytic solve | FD solve | AD solve | AD/analytic |
|---:|---:|---:|---:|---:|
|16|71.396223|98.245983|237.313782|3.32|
|32|220.695725|302.097518|705.719898|3.20|
|64|683.722400|865.364679|2173.771698|3.18|

Whole timing includes operator setup, integration and final characteristic error check. At 64 cells median derivative stages analytic/FD/AD 260.809/474.547/1717.102 ms; linear solve stages 71.275/65.688/79.146 ms. Approximately 79% of AD end-to-end time is derivative/assembly stage; independent medians are not an exact additive decomposition. All three methods use the same iteration counts; no net speed benefit from AD, and even FD is faster here. Future work: local flux Jacobian AD, cached transforms, structured residual/JVP and preconditioner. Ratios refer to full sparse Jacobians and matched solver time, not a scalar forward-plus-backward 3x criterion.

### Sparse memory

Single independent Linux process per configuration, 3 small (12-cell) warmups then one target setup and Jacobian call; ru_maxrss baseline and high-water increment include runtime/allocator effects, not exact tensor memory or full solve peak.

| Cells | Method | Increment MiB | Total peak MiB |
|---:|---|---:|---:|
|3072|Analytic|4.625|265.273|
|3072|FD|11.125|272.164|
|3072|AD|8.500|331.844|
|24576|Analytic|37.637|298.039|
|24576|FD|85.598|346.645|
|24576|AD|83.309|406.594|

At 24576 cells (73728 DOFs), all outputs have 663552 structural entries and measured CSR storage 8257540 bytes (~7.875 MiB); a theoretical dense FP64 array of that shape would require 40.5 GiB (not allocated or measured). The sparsity benefit applies to all three methods, not uniquely AD. AD total RSS is highest here, and AD vs FD incremental RSS is smaller. No production memory claim.

## Research limits

Smooth pre-shock periodic 1-D only; no discontinuous solutions, shock limiter, entropy-stability qualification, multi-dimensional or GPU/SDAA implicit solve. No independently validated larger time step stability benefit versus explicit method. Original explicit solver remains default and unchanged. Full-package CI, public API gate, independent rerun, fixed-mesh versus h/dt-separated order, warmed/repeated memory, and additional large-scale/accelerator comparison remain open. No claims of publication readiness. Record the negative performance result alongside derivative correctness.
