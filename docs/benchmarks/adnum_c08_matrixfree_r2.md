# ADNUM C08-R2 — matrix-free Newton–Krylov with matched derivative actions

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Existing C08 main base 2aed01c092f0e8d1a1e3970128f74f999c900822. Initial matrix-free PR head 52abede2aa65945ca22f21b036d4c8e1cef3fd0c. No neural network training.

## Method and implementation

Keep the existing modal DG/Rusanov spatial operator, Crank–Nicolson residual R(y)=y-u-dt/2[L(y)+L(u)], nonlinear tolerance 1e-11, Newton/backtracking policy and default direct linear solver. The optional matrixfree backend uses GMRES with analytic stencil action, direction-normalized FD action or torch.func.jvp of the same RHS. Same analytic block-Jacobi preconditioner in the three paths. This is hybrid AD, not an entirely AD-built solver. Fixed preconditioner LU factors are reused in each correction. The AD and FD paths build only the analytic diagonal blocks, not the full stencil derivative. CSR row/column indices are lazy and never allocated by the matrix-free path; colored seeds remain lazy. The analytic action retains local stencil blocks. All methods still have O(N) storage for fixed degree. The Krylov stopping gate is a recomputed residual for the supplied action; this is NOT an independent exact Jacobian oracle for FD.

## Reproduction and provenance

Local CPU isolated replay, AMD EPYC 9V74, x86_64, Python 3.13.5, Torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64, one thread. Container cannot resolve github.com, so no full repository checkout/CI. Selected base burgers_1d.py function excerpts match original fingerprints in C08 report: initial_profile 112/9adb4053, exact_profile 841/bf8cb99, _operators 1213/985a47f6, _rhs 1008/e3346852, burgers_error 1256/bb450e56. Original new tests 13 passed; optimized tests 17 passed; combined original sparse implicit and optimized matrix-free tests 28 passed (18 upstream Torch deprecation warnings). Original and new solver/test blobs checked against GitHub. Full original records with histories retained in local reproduction archive. Compact evidence contains every timing sample rounded to microseconds, maxima of numerical diagnostics, iteration counts and all memory rows. Decode:

```sh
base64 -d docs/benchmarks/adnum_c08_matrixfree_evidence.json.gz.b64 | gzip -d > summary.json
# SHA256 of decoded summary.json:
# f76220a8cccae0023d8b7c04db18d38a290bbd76dd0d7013d3b4375ff3b45953
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_burgers_implicit.py tests/test_burgers_matrixfree.py
python -m benchmarks.adnum_c08_matrixfree --cells 16 --output solve16.json
python -m benchmarks.adnum_c08_matrixfree --cells 32 --linear matrixfree --output solve32mf.json
python -m benchmarks.adnum_c08_matrixfree --cells 64 --linear direct --output solve64direct.json
python -m benchmarks.adnum_c08_correction
python -m benchmarks.adnum_c08_matrixfree_memory
```

For initial PR implementation replay use original head 52abede2aa65945ca22f21b036d4c8e1cef3fd0c with the updated batch benchmark script (record its distinct hash). Run each 16/32-cell combination. An initial 32-cell batch reached tool time limit before its final AD matrix-free configuration was saved; previous completed records preserved, missing configuration rerun separately. No incomplete timing sample used.

## Full implicit solve (median ms)

One warmup + five measured solves/configuration. 60 original and 60 optimized timed solves, all 120 passed. Original 16 and 32 cells all six combinations; optimized 16 all six, 32 only matrix-free, 64 only direct. At 16/32/64, nsteps=26/72/205, final_time=.1. Do not interpret missing combinations as zero or use timing ratios across different revisions as a controlled final comparison.

|Cells|Revision|Direct analytic|Direct FD|Direct AD|MF analytic|MF FD|MF AD|
|---:|---|---:|---:|---:|---:|---:|---:|
|16|initial|71.108|99.500|250.125|137.361|336.259|1413.007|
|32|initial|214.628|282.221|693.208|362.346|956.344|3533.851|
|16|optimized|70.014|97.915|234.455|128.058|347.325|1415.297|
|32|optimized|NOT_RUN|NOT_RUN|NOT_RUN|358.060|924.011|3840.490|
|64|optimized|625.436|833.261|1947.867|NOT_RUN|NOT_RUN|NOT_RUN|

Max relative final-state difference vs analytic direct <=1.515e-13, mass drift <=2.301e-14, final residual <=2.222e-12. Same nonlinear correction counts 52/144/410 for measured configurations. Characteristic solution errors remain 9.95949e-4, 1.33280e-4, 1.82270e-5. Small problem optimization is not a robust AD time improvement. 64-cell MF full path remains unmeasured. Full-solve timings exclude final characteristic error computation.

## Large single linear correction (median ms)

P2, 384/3072/24576 cells, prescribed modal coefficient state and artificial RHS cos(u), dt=.01/n (not a physical time evolution). All timings include operator construction. Independent analytic sparse direct correction and exact analytic residual audit (<1e-8 for relative residual and relative correction error). One warmup + five measured samples/configuration. 80/90 passes, 10 failed FD-JVP cases retained.

|DOFs|Direct analytic|Direct FD|Direct AD|MF analytic|MF FD|MF AD|
|---:|---:|---:|---:|---:|---:|---:|
|1152|2.224|3.262|6.136|2.738|8.344 FAIL|22.018|
|9216|9.943|14.921|16.779|8.354|14.692|37.810|
|73728|84.348|131.742|111.672|51.860|74.396 FAIL|82.884|

At 73728 DOFs, MF AD vs direct AD 1.347x speedup (25.78% time saving), but MF analytic still faster (1.60x vs MF AD). All analytic and AD matrix-free corrections required five GMRES iterations; exact analytic relative residual <=2.270e-12. FD-JVP failed the independent analytic audit at 1152 and 73728 DOFs (max relative correction errors 1.5993e-8 and 1.2445e-6). Approximate FD actions can cross piecewise Rusanov flux branches; this is a plausible cause, not yet a verified root cause. Do not claim FD intrinsically fails. FD perturbation and branch sensitivity need follow-up without retuning gates. The solver recomputed residual is not independent of its chosen action.

## RSS (single correction, Linux high water)

Each configuration independent process, three small warmups then one target run. One sample per configuration; allocator effects and runtime baseline matter. Not a full trajectory peak. Both use AD; only linear strategy differs.

|DOFs|Direct increment MiB|MF increment MiB|
|---:|---:|---:|
|1152|0.250|0.000|
|9216|7.625|1.250|
|73728|74.969|27.168|

At largest scale, incremental RSS reduced 63.76%; absolute process peak 405.55 -> 358.11 MiB (11.70% less). Direct stored CSR 8257324 bytes plus row/column indices 10616832 bytes; MF measured zero global CSR and indices, still has local blocks, vectors and AD runtime. Small probe zero increment does not mean zero memory.

## Status and limitations

The crossover is a single-correction CPU observation, not a full-solver acceleration claim or GPU result. Keep default analytic direct path. Draft until full-package CI and independent review, with missing 64-cell matrix-free trajectory, FD failure analysis and wider conditions explicitly open. No shock, multidimensional, GPU/SDAA, engineering or publication-readiness claims. Preserve all failure data and original tolerance.
