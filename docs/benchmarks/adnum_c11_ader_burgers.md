# ADNUM C11 — local CK time derivatives and conservative one-step Burgers DG

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorDG 43edbd6ff9dad6d96194cf385582fb9e0f8a9728. No model training.

## Numerical method

New opt-in AderBurgers uses the existing modal Legendre quadrature and smooth pre-shock Burgers initial/reference profiles. Local CK predictor at volume quadrature nodes and both faces is a cubic temporal Taylor polynomial, with spatial jets evaluated from the original modal polynomial. For z=(u,a=u_x,b=u_xx,c=u_xxx), u_t=-ua, u_tt=2ua²+u²b, u_ttt=-6ua³-9u²ab-u³c. The AD route differentiates the first component of the spatial jet flow F=(-ua,-a²-ub,-3ab-uc,0) using nested jvp to obtain the second and third time derivatives; the truncated last component cannot influence these orders. Thus AD replaces the expanded high-order temporal formulas, not all spatial differentiation. The conservative weak corrector integrates volume flux and one shared Rusanov interface flux over four temporal Gauss points, then updates the original modal coefficients in one step. Same predictor/corrector, quadrature, timestep and numerical flux for both backends. P2/P3 smooth periodic verification only; not general implicit space-time ADER, limiter, shock or arbitrary-order qualification. No change to existing RK solver.

## Reproduction and provenance

Local CPU FP64 one thread, Python 3.13.5, torch 2.10.0+cpu. Git clone unavailable (DNS); reused the reduced original Burgers function replay from C08, not full repository import. The existing basis, initial and error reference functions are used; new code/test/benchmark/diagnostic hashes verified against local execution. Initial smoke test found initial-projection parentheses error (matrix multiply precedence), fixed before final tests. First combined test+benchmark call hit command timeout after all records were written; final separate complete benchmark rerun exited zero; only clean rerun timing data used. 7 targeted tests pass. No full-package CI claim.

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_ader_burgers.py
python -m benchmarks.adnum_c11
python -m benchmarks.adnum_c11_diagnostics
base64 -d docs/benchmarks/adnum_c11_cpu_evidence.json.gz.b64 | gzip -d > c11_archive.json
```

Lossless JSON-value archive includes all final timing samples and diagnostic rows; decoded compact SHA256 9f197bd2a8582674f3e2404fa9d17551fd042a59b946e43f37d5b4cfc4a182a2. Original pretty JSON SHA256 c11_evidence.json 2bcec21d77a976b09efbacd237a469e4518f4a83077139c8333b4fc89a3d411a; diagnostics 9e625ba580fa604ab02d069801ce42a804eda085334ae0b193ab073c1d3db54e.

## Actual CPU results

42 time-jet timings (3 point counts x 2 backends x 7 repeats), max per-order relative difference 1.334e-16. Median ms, analytic/AD: 32 .045668/3.351857; 256 .053678/3.866314; 4096 .149139/4.747015. Independent local cubic characteristic solve predicts errors 4.81145e-6,3.06654e-7,1.93452e-8,1.21456e-9 for dt .08,.04,.02,.01. Local predictor orders 3.9718/3.9866/3.9935. This is the point predictor remainder, not isolated global temporal convergence at fixed DG mesh.

60 complete paths (P2/P3, 12/24/48 cells, 2 methods, 5 repeats), all pass. t=.05, cfl=.18, pre-shock exact characteristic comparison. Max mass drift 1.665e-16; matched final relative difference recorded zero. P2 relative L2 errors 7.993886e-4/1.055358e-4/1.382987e-5, orders 2.921/2.932. P3 5.390701e-5/3.518589e-6/2.320372e-7, orders 3.937/3.923. Joint mesh/time refinement. P3 complete median ms analytic/AD 12.926/130.305,25.494/259.358,58.143/530.212. AD does not accelerate these explicit formulas.

Five independent FD steps of exact local characteristic solution: third derivative relative errors h=1e-2/1e-3/1e-4/1e-5/1e-6: 6.832e-4/6.864e-6/6.064e-4/.21127/394.14. This is a separate derivative reference sweep, not a matched third FD time-stepping solver. Four process RSS probes; at 32768 points analytic/AD incremental 2.750/13.500 MiB, absolute peak 256.414/328.523 MiB. Single probe/configuration, not whole trajectory memory.

## Limits

Independent full checkout CI and rerun, actual high-order general systems/ADER space-time predictor, limiter and shock cases, isolated global temporal convergence, optimized jet propagation and GPU remain open. No universal stability or publication claim.
