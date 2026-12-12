# ADNUM C10 — paired Euler/HLLC flux Jacobians and DG residual action

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorDG main 2aed01c092f0e8d1a1e3970128f74f999c900822. Traditional numerical methods only.

## Method and integration

The new importable module tensordg.euler_linearization exposes physical_flux_jacobian (3x3), hllc_flux_jacobian (3x6, left/right conservative states), and dg_rhs_jvp (same modal shape as input). Analytic, centered finite differences and AD are matched to the existing physical_flux, Davis HLLC and unlimited modal DG RHS. For U=(rho,m,E), v=m/rho, p=(gamma-1)(E-m²/(2rho)), dv=(dm-v drho)/rho, dp=(gamma-1)(dE-v dm+v² drho/2). Differentiate F=(m,mv+p,v(E+p)) explicitly. For HLLC, differentiate S_L/R using selected min/max branches, a_K=rho_K(S_K-v_K), S_M=(p_R-p_L+v_L a_L-v_R a_R)/(a_L-a_R), then star density a_K/(S_K-S_M), star momentum/energy and F_K+S_K(U*_K-U_K). The explicit chain rule is not an AD engine. AD uses batched jacrev of the existing flux and jvp of the existing residual. FD uses centered scaled perturbations, validating both perturbed states. The analytic DG action assembles volume and interface actions locally; periodic flux cancellation and transmissive boundary derivatives are tested, no global matrix. Default production solver, limiter and time stepping unchanged. FP64 positive density/pressure above clamps; other HLLC speed estimates, shock/limiter derivatives, near-vacuum and degenerate star-state robustness not qualified.

## Reproduction and provenance

CPU AMD EPYC 9V74, x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, one thread, FP64. Isolated source replay, not full-package CI. Selected existing functions copied from fixed base and character-length/FNV-1a fingerprints verified: primitive_to_conservative 183/6dcb7f6e; primitive_fields 219/ee01e515; physical_flux 296/7034af20; sound_speed 208/6330da5b; davis_wave_speeds 797/f76a5141; hllc_flux 2200/72cf0e6b; euler_dg_1d._operators 1138/6ea1e5db; _rhs 873/21f652fe. Isolated WAVE_SPEEDS contains only Davis. New source, test and benchmark blobs match tested local files. 16 targeted tests passed (18 upstream torch.jit deprecation warnings).

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_euler_linearization.py
python -m benchmarks.adnum_c10
python -m benchmarks.adnum_c10 --memory --output c10_memory.json
base64 -d docs/benchmarks/adnum_c10_evidence.json.gz.b64 | gzip -d > c10_original.json
base64 -d docs/benchmarks/adnum_c10_memory.json.gz.b64 | gzip -d > c10_memory_original.json
```

Original decoded timing/evidence SHA256 f974c34fba6ec4ad50cbb7f1acc7e8896a3c5f3cf2151cd260c8a4e2a1e72a0d; memory SHA256 01e3d56eca3bb4a201aa519680a95dac35cc57e3de8a0d7be229fd62c91868ec. Lossless full timing samples, acoustic and one-sided step sweep recorded. No fabricated accelerator measurements.

## Numerical accuracy and physical anchor

Tests include physical eigenvalues v-c,v,v+c; four HLLC flux branches; equal-speed/non-smooth contact control; periodic and transmissive P0-P3 residual actions; positive-state rejection; disabled AD on both non-AD paths. 189 timed calls (27 configurations x 7 measurements after 3 warmups). Max relative AD vs analytic 3.6548e-16, FD vs analytic 7.7444e-11 over seeded admissible states.

Independent linearized acoustic PDE anchor about rho=1,p=1,v=.3. Right acoustic eigenvector (1,v+c,H+vc) times exact sine cell averages; compare the spatial DG RHS action against - (v+c) times the exact derivative of that sine. P0 grid 32/64/128: relative errors 0.0980696781, 0.0490742444, 0.0245420499; observed orders 0.99884 and 0.99971. AD and analytic coincide; FD close. Maximum averaged conservative action over periodic cells 4.441e-16 in this anchor. This is first-order P0 spatial linearized consistency, not a high-order nonlinear time-evolution result.

## Non-smooth counterexample (separate from smooth accuracy gate)

Stationary contact: left (rho,m,E)=(1,0,2.5), right=(.5,0,2.5); direction (0,1,0,0,.5,0). HLLC mass flux has unequal one-sided directional limits 1 and .5. At h=1e-8 the measured positive/negative/central values are 1/.5/.75. Analytic branch choice and AD give 1; coordinate FD Jacobian times direction gives .750000249. As h decreases, centered directional FD approaches .75 rather than the selected AD derivative. There is no unique classical derivative at this switching point. This is a verified counterexample to treating centered FD as an unconditional oracle; not proof that all FD failures in C08 have this cause. No smoothing and no altered physical flux.

## Cost, median ms

|Operator|Batch/cells|Analytic|FD|AD|
|---|---:|---:|---:|---:|
|Physical Jacobian|32|0.1039|0.2148|0.8001|
|Physical Jacobian|256|0.1238|0.2698|0.7696|
|Physical Jacobian|4096|0.4392|1.1239|1.3464|
|HLLC Jacobian|32|0.8259|0.8540|3.1565|
|HLLC Jacobian|256|1.0560|1.2469|3.5311|
|HLLC Jacobian|4096|5.1618|9.1236|8.2403|
|P2 DG JVP|24|2.0382|2.0074|7.7396|
|P2 DG JVP|192|2.3045|2.3609|8.9257|
|P2 DG JVP|1536|5.4492|4.1067|10.4746|

HLLC AD/analytic cost 3.82,3.34,1.60; largest measured AD about 1.11x faster than FD, not analytic. P2 action includes basis setup/validation and is not the full Jacobian comparison; FD action is cheapest at 1536. No full-solver speedup claim. These are full local Jacobians or directional actions, not scalar objective forward/backward 3x metrics.

## CPU RSS high water

Six independent Linux processes, three 32-interface warmups then one target HLLC response, input allocated before baseline. RSS high-water increment includes allocator behavior; only one probe/configuration, not steady-state or complete solver memory.

|Interfaces|Method|Increment MiB|Total peak MiB|
|---:|---|---:|---:|
|4096|analytic|8.750|263.414|
|4096|FD|12.625|267.262|
|4096|AD|6.000|319.020|
|32768|analytic|78.125|334.930|
|32768|FD|100.547|357.461|
|32768|AD|59.102|372.781|

AD incremental RSS smaller but absolute process peak largest due to runtime baseline. Output is 144 bytes/interface for all. Do not generalize the memory ranking without repeated full-environment tests.

## Remaining gates

Full checkout CI and independent rerun, additional admissibility/sonic/vacuum branch controls, actual nonlinear implicit Euler solve with matched preconditioner, shock/limiter and multidimensional verification, GPU/SDAA performance, developer-cost evidence and paper synthesis remain open. No claim of complete C10 qualification, engineering validation or publication readiness. Preserve C08 #976 separate draft and original gates.
