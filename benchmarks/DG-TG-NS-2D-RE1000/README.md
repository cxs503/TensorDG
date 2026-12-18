# Benchmark Audit: DG-TG-NS-2D-RE1000 (R1 Independent Verification)

## 1. Case Introduction
**Case**: 2D Taylor-Green Vortex Decay at Re=1000.
**Physics**: Incompressible Navier-Stokes equations in the low-Mach limit. The flow is driven by the initial velocity field $u = -\sin(\pi x)\cos(\pi y)$, $v = \cos(\pi x)\sin(\pi y)$ on a periodic domain.
**Geometry**: Periodic domain $[0, 2]^2$ (one full wavelength of $\sin(\pi x)$).
**Parameters**:
- Reynolds Number ($Re$): 1000
- Mesh: $32 \times 32$ cells
- Polynomial Degree ($k$): 2 (P2)
- Final Time ($t$): 5.0
- CFL: 0.3
- Sound Speed ($c$): 10.0 (Mach $\approx 0.1$)

## 2. Methodology
**Solver**: TensorDG Navier-Stokes DG solver (BR1/SIPG viscous flux, HLLC inviscid flux, SSP-RK3 time integration).
**Implementation**: The benchmark script `run.py` initializes the TGV field, runs the solver for $t=5$, and evaluates the $L_2$ error of velocity components $(u, v)$ against the exact analytical solution.
**Reference Solution**:
$$u(x,y,t) = -\sin(\pi x)\cos(\pi y) e^{-2\nu \pi^2 t}$$
$$v(x,y,t) = \cos(\pi x)\sin(\pi y) e^{-2\nu \pi^2 t}$$
At $(0.25, 0.25)$ and $t=5$: $u \approx -0.453$, $v \approx 0.453$.

## 3. Parameter Table
| Parameter | Value | Unit |
|---|---|---|
| Re | 1000 | - |
| ncells | 32x32 | - |
| degree | 2 | - |
| final_time | 5.0 | s |
| cfl | 0.3 | - |
| c_sound | 10.0 | m/s |

## 4. Results Comparison
| Quantity | Reference (Ref) | Computed (Got) | Rel. Error | Tolerance | Verdict |
|---|---|---|---|---|---|
| $L_2$ Error $u$ | - | 0.017426 | 1.74% | 5.0% | **PASS** |
| $L_2$ Error $v$ | - | 0.017426 | 1.74% | 5.0% | **PASS** |
| $u(0.25, 0.25, 5)$ | -0.453009 | -0.457944 | 1.09% | - | **PASS** |
| $v(0.25, 0.25, 5)$ | 0.453009 | 0.454987 | 0.44% | - | **PASS** |

**Analysis**: The computed $L_2$ errors are 1.74%, well below the 5% tolerance. The point-wise errors at $(0.25, 0.25)$ are also small (1.09% and 0.44%). The results are reproducible and consistent with the previous run (m32944).

## 5. Convergence & Sensitivity
- **Domain Correction**: The original proposal used a $[0,1]^2$ domain with periodic BCs, which is incompatible with the anti-periodic TGV field ($k=\pi$). The corrected $[0,2]^2$ domain resolves this boundary kink, reducing errors from ~14-26% to 1.74%.
- **Low-Mach Limit**: Using $c=10$ ensures the Mach number is low ($M \approx 0.1$), allowing the compressible solver to accurately track the incompressible exact solution.

## 6. Failure Modes & Artifacts
- **Failure Mode**: Using $[0,1]^2$ domain causes severe boundary errors. Using $c \approx 1$ (high Mach) introduces acoustic waves that degrade accuracy.
- **Artifacts**:
  - `benchmarks/DG-TG-NS-2D-RE1000/results.json`
  - `benchmarks/DG-TG-NS-2D-RE1000/audit.json`
  - `benchmarks/DG-TG-NS-2D-RE1000/verdict.json`
