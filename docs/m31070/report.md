# DG-LAMB-OOSEN-VORTEX Benchmark Report (m31070)

## 1. Case Introduction
- **Physics**: 2D compressible Navier-Stokes Lamb-Oseen vortex (exact viscous vortex decay).
- **Parameters**: `mu=0.01`, `rho0=1.0`, `Gamma=1.0`, `gamma=1.4`, `degree=2`, `ncells=16`, `final_time=1.0`, `t0_init=0.5`.
- **Solver**: `tensordg.ns_dg_2d.solve_navier_stokes_dg_2d` (DG/BR1, calorically perfect gas).
- **Tolerance**: 5% relative error for L2 v_theta, v_theta(r=0.2), and circulation(r=0.4).

## 2. Method & Implementation
- **Initial Condition**: Lamb-Oseen vortex at `t0=0.5` with centrifugal-balance pressure.
- **Boundary Conditions**: Periodic in both x and y.
- **Discretization**: Modal DG with BR1 viscous flux formulation.
- **Time Integration**: SSP-RK3 with CFL=0.2 (convective) and viscous stability limit.

## 3. Results
| Quantity | Reference | Got | Rel Error | Pass (5%) |
|----------|-----------|-----|-----------|-----------|
| L2 v_theta (annulus) | - | 0.1298 | 12.98% | FAIL |
| v_theta(r=0.2) | 0.5030 | 0.5334 | 6.03% | FAIL |
| Circulation(r=0.4) | 0.9817 | 0.8334 | 15.10% | FAIL |
| v_r max | 0.0 | 0.1581 | - | - |
| v_r L2 | 0.0 | 0.0536 | - | - |

## 4. Analysis
- **L2 Error**: 12.98% exceeds 5% tolerance.
- **Point Value**: v_theta(r=0.2) error is 6.03%, slightly over tolerance.
- **Circulation**: 15.10% error indicates significant loss of circulation or numerical diffusion.
- **Radial Velocity**: v_r max=0.158 is non-negligible, suggesting spurious radial flow (acoustic transients or viscous discretization error).
- **Performance**: Solver took 2215 steps (dt~1.6e-4) for t=0.5 duration, indicating severe diffusive CFL limitation.

## 5. Limitations & Next Steps
- **Compressibility**: The compressible solver may introduce acoustic waves not present in the incompressible Lamb-Oseen solution.
- **Viscous Discretization**: BR1 scheme may need refinement for low Reynolds number flows.
- **Next Steps**: 
  1. Test with lower Gamma (closer to incompressible limit).
  2. Increase t0_init to reduce initial gradients.
  3. Consider using an incompressible solver or low-Mach correction.
  4. Perform grid convergence study if solver speed allows.

## 6. Artifacts
- `benchmarks/DG-LAMB-OOSEN-VORTEX/results.json`: Raw results.
- `benchmarks/DG-LAMB-OOSEN-VORTEX/verdict.json`: Verdict summary.
- `benchmarks/DG-LAMB-OOSEN-VORTEX/state_final.pt`: DG coefficient tensor (if available).
