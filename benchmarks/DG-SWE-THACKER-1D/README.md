# DG-SWE-THACKER-1D Benchmark

## Problem Description

1D Thacker (1981) parabolic-basin oscillation for the nonlinear shallow water equations (SWE).

### Physics

The shallow water equations on a parabolic bed:

```
∂h/∂t + ∂(hu)/∂x = 0
∂(hu)/∂t + ∂(hu² + ½gh²)/∂x = -gh ∂z_b/∂x
```

with bed elevation:

```
z_b(x) = -h₀(1 - x²/R²),  x ∈ [-R, R]
```

### Exact Solution

The **planar-surface sloshing** solution (Thacker 1981, Comm. Pure Appl. Math. 34(4), 543-552):

```
η(x,t) = η_c(t) + s(t)·x
u(x,t) = -(A·ω·R/(2h₀))·sin(ωt)
h(x,t) = η(x,t) - z_b(x)
```

where:
- `ω = √(2gh₀)/R` (oscillation frequency)
- `s(t) = (A/R)·cos(ωt)` (free-surface tilt)
- `η_c(t) = h₀ + A²/(4h₀)·sin²(ωt)` (center elevation)

The free surface stays **planar** (tilted) while oscillating. The velocity is spatially uniform.

**Note:** The benchmark spec originally cited the parabolic-surface solution
`η(x,t) = h₀(1-x²/R²)·cos(ωt)`, but this does NOT satisfy the SWE. The planar-surface
solution above is the correct exact solution verified against PDE residuals.

### Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| R | 1.0 | Basin half-width |
| g | 9.81 | Gravity (m/s²) |
| h₀ | 1.0 | Reference depth (m) |
| A | 0.5 | Oscillation amplitude |
| CFL | 0.5 | CFL number |
| degree | 2 | Polynomial degree (P2) |
| ncells | 64 | Number of cells |
| final_time | 0.5 | Simulation time (s) |
| omega | 4.4294 | Oscillation frequency (rad/s) |
| Period | 1.4189 | Oscillation period (s) |

### Numerical Method

- **Solver:** TensorDG 1D SWE (modal Legendre DG)
- **Flux:** HLL Riemann solver with Audusse hydrostatic reconstruction
- **Time stepping:** SSP-RK3
- **Boundary conditions:** Exact analytic boundary flux (open ends)
- **Bed slope:** Exact analytic slope at quadrature points
- **Positivity filter:** Zhang-Shu scaling limiter (well-balanced)

## Results

### Primary Metric: Free-Surface L2 Error

| Quantity | Value | Tolerance | Status |
|----------|-------|-----------|--------|
| η relative L2 error | 0.0122% | < 3.0% | ✅ PASS |
| u relative L2 error | 0.000002% | - | ✅ PASS |
| h relative L2 error | 0.0039% | - | ✅ PASS |
| Mass conservation | 0.0% | < 1e-6% | ✅ PASS |
| Energy conservation | 0.034% | < 0.1% | ✅ PASS |

### Convergence Study

The exact solution has a linear free surface (degree 1 in x), so both P1 and P2
converge at order 2 (error dominated by flux discretization, not basis approximation):

| Degree | N=20 | N=40 | N=80 | N=160 | EOC |
|--------|------|------|------|-------|-----|
| P1 | 0.1259% | 0.0313% | 0.0078% | 0.0019% | ~2.0 |
| P2 | 0.1258% | 0.0313% | 0.0078% | 0.0019% | ~2.0 |

Both P1 and P2 have nearly identical errors because the solution is degree 1.

## Reproduction

```bash
cd /root/tp-agent/work/m31360
PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/run.py
```

## Tests

```bash
cd /root/tp-agent/work/m31360
PYTHONPATH=. python3 -m pytest tests/test_thacker_1d_benchmark.py -v
```

## Files

- `run.py` - Benchmark driver
- `results.json` - Computed results
- `verdict.json` - Pass/fail verdict
- `../../tests/test_thacker_1d_benchmark.py` - Regression tests

## References

1. Thacker, W. C. (1981). "Some exact solutions of the nonlinear shallow-water equations."
   Comm. Pure Appl. Math. 34(4), 543-552.
2. Audusse, E., Bouchut, F., Bristeau, M.-O., Klein, R., & Perthame, B. (2004).
   "A fast and stable well-balanced scheme with applications to open-channel flows."
   Comput. Methods Appl. Mech. Engrg. 193(7-9), 727-761.
3. Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics*,
   3rd ed., Springer.
