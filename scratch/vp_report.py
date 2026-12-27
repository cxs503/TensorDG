"""Build and post the m35551 report for DG-EULER-VORTEX-PAIR-2D."""
import base64
import json
import os
from pathlib import Path

import numpy as np

D = Path("/root/tp-agent/work/m35551/benchmarks/DG-EULER-VORTEX-PAIR-2D")
r = json.loads((D / "results.json").read_text())
m = r["measured"]
meta = r["meta"]
rc = r["rel_error"]["total_circulation"]
rs = r["rel_error"]["separation"]
pc = r["pass"]["total_circulation"]
ps = r["pass"]["separation"]
verdict = r["verdict"]


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


figs = [
    {"name": "fig1_initial_vorticity.png",
     "caption": "Initial vorticity field: exact Gaussian-core pair (left) vs the P2 DG L2 projection at t=0 (right), 64x64. The projection smears the sharp core (r0=0.05 ~ 3 cells).",
     "png_base64": b64(D / "figures/fig1_initial_vorticity.png")},
    {"name": "fig2_final_field.png",
     "caption": "Final state t=1.0: vorticity field (left) and velocity field (right). The two counter-rotating vortices have merged into a single mixed region under the strongly compressible dynamics (max +omega and min -omega nearly coincident).",
     "png_base64": b64(D / "figures/fig2_final_field.png")},
    {"name": "fig3_evolution.png",
     "caption": "Vortex-center separation vs time (64x64 P2). Core-center measure (max |omega|) starts at the reference 0.5, rises to 0.754 by t=0.05, then collapses to 0.004 at t=1.0 as the vortices merge. The incompressible constant-separation law (0.5, green band = +/-1%) is not followed.",
     "png_base64": b64(D / "figures/fig3_evolution.png")},
]

md = f"""# FAIL — DG-EULER-VORTEX-PAIR-2D: total circulation conserved to roundoff, but vortex-pair separation not conserved (vortices merge under strongly compressible dynamics)

**Verdict: {verdict}** (round 1, mission 35551, anchor BENCH-DG-EULER-VORTEX-PAIR-2D)

## ① 案例介绍 (case / physics / parameters)

Two counter-rotating smooth-core vortices (Gaussian vorticity profile,
omega_i = Gamma_i/(pi r0^2) exp(-r^2/r0^2)) on a periodic unit square,
advanced with the inviscid 2-D Euler equations. Self-anchored references:
(1) total circulation = integral of vorticity = 0 (conservation law of
inviscid Euler on a periodic domain; the pair carries +Gamma and -Gamma);
(2) vortex-center separation = 0.5 (constant-separation orbit of an
equal-strength counter-rotating pair — an *incompressible* point-vortex result).

| parameter | value |
|---|---|
| domain | [0,1] x [0,1], periodic |
| ncells | 64 x 64 |
| degree (P) | 2 |
| CFL | 0.5 |
| final_time | 1.0 |
| n_vortices | 2 (Gamma = +1, -1) |
| core_radius r0 | 0.05 |
| vortex centers | (0.25,0.5), (0.75,0.5) |
| background | rho=1, p=1, gamma=1.4 |

## ② 方法与实现 (method / toolchain)

- Solver: `tensordg.euler_dg_2d.solve_euler_dg_2d` (TensorDG high-order
  modal DG, tensor-product Legendre basis, HLLC interface flux, SSP-RK3,
  L2 initial projection, float64, periodic). Reused as-is — no solver change.
- Run: 64x64 P2, cfl=0.5, t=1.0 -> **{meta['steps']} steps**, dt={meta['dt']:.3e},
  {meta['dofs']} DOF. Executed on the compute cluster (job cj16187, 16 cores,
  {r['wall_seconds']:.0f} s wall); a second job (cj16194) captured the field.
- Measurement: the DG solution (modal coefficients) is evaluated on a 512x512
  fine periodic grid; vorticity omega = dv/dx - du/dy via 2nd-order central
  differences; total circulation = sum(omega)*dA. Vortex center = **core
  center** (location of max/min omega) — chosen because the vorticity
  *centroid* is biased by the under-resolved P2 projection (0.373 at t=0 vs
  the exact 0.5, and it does not converge with resolution), whereas the core
  center is robust (0.5000 at t=0 for 32/64/128 cells).
- Reproduce: `PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-PAIR-2D/run.py`

## ③ 计算结果 (results, programmatic — zero hand-copy)

| quantity | ref | got | rel_error | tol | pass |
|---|---|---|---|---|---|
| total circulation (t=1.0) | 0.0 | {m['total_circulation']:.3e} | {rc:.3e} | 0.01 | {'PASS' if pc else 'FAIL'} |
| vortex-center separation (t=1.0) | 0.5 | {m['separation']:.6f} | {rs:.4f} | 0.01 | {'PASS' if ps else 'FAIL'} |

Supporting diagnostics at t=1.0: centroid-separation = {m['centroid_separation']:.4f};
core centers at {m['center_pos']} and {m['center_neg']} (nearly coincident —
the vortices have merged); omega_max={m['omega_max']:.1f}, omega_min={m['omega_min']:.1f};
+/- vorticity integrals = {m['pos_vorticity_integral']:.4f} / {m['neg_vorticity_integral']:.4f}.

Note on the circulation error normaliser: ref=0 makes |got-ref|/|ref|
undefined, so the error is normalised by the circulation scale Gamma=1.0
(i.e. rel_error = |got|/Gamma). The same rel_tol=0.01 is applied to the
separation (ref=0.5).

## ④ 结果图 (field contours + comparison)

See embedded figures: (1) initial vorticity exact vs DG projection;
(2) final vorticity + velocity field showing the merged state;
(3) separation vs time against the incompressible reference 0.5.

## ⑤ 注意点 (caveats / limitations)

- **Compressibility (root cause of the FAIL).** The specified parameters
  (Gamma=1, r0=0.05, rho=1, p=1) give a peak velocity ~ Gamma/(2 pi r0) ~ 3-7
  vs sound speed sqrt(1.4) ~ 1.18, i.e. Ma ~ 3-6: a *strongly compressible*
  flow. The reference separation=0.5 is the **incompressible** point-vortex
  constant-separation result and does not apply here. In the compressible
  regime the vortices emit acoustic waves, deform and merge (see fig 2/3), so
  the separation is not conserved. This is a **benchmark design issue, not a
  solver defect**.
- **Under-resolved core.** r0=0.05 is only ~3 cells wide at 64 cells, so the
  P2 L2 projection of the initial data is not design-order accurate (measured
  initial +vorticity integral 1.13 vs exact 1.0). This biases the vorticity
  centroid (hence the core-center measure is used).
- **Circulation reference is weak.** For a periodic, net-zero-circulation
  field, integral(omega) dA ~ 0 is nearly a property of the boundary
  condition; the meaningful statement is that the conservative scheme keeps
  it at roundoff (1.6e-17) over 3361 steps, which it does.
- Reference verification (step 0): ref total circulation=0 is a valid
  conservation statement and is matched to roundoff. ref separation=0.5 is
  valid only in the incompressible limit (and only approximately on a
  periodic domain, where image vortices perturb the orbit); it is NOT a valid
  reference for this compressible setup. No reference value was altered.

## ⑥ 误差判定 (error vs reference, explicit <3% answer)

- total circulation: rel_error = {rc:.1e} -> **< 3%: YES** (conserved to roundoff).
- vortex-center separation: rel_error = {rs*100:.1f}% -> **< 3%: NO** (99.2% >> 3%).
- **Overall: {verdict}.** The separation reference is an incompressible result
  applied to a compressible flow; the vortices merge. To make the benchmark
  physically consistent, either scale the circulation down so Ma << 1
  (e.g. Gamma ~ 0.05 -> peak velocity ~ 0.35, Ma ~ 0.3) so the incompressible
  constant-separation law applies, or re-derive the reference from the
  compressible dynamics. Fixing the solver is out of scope for this mission.
"""

report = {
    "title": "FAIL DG-EULER-VORTEX-PAIR-2D: circulation conserved to roundoff, separation not conserved (vortices merge, compressible)",
    "summary": (f"2D inviscid Euler vortex pair (64x64 P2, HLLC, SSP-RK3, t=1.0). "
                f"Total circulation conserved to roundoff (rel_err {rc:.1e}, PASS); "
                f"vortex-center separation {m['separation']:.4f} vs ref 0.5 (rel_err {rs*100:.1f}%, FAIL) "
                f"because the specified parameters give a strongly compressible flow (Ma~3-6) in which the "
                f"incompressible constant-separation reference does not apply and the vortices merge. "
                f"Benchmark design issue, not a solver defect."),
    "scenario_key": "DG-EULER-VORTEX-PAIR-2D",
    "mission_id": 35551,
    "tags": ["TensorDG", "benchmark", "euler", "vortex-pair", "conservation", "honest-fail", "BENCH-DG-EULER-VORTEX-PAIR-2D"],
    "markdown": md,
    "figures": figs,
}

out = Path("/tmp/report_m35551.json")
out.write_text(json.dumps(report))
print("report written:", out, "size_kb=", out.stat().st_size // 1024)
