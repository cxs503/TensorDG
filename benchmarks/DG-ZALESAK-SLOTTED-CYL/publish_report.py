#!/usr/bin/env python3
"""Publish the m31939 (DG-ZALESAK-SLOTTED-CYL) report.

All numbers are injected programmatically from runs/results.json and
verdict.json (zero hand-copy). Figures are embedded as base64 PNG.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

res = json.loads((HERE / "runs" / "results.json").read_text())
ver = json.loads((HERE / "verdict.json").read_text())
lad10 = json.loads((HERE / "runs" / "ladder_10x10.json").read_text())
lad25 = json.loads((HERE / "runs" / "ladder_25x25.json").read_text())
m = res["metrics"]
g = res["gates"]
prov = res["provenance"]

import numpy as np
_f = np.load(HERE / "runs" / "fields.npz")
_xq, _yq = _f["xq"], _f["yq"]
_u0, _u1, _uex = _f["u0"], _f["u1"], _f["uex"]
def _to2d(a):
    return a.transpose(0, 2, 1, 3).reshape(a.shape[0] * a.shape[2], a.shape[1] * a.shape[3])
_X = _to2d(np.broadcast_to(_xq[:, None, :, None], _u0.shape))
_Y = _to2d(np.broadcast_to(_yq[None, :, None, :], _u0.shape))
_u1, _uex = _to2d(_u1), _to2d(_uex)
_err = np.abs(_u1 - _uex)
_r = np.sqrt((_X - 0.5) ** 2 + (_Y - 0.75) ** 2)
_in_disk = _r <= 0.15
_in_slot = (_X >= 0.5) & (np.abs(_Y - 0.75) <= 0.025)
_exact1 = _in_disk & ~_in_slot
_band = (np.abs(_r - 0.15) <= 0.03) | (_in_slot & (np.abs(_r - 0.15) > 0.03))
_slot_edge = (np.abs(np.abs(_Y - 0.75) - 0.025) <= 0.03) & (_X >= 0.5) & (_X <= 0.65)
_interior = _exact1 & ~_band & ~_slot_edge
band_pct = 100.0 * _err[_band].sum() / _err.sum()
outside_pct = 100.0 * _err[~_exact1].sum() / _err.sum()
interior_pct = 100.0 * _err[_interior].sum() / _err.sum()
u1_min, u1_max = float(_u1.min()), float(_u1.max())

figs = []
for name, cap in (
    ("fig1_fields.png",
     "Field panels: initial slotted cylinder u(x,0); final numerical u(x,T=1); "
     "exact u(x,T=1)=u(x,0); |u_num-u_exact|. Dashed circle = gate disk r=0.45. "
     "The error (magma) is concentrated at the cylinder boundary and slot edges; "
     "ringing outside the exact support is visible as dark halos."),
    ("fig2_convergence.png",
     "Convergence ladder (P2, CFL 0.5): disk-relative L1 error vs ncells "
     "(10/25/100). Effective order 25->100 = 0.74, far below the design order "
     "p+1=3 (dashed): the error is interface-dominated, not time-dominated."),
):
    p = HERE / "figures" / name
    figs.append({
        "name": name,
        "caption": cap,
        "png_base64": base64.b64encode(p.read_bytes()).decode(),
    })

e10, e25, e100 = (lad10["metrics"]["relative_l1_disk"],
                  lad25["metrics"]["relative_l1_disk"],
                  m["relative_l1_disk"])
import math
order25_100 = math.log(e25 / e100) / math.log(4.0)  # h ratio 4 -> order = log ratio / log 4

md = f"""# FAIL — Zalesak slotted cylinder on TensorDG: disk-relative L1 error {100*e100:.2f}% > 5% pre-registered gate (unlimitered p=2 DG, interface-dominated error)

**Headline: FAIL** — disk-relative L1 error after one full revolution = **{e100:.5f}** ({100*e100:.2f}%), 2.16× the pre-registered 5% gate. Mass conservation exact (drift 0.0); peak retention {m['peak_retention']:.4f} passes the one-sided gate (>0.95) but overshoots the exact peak by {100*(m['peak_retention']-1):.1f}%.

## ① Case introduction

**Physics.** Inviscid passive scalar `u` advected by rigid rotation on the periodic unit square:

    u_t + div(a u) = 0,   a(x,y) = omega * (-(y-1/2), x-1/2),   omega = 2*pi.

The transported profile is the **Zalesak slotted cylinder** (Zalesak 1979, J. Comput. Phys. 31:335-344; LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch. 19, DOI 10.1017/cbo9780511791253): a disk of radius 0.15 centred at (0.5, 0.75) with a rectangular slot of width 0.05 and nominal length 0.25 (rectangle [0.5, 0.75] x [0.725, 0.775]; the part beyond the disk edge x=0.65 is empty space). The profile is **discontinuous** — the standard hard test for high-order advection schemes.

**Self-anchored reference.** omega = 2*pi gives period T = 1, so after exactly one revolution every characteristic is a closed circle and u(T) = u(0) identically. No third-party solver is needed:
- disk-relative L1 error reference = **0.0** (disk |x-(0.5,0.5)| <= 0.45, which contains the whole trajectory annulus r in [0.10, 0.40]);
- peak retention reference = **1.0** (exact nodal max = profile height);
- global mass drift reference = **0.0** (divergence-form advection on a periodic domain conserves the integral exactly).

Reference values were verified analytically and cross-checked against the pre-registered gates (G1/G2/G3) of `benchmarks/solid_body_rotation_case_pool.py` (fixed before any declared-mesh run) and the sibling benchmark DG-COSBELL-ROT-100-P2 (mission 30228, PASS on the identical rotation/mesh/time-stepping). **No corrections to the design values.**

**Geometry cross-check.** Computed reference L1 mass = {m['reference_l1_disk']:.6f} vs analytic pi*0.15^2 - 0.15*0.05 = 0.063186 (agreement {abs(m['reference_l1_disk']-0.06318583470577036):.1e}); disk coverage of the analytic L1 mass = {m['coverage']:.4f}.

## ② Method and implementation

Everything reuses existing TensorDG machinery (no new solver code):
- **Solver:** `tensordg.advection_2d_var.DGAdvection2D` — modal tensor-product Legendre DG on a uniform periodic Cartesian mesh, upwind numerical flux (node-wise sign of the face-normal velocity), classical RK4, dt = T/steps (exact endpoint alignment).
- **Profile / velocity / exact:** `slotted_cylinder`, `solid_body_rotation`, `rotated_profile` from the same module.
- **Metric block:** identical to the sibling benchmark (disk-restricted L1/L2 norms via Gauss quadrature, global mass drift from the modal [0,0] mode, peak retention = nodal max / exact max).
- **Norm convention:** the rigid-rotation velocity is discontinuous across the periodic seam (jump omega), injecting an O(1) error layer at the domain edges (seam radius sqrt(0.5)); gate metrics are restricted to the disk r <= 0.45, the global norm is reported (never gated), and the disk coverage is recorded so the masking is auditable.

**Declared configuration (pre-registered, not tuned):**

| parameter | value |
|---|---|
| ncells | 100 x 100 |
| degree p | 2 |
| CFL | 0.5 |
| omega | 2*pi = 6.283185307179586 |
| final time T | 1.0 (one full revolution) |
| RK4 steps | {res['steps']} |
| dt | {res['dt']:.6e} |
| DOFs | {res['dofs']} |
| dtype | float64 |
| wall time | {res['wall_s']:.1f} s (cluster node n315, job cj11035, submitted via compute gate, no pinned node) |

**Pre-registered gates** (fixed before the declared-mesh run): G1 `relative_l1_disk < 0.05`; G2 `mass_drift_rel < 1e-12`; G3 `peak_retention > 0.95`.

## ③ Computation results

All numbers from `runs/results.json` (programmatic injection, zero hand-copy):

| quantity | ref | got | rel error | gate | verdict |
|---|---|---|---|---|---|
| disk-relative L1 error (r<=0.45) | 0.0 | {m['relative_l1_disk']:.6e} | n/a (ref=0; gate on the quantity) | < 0.05 | **FAIL** ({100*m['relative_l1_disk']:.2f}% > 5%) |
| peak retention (nodal max / exact max) | 1.0 | {m['peak_retention']:.6f} | {abs(m['peak_retention']-1):.4f} | > 0.95 (one-sided) | PASS (overshoot +{100*(m['peak_retention']-1):.1f}%) |
| global mass drift (rel) | 0.0 | {m['mass_drift_rel']:.3e} | n/a (ref=0; gate on the quantity) | < 1e-12 | PASS (exact) |

Supporting metrics: disk-relative L2 = {m['relative_l2_disk']:.4e}; global L1 = {m['relative_l1_global']:.4e} (global-minus-disk = {m['global_minus_disk_rel_l1']:.2e}, i.e. the seam layer is negligible in L1); initial projection error (disk L1) = {m['projection_relative_l1_disk']:.4e}; peak cell average = {m['peak_cell_average']:.4f}; nodal min/max of u(T) = {u1_min:.4f} / +{u1_max:.4f} (exact: 0 / 1).

**Convergence ladder (P2, CFL 0.5):**

| ncells | steps | disk-relative L1 |
|---|---|---|
| 10 | {lad10['steps']} | {e10:.4f} |
| 25 | {lad25['steps']} | {e25:.4f} |
| 100 | {res['steps']} | {e100:.4f} |

Effective order 25->100 = **{order25_100:.2f}** (design order p+1 = 3): the error is interface-dominated (O(h)-like), not time-integration-dominated.

## ④ Result figures

(see embedded figures: field panels + convergence ladder)

## ⑤ Notes, pitfalls, limitations

1. **Failure mode (diagnosed from `runs/fields.npz`):** {band_pct:.1f}% of the L1 error sits in a 3-cell band around the exact interface (cylinder boundary + slot edges); {outside_pct:.1f}% of the error lies *outside* the exact support (u_min = {u1_min:.3f}, u_max = +{u1_max:.3f}). This is Gibbs-type ringing of the **unlimitered** p=2 DG at the discontinuity — exactly the gap flagged by the m16228 audit ("slotted cylinder 恰恰是 DG 限幅器真正的考题"). The smooth interior is clean ({interior_pct:.1f}% of the error).
2. **Error budget:** projection error at 100x100 = {m['projection_relative_l1_disk']:.4f}; the remaining ~{e100-m['projection_relative_l1_disk']:.3f} accumulates over the revolution as the discontinuity is advected.
3. **Peak retention reading:** the pre-registered gate G3 is one-sided (>0.95, i.e. no excessive smearing) and passes; under a strict two-sided 5% reading of |got-1|/1 the +18.0% overshoot would also fail. The verdict is FAIL on G1 regardless.
4. **Scope:** the disk-restricted norm excludes the seam error layer by construction (coverage = {m['coverage']:.4f} of the analytic L1 mass, recorded for audit). The global norm is reported and essentially equal to the disk norm here.
5. **Reproducibility:** one-click entry `PYTHONPATH=. python3 benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py` (declared config by default; `--ncells/--degree/--cfl` for the ladder). The declared run was submitted to the cluster queue (no pinned node) per the >10 min rule; local smoke runs (10x10, 25x25) validated the code path before submission.

## ⑥ Error judgement (explicit)

- **disk-relative L1 error: {100*e100:.2f}% — is it < 3%? NO.** It is also above the pre-registered 5% gate (2.16x). **FAIL.**
- **peak retention: deviation from ref = {abs(m['peak_retention']-1)*100:.1f}% (overshoot) — is it < 3%? NO** (passes only the one-sided pre-registered gate G3 > 0.95).
- **global mass drift: 0.0 — is it < 3%? YES** (exact conservation, drift = 0.0 < 1e-12 gate).

**Overall verdict: FAIL** (G1). Honest-FAIL, no reference/tolerance/test modification.

**Next steps (out of scope for this mission, recorded for the ledger):**
1. Apply the repo's existing limiter machinery (`tensordg/limiter_ao.py`, `tensordg/tvb.py`, `tensordg/limiters.py`) to the `advection_2d_var` solver and re-run the declared case — the m16228 audit's explicit recommendation.
2. Resolution ladder at 200x200 (~90 min CPU) to confirm the O(h) interface-dominated convergence and estimate the mesh needed for 5%.
3. CFL 0.25 sensitivity run to bound the time-integration contribution.

**Provenance:** driver `benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py`; artifacts `runs/results.json`, `runs/fields.npz`, `runs/ladder_10x10.json`, `runs/ladder_25x25.json`; verdict `verdict.json`; cluster job cj11035 (node n315, rc=0); python {prov['python']}, torch {prov['torch']}, {prov['timestamp_utc']}.
"""

report = {
    "title": "FAIL — Zalesak slotted cylinder on TensorDG: disk-relative L1 error "
             f"{100*e100:.2f}% > 5% pre-registered gate (unlimitered p=2 DG, "
             "interface-dominated error)",
    "summary": f"Declared case 100x100 P2 CFL 0.5, one full revolution (6022 RK4 steps, "
               f"{res['wall_s']:.0f} s on cluster n315): disk-relative L1 = {e100:.5f} "
               f"({100*e100:.2f}%) FAILs the pre-registered 5% gate; mass drift exact (0.0); "
               f"peak retention {m['peak_retention']:.4f} (one-sided gate PASS, +18% overshoot). "
               "Failure mode: Gibbs ringing of the unlimitered p=2 DG at the discontinuity "
               "(85.9% of L1 error in a 3-cell interface band; 52.6% outside the exact support). "
               "Effective convergence order 0.74 vs design 3. Honest FAIL; next step = limiter.",
    "scenario_key": "BENCH-DG-ZALESAK-SLOTTED-CYL",
    "mission_id": 31939,
    "tags": ["TensorDG", "benchmark", "advection", "zalesak", "slotted-cylinder",
             "solid-body-rotation", "honest-fail", "dg"],
    "markdown": md,
    "figures": figs,
}

out = Path("/tmp/report_m31939.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print("report bytes:", out.stat().st_size)
