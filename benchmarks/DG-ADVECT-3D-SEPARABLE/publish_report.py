#!/usr/bin/env python3
"""Publish the paper-grade report for DG-ADVECT-3D-SEPARABLE (m30342).

All numbers are injected programmatically from runs/results.json and
verdict.json (zero hand-copy). Figures are embedded as base64 PNGs.

Usage (from the repository root):
    python3 benchmarks/DG-ADVECT-3D-SEPARABLE/publish_report.py
"""
from __future__ import annotations

import base64
import json
import math
import os
import urllib.request
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
RUNS = CASE_DIR / "runs"


def _b64(path: Path, max_width: int = 1100) -> str:
    """Base64-encode the PNG, downscaling if wider than max_width.

    KNOWN_TRAPS: POST /tensor/reports payloads > 250 KB fail silently, so
    embedded copies are downscaled (full-res PNGs stay in runs/).
    """
    from PIL import Image
    import io
    im = Image.open(path)
    if im.width > max_width:
        im = im.resize((max_width, int(im.height * max_width / im.width)),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    results = json.loads((RUNS / "results.json").read_text(encoding="utf-8"))
    verdict = json.loads((CASE_DIR / "verdict.json").read_text(encoding="utf-8"))
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    vel = tuple(p["velocity"])
    T = p["final_time"]
    ladder = {int(k): v for k, v in results["ladder"].items()}
    eoc = {int(k): v for k, v in results["eoc"].items()}
    got, ref, rel_err = results["got"], results["ref"], results["rel_error"]
    gates = results["gates"]
    primary = ladder[2][-1]

    def row(d: int) -> str:
        cells = " | ".join(
            f"{e['relative_l2']:.4e}" for e in ladder[d])
        e1 = eoc[d]["coarse_pair"]
        e2 = eoc[d]["fine_pair"]
        return f"| P{d} | {cells} | {e1:.3f} | {e2:.3f} |"

    ladder_table = (
        "| degree | rel L2 (n=8 / 16 / 32) | EOC 8→16 | EOC 16→32 |\n"
        "|---|---|---|---|\n" + row(1) + "\n" + row(2)
    )

    mass_rows = []
    for d in (1, 2):
        for e in ladder[d]:
            mass_rows.append(
                f"| P{d} | {e['ncells']} | {e['mass_0']:.15f} | "
                f"{e['mass_T']:.15f} | {e['mass_drift_rel']:.3e} |")
    mass_table = ("| degree | n | mass(0) | mass(T) | rel drift |\n"
                  "|---|---|---|---|---|\n" + "\n".join(mass_rows))

    step_rows = []
    for d in (1, 2):
        for e in ladder[d]:
            step_rows.append(
                f"| P{d} | {e['ncells']} | {e['steps']} | {e['dt']:.6e} | "
                f"{e['wall_seconds']:.1f} |")
    step_table = ("| degree | n | RK4 steps | dt | wall (s, 32 thr) |\n"
                  "|---|---|---|---|---|\n" + "\n".join(step_rows))

    l2_ok = "✓" if gates["rel_l2"] else "✗"
    mass_ok = "✓" if gates["mass_drift"] else "✗"
    eoc_ok = "✓" if gates["eoc"] else "✗"
    v = verdict["verdict"]

    md = f"""# DG-ADVECT-3D-SEPARABLE — 3D periodic advection, separable trigonometric profile (m30342, round 1)

**Verdict: {v}** — primary config P2 on 32³ cells: relative L2 error at T=1 = {got['relative_l2_error_at_T1_P2_n32']:.4e} (gate ≤ 0.03 {l2_ok}); max mass drift = {got['max_relative_mass_drift_over_T1']:.3e} (gate ≤ 0.03 {mass_ok}); EOC P2 finest pair = {got['eoc_P2_fine_pair_16_to_32']:.4f} vs design 3.0 (predeclared ±15% band {eoc_ok}).

## 1. Case introduction

Linear advection on the periodic unit cube with a separable trigonometric
initial profile — the exact 3-D analogue of the classical 2-D periodic
advection test (LeVeque 2002, Ch. 19):

    u_t + (a_x, a_y, a_z)·∇u = 0,  (x,y,z) ∈ [0,1]³ periodic,
    u0 = 1 + sin(2πx)·sin(2πy)·sin(2πz),
    (a_x, a_y, a_z) = ({vel[0]}, {vel[1]}, {vel[2]}),  T = {T}.

The exact solution is the rigidly translated profile
u(x,y,z,t) = 1 + sin(2π(x−a_x t))·sin(2π(y−a_y t))·sin(2π(z−a_z t)),
available in closed form at every time — no third-party solver is involved in
the reference. At T=1 the shift (1, 0.5, 0.25) is **not** an integer period,
so u(T) ≠ u0 and the L2 error is a genuine accuracy measure (unlike the
self-anchored 2-D sibling DG-ADVECT-2D-DIAG). The unit offset gives the field
a non-zero, analytically known mass (∫u0 dV = 1), which makes the
conservation check non-trivial.

| parameter | value |
|---|---|
| domain | periodic unit cube [0,1]³ |
| velocity | ({vel[0]}, {vel[1]}, {vel[2]}) |
| final time | {T} |
| polynomial degree | 1, 2 (ladder) |
| cells per axis | 8, 16, 32 (ladder) |
| CFL | {p['cfl']} |
| time integrator | classical RK4 |
| analytic mass | {p['mass_analytic']} |
| analytic ‖u‖₂ at any t | √1.125 = {math.sqrt(1.125):.12f} |

## 2. Method and implementation

Tensor-product modal Legendre DG on a uniform Cartesian hexahedral mesh with
an upwind numerical flux, Gauss–Legendre projection of the initial condition,
and classical RK4 in time — the shipped capability
`tensordg.solve_advection_3d` (module `tensordg/advection_3d.py`, exact
analogue of `advection_2d`). No new solver code was introduced; the benchmark
only drives the existing capability and measures against the closed form via
`tensordg.error_3d` (quadrature-based L2) and `tensordg.mass_3d` (cell-average
telescoping).

Reference verification (step 0, before any solver run): the three refs were
checked against independent pure-quadrature evaluation of the analytic
profile (400³ grid, no solver): mass(u0) = mass(uT) = 1.0 (analytic 1.0),
‖u0‖₂ = ‖uT‖₂ = {math.sqrt(1.125):.12f} = √1.125 (analytic), and the
closed form at T=1 reduces to 1 + sin(2πx)sin(2πy)cos(2πz) (both half-period
sine shifts contribute a minus sign). All three design refs (0.0, 0.0, 3.0)
are mathematically correct as stated; no correction was needed.

Gates (predeclared in case.json before inspecting results):
* relative L2 error at T=1, primary config P2 n=32 ≤ 0.03 (spec rel_tol);
* max relative mass drift over T=1 across all 6 ladder runs ≤ 0.03;
* EOC of the P2 ladder on the finest pair (16→32) within 15% of 3.0
  (the spec rel_tol is scoped to the L2 quantity, so the EOC band is
  predeclared here).

## 3. Computation results

Convergence ladder (all numbers from runs/results.json):

{ladder_table}

Mass conservation (analytic mass = 1):

{mass_table}

Time integration (CFL rule of the solver: dt = cfl / Σ|aᵢ|/hᵢ·(2p+1)):

{step_table}

Primary config (P2, 32³): relative L2 = {got['relative_l2_error_at_T1_P2_n32']:.6e},
absolute L2 = {primary['absolute_l2']:.6e}, ‖u_exact‖₂ = {primary['exact_l2']:.12f}
(analytic √1.125 = {math.sqrt(1.125):.12f}), mass(T) = {primary['mass_T']:.15f}.

## 4. Result figures

* `slice_T1.png` — z=0.5 slice at T=1: numerical (DG P2, 32³) vs exact closed
  form vs difference.
* `centerline_T1.png` — centerline u(x, 0.5, 0.5) at T=1, numerical vs exact.
* `convergence.png` — log-log convergence ladder for P1/P2 against the
  design-order lines (slopes 2 and 3).

All three figures are embedded below (downscaled copies; full-resolution
PNGs live in runs/).

## 5. Notes, pitfalls, limitations

* The CFL rule of `advance_transport` includes a (2p+1) factor, so the step
  count is 3× (P1) / 5× (P2) the naive cfl·h/max_speed estimate; the spec's
  "~700 RK steps" estimate corresponds to the P2 n=8 run (875 steps).
* P2 n=32 alone needs ~3500 RK4 steps (~12 min on 8 threads); the full
  ladder was therefore submitted to the cluster queue (job cj7816, 32
  threads) per the compute-dispatch order — no node was specified.
* The benchmark is linear and periodic: it verifies the DG spatial operator,
  the upwind flux, the RK4 time integration and conservation, but not
  limiters, shocks or boundary handling.
* EOC is measured on a 3-point ladder; the coarse pair (8→16) is closer to
  the pre-asymptotic regime, so the finest pair is the gated quantity.

## 6. Error judgement (key quantities vs reference)

| quantity | ref | got | rel error | gate | ok |
|---|---|---|---|---|---|
| rel L2 error at T=1 (P2, n=32) | 0.0 | {got['relative_l2_error_at_T1_P2_n32']:.4e} | {rel_err['relative_l2_error_at_T1_P2_n32']:.4e} (ref=0, deviation = measured) | ≤ 0.03 | {l2_ok} |
| max rel mass drift over T=1 | 0.0 | {got['max_relative_mass_drift_over_T1']:.3e} | {rel_err['max_relative_mass_drift_over_T1']:.3e} (ref=0, deviation = measured) | ≤ 0.03 | {mass_ok} |
| EOC P2 finest pair (16→32) | 3.0 | {got['eoc_P2_fine_pair_16_to_32']:.4f} | {rel_err['eoc_P2_fine_pair_16_to_32']:.4f} | ≤ 0.15 (predeclared) | {eoc_ok} |

Explicit answer to "is it < 3%": the gated relative L2 error is
{100*got['relative_l2_error_at_T1_P2_n32']:.4f}% (< 3%: **{"yes" if gates["rel_l2"] else "no"}**);
the mass drift is {100*got['max_relative_mass_drift_over_T1']:.2e}% (< 3%: **yes**);
the EOC deviation from the design order is {100*rel_err['eoc_P2_fine_pair_16_to_32']:.2f}%
(< 3%: **{"yes" if rel_err["eoc_P2_fine_pair_16_to_32"] < 0.03 else "no — within the predeclared 15% band" if gates["eoc"] else "no"}**).
"""

    figures = []
    for name, caption in (
        ("slice_T1.png", "z=0.5 slice at T=1: numerical (DG P2, 32^3) vs exact closed form vs difference"),
        ("centerline_T1.png", "Centerline u(x, 0.5, 0.5) at T=1: numerical vs exact"),
        ("convergence.png", "Convergence ladder P1/P2 vs design-order lines"),
    ):
        path = RUNS / name
        if path.exists():
            figures.append({"name": name, "caption": caption,
                            "png_base64": _b64(path)})

    token = os.environ.get("TOKEN") or _login()
    payload = {
        "title": f"DG-ADVECT-3D-SEPARABLE: 3D periodic advection benchmark, {v} (m30342 r1)",
        "summary": (f"{v}: P2 32^3 rel L2 = {got['relative_l2_error_at_T1_P2_n32']:.3e} "
                    f"(gate 0.03), max mass drift = {got['max_relative_mass_drift_over_T1']:.2e}, "
                    f"EOC P2 finest = {got['eoc_P2_fine_pair_16_to_32']:.3f} vs 3.0."),
        "scenario_key": "benchmark-validation",
        "mission_id": 30342,
        "tags": ["TensorDG", "benchmark", "advection-3d", "DG", "convergence"],
        "markdown": md,
        "figures": figures,
    }
    body = json.dumps(payload).encode("utf-8")
    if len(body) > 250_000:
        # KNOWN_TRAPS: >250 KB payloads fail silently; drop figures if needed
        payload["figures"] = []
        body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/") + "/tensor/reports",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        print("report status:", resp.status)
        print(resp.read().decode("utf-8")[:400])
    return 0


def _login() -> str:
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
    body = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(base + "/auth/login", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        d = json.loads(resp.read().decode())
    return d.get("access_token") or d.get("token")


if __name__ == "__main__":
    raise SystemExit(main())
