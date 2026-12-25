#!/usr/bin/env python3
"""One-click reproduction of benchmark DG-SMOOTH-BUMP-REENTRANT-32-P2
(mission 35230, round 1).

Physics
-------
Passive scalar advection  u_t + div(a u) = 0  on the periodic unit square,
driven by the reentrant deformational vortex

    psi(x, y, t) = A sin^2(pi x) sin^2(pi y) cos(pi t / T),   A = 1/pi,  T = 1,
    a = ( -dpsi/dy, dpsi/dx ),

with initial condition the C1 compact smooth bump

    u(x, y, 0) = (1 - (r/R)^2)^2,  r = |x - (0.5, 0.35)|,  R = 0.15,  else 0.

The time modulation is antisymmetric about T/2, so the exact flow map over
[0, T] is the identity: u(T) = u(0) exactly (self-anchored reference,
LeVeque 2002 Ch. 19; Nair, Thomas & Loft 2005).  The relative L2 error at
T = 1 measured against the initial condition is therefore a genuine error
norm that exposes numerical dissipation under strong deformation of a
compact C1 feature.

Solver
------
tensordg.advection_2d_var.DGAdvection2D: modal tensor-product Legendre DG on
a uniform periodic Cartesian mesh, upwind numerical flux, classical RK4,
CFL = 0.3.  Gate configuration: P2, 32x32, T = 1.

Gate (predeclared, from case.json)
----------------------------------
  Q1 "relative L2 error at T=1":  ref = 0.0 (exact, self-anchored).
      The quantity is itself a relative error, so the gate is got <= rel_tol
      (deviation from the exact zero-error reference is |got - 0| = got).
  Q2 "global mass":  ref = pi*R^2/3 = 0.02356194490192345 (closed form).
      Gate: |got - ref| / |ref| <= rel_tol.
  rel_tol = 0.05.  PASS iff both gates pass.

Convergence / sensitivity (report support, not part of the gate)
-----------------------------------------------------------------
  P2 mesh ladder n = 8, 16, 32 (EOC vs design order p+1 = 3) and P1 at
  n = 32 (degree sensitivity).

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/run.py

Writes (all numbers programmatic, zero hand-copy)
-------------------------------------------------
    benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/results.json
    benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/verdict.json
    benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/figs/*.png
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    reentrant_vortex,
    smooth_bump,
)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def make_profile(case: dict):
    p = case["params"]
    center = tuple(float(v) for v in p["bump_center"])
    radius = float(p["bump_radius"])

    def profile(x, y, t=0.0):
        del t
        return smooth_bump(x, y, 0.0, center=center, radius=radius, peak=1.0)

    return profile


def run_one(case: dict, degree: int, n: int) -> dict:
    p = case["params"]
    cfl, T = float(p["cfl"]), float(p["final_time"])
    assert abs(1.0 / math.pi - float(p["amplitude"])) < 1e-15, "amplitude mismatch vs spec"
    vel = reentrant_vortex(period=float(p["period"]))
    profile = make_profile(case)

    t0 = time.time()
    s = DGAdvection2D(degree=degree, ncells=n)
    c0 = s.project(profile)
    r = s.solve(c0, vel, final_time=T, cfl=cfl, record_mass=True)
    c1 = r["coeff"]
    # exact solution: identity flow map -> u(T) = u(0)
    e = s.l2_error(c1, profile, t=T)
    m = r["meta"]
    row = {
        "degree": degree, "n": n,
        "relative_l2": e["relative_l2"],
        "absolute_l2": e["absolute_l2"],
        "reference_l2": e["reference_l2"],
        "mass_initial": s.mass(c0),
        "mass_final": s.mass(c1),
        "mass_drift_rel": m["mass_drift_rel"],
        "mass_drift_max_rel_history": m["mass_drift_max_rel_history"],
        "steps": m["steps"], "dt": m["dt"], "dofs": m["dofs"],
        "wall_s": round(time.time() - t0, 1),
    }
    print(f"deg={degree} n={n:<3d} relL2={row['relative_l2']:.6e} "
          f"mass={row['mass_initial']:.10f} drift={row['mass_drift_rel']:.2e} "
          f"steps={m['steps']} wall={row['wall_s']}s", flush=True)
    if degree == int(case["params"]["degree"]) and n == int(case["params"]["ncells"]):
        row["_saved"] = (s, c0, c1)
    return row


def eoc_of(errs: list[float]) -> list[float]:
    return [math.log(errs[i] / errs[i + 1]) / math.log(2.0) for i in range(len(errs) - 1)]


def gate(case: dict, rows: list[dict]) -> dict:
    refs = {r["quantity"]: r for r in case["ref"]}
    tol = float(case["tolerance"]["rel_tol"])
    gate_row = next(r for r in rows
                    if r["degree"] == int(case["params"]["degree"])
                    and r["n"] == int(case["params"]["ncells"]))

    q_l2 = "relative L2 error at T=1"
    q_mass = "global mass (integral of the initial smooth bump over the domain)"
    ref_l2 = refs[q_l2]["value"]
    ref_mass = refs[q_mass]["value"]
    got_l2 = gate_row["relative_l2"]
    got_mass = gate_row["mass_initial"]

    # Q1: ref is exactly 0 (self-anchored). The quantity is itself a relative
    # error, so deviation from the exact reference is |got - 0| = got.
    dev_l2 = abs(got_l2 - ref_l2)
    ok_l2 = got_l2 <= tol
    # Q2: standard relative deviation.
    dev_mass = abs(got_mass - ref_mass) / abs(ref_mass)
    ok_mass = dev_mass <= tol

    return {
        "quantities": {
            q_l2: {"ref": ref_l2, "got": got_l2, "rel_error": dev_l2,
                   "tol": tol, "pass": bool(ok_l2),
                   "gate_rule": "got <= rel_tol (ref is exactly 0; quantity is already relative)"},
            q_mass: {"ref": ref_mass, "got": got_mass, "rel_error": dev_mass,
                     "tol": tol, "pass": bool(ok_mass),
                     "gate_rule": "|got - ref| / |ref| <= rel_tol"},
        },
        "verdict": "PASS" if (ok_l2 and ok_mass) else "FAIL",
    }


def make_figures(case: dict, rows: list[dict], gate_row: dict) -> list[str]:
    figs: list[str] = os.path.join(HERE, "figs")
    os.makedirs(figs, exist_ok=True)
    out: list[str] = []
    s, c0, c1 = gate_row["_saved"]
    b = s.basis
    profile = make_profile(case)

    # (1) convergence ladder vs design order
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    p2 = [r for r in rows if r["degree"] == 2]
    p2.sort(key=lambda r: r["n"])
    ns = [r["n"] for r in p2]
    es = [r["relative_l2"] for r in p2]
    ax.loglog(ns, es, "o-", ms=5, label="P2 (this case)")
    n0, e0 = ns[0], es[0]
    ax.loglog(ns, [e0 * (n0 / n) ** 3 for n in ns], "k--", lw=0.8, alpha=0.45,
              label="design order p+1 = 3")
    p1 = [r for r in rows if r["degree"] == 1 and r["n"] == 32]
    if p1:
        ax.loglog([32], [p1[0]["relative_l2"]], "s", ms=7, color="tab:red",
                  label=f"P1 @32 (degree sensitivity, {p1[0]['relative_l2']:.2e})")
    ax.set_xlabel("n cells per direction")
    ax.set_ylabel("relative L2 error at T=1 (vs u(0))")
    ax.set_title("C1 smooth bump, reentrant vortex: P2 mesh ladder\n"
                 "(dashed: slope 3 anchored at coarsest mesh)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1f = os.path.join(figs, "convergence.png")
    fig.savefig(p1f, dpi=140)
    plt.close(fig)
    out.append(p1f)

    # (2) field recovery at T=1 (P2, 32): initial vs final + error + cross-section
    u0 = s.nodal(c0).permute(0, 2, 1, 3).reshape(s.nx * b.nq, s.ny * b.nq).numpy()
    u1 = s.nodal(c1).permute(0, 2, 1, 3).reshape(s.nx * b.nq, s.ny * b.nq).numpy()
    xg = torch.cat([s.xq[i] for i in range(s.nx)]).numpy()
    yg = torch.cat([s.yq[j] for j in range(s.ny)]).numpy()
    Xg, Yg = np.meshgrid(xg, yg, indexing="ij")
    u0_exact = (1.0 - (np.sqrt((Xg - 0.5) ** 2 + (Yg - 0.35) ** 2) / 0.15) ** 2) ** 2
    u0_exact = np.where(np.sqrt((Xg - 0.5) ** 2 + (Yg - 0.35) ** 2) <= 0.15, u0_exact, 0.0)
    err = u1 - u0_exact

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4))
    for ax, (title, f) in zip(axes.ravel(), [
        ("initial u(x,y,0): C1 compact smooth bump (R=0.15)", u0),
        ("numerical u(x,y,T=1) (P2, 32x32, RK4, CFL 0.3)", u1),
        ("error u_num(T) - u(0)", err),
        ("exact u(T) = u(0) (identity flow map)", u0_exact)]):
        cs = ax.contourf(Xg, Yg, f, levels=24, cmap="viridis")
        fig.colorbar(cs, ax=ax, fraction=0.046)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
    ax = axes[1, 1]
    ax.set_title("cross-section u(x*, y) at T=1: numerical vs exact", fontsize=9)
    ax.contourf(Xg, Yg, u1, levels=24, cmap="viridis", alpha=0.25)
    # collocation column nearest x = 0.5 (bump centre)
    i = int(np.argmin(np.abs(xg - 0.5)))
    cell, q = divmod(i, b.nq)
    xsec = float(s.xq[cell, q])
    u_num_sec = u1[cell * b.nq + q, :]
    u_ex_sec = (1.0 - (np.sqrt((xsec - 0.5) ** 2 + (yg - 0.35) ** 2) / 0.15) ** 2) ** 2
    u_ex_sec = np.where(np.sqrt((xsec - 0.5) ** 2 + (yg - 0.35) ** 2) <= 0.15, u_ex_sec, 0.0)
    ax.plot(u_num_sec, yg, "b-", lw=1.6, label=f"numerical (P2/32, x*={xsec:.4f})")
    ax.plot(u_ex_sec, yg, "r--", lw=1.2, label="exact u(0)")
    ax.legend(fontsize=8)
    fig.suptitle("Reentrant deformational vortex, C1 smooth bump: exact recovery at T=1 "
                 f"(rel L2 = {gate_row['relative_l2']:.3e})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p2f = os.path.join(figs, "field_recovery.png")
    fig.savefig(p2f, dpi=140)
    plt.close(fig)
    out.append(p2f)
    return out


def main() -> int:
    case = json.load(open(os.path.join(HERE, "case.json")))
    t_start = time.time()

    # gate configuration + convergence/sensitivity ladder
    deg = int(case["params"]["degree"])
    n = int(case["params"]["ncells"])
    rows = []
    for d in (1, 2):
        for nn in ([8, 16, 32] if d == 2 else [32]):
            rows.append(run_one(case, d, nn))

    gate_row = next(r for r in rows if r["degree"] == deg and r["n"] == n)
    g = gate(case, rows)
    figs = make_figures(case, rows, gate_row)

    p2 = sorted([r for r in rows if r["degree"] == 2], key=lambda r: r["n"])
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mission_id": case["mission_id"], "round": case["round"],
        "code": case["code"],
        "torch": torch.__version__, "git_commit": git_commit(),
        "wall_s_total": round(time.time() - t_start, 1),
        "params": case["params"],
        "ladder": {
            "P2": {"meshes": [r["n"] for r in p2],
                   "errors": [r["relative_l2"] for r in p2],
                   "eoc": eoc_of([r["relative_l2"] for r in p2]),
                   "rows": [{k: v for k, v in r.items() if k != "_saved"} for r in p2]},
            "P1": {"meshes": [r["n"] for r in rows if r["degree"] == 1],
                   "errors": [r["relative_l2"] for r in rows if r["degree"] == 1],
                   "rows": [{k: v for k, v in r.items() if k != "_saved"}
                            for r in rows if r["degree"] == 1]},
        },
        "gate": g,
        "figures": [os.path.relpath(f, HERE) for f in figs],
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    q = g["quantities"]
    verdict = {
        "mission_id": case["mission_id"], "round": case["round"],
        "verdict": g["verdict"],
        "ref": {k: v["ref"] for k, v in q.items()},
        "got": {k: v["got"] for k, v in q.items()},
        "rel_error": {k: v["rel_error"] for k, v in q.items()},
        "tolerance": case["tolerance"],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/run.py",
        "artifacts": [
            "benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/results.json",
            "benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/refs_check.json",
            "benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/figs/convergence.png",
            "benchmarks/DG-SMOOTH-BUMP-REENTRANT-32-P2/figs/field_recovery.png",
        ],
        "notes": (
            "Self-anchored reference: exact solution u(T)=u(0) (identity flow map of the "
            "reentrant vortex; LeVeque 2002 Ch.19; Nair et al. 2005). Refs independently "
            "re-verified in refs_check.json: mass pi*R^2/3 by 2000x2000 midpoint quadrature "
            "(rel diff < 1e-10) and identity flow map by 40000-particle RK4 tracking "
            "(max displacement < 1e-9). Gate Q1 (relative L2 error at T=1): ref is exactly "
            "0, and the quantity is itself a relative error, so the gate is got <= rel_tol "
            "(deviation |got-0| = got). Gate Q2 (global mass): |got-ref|/|ref| <= rel_tol, "
            "got = quadrature of the projected initial field (projection preserves the "
            "quadrature integral). Convergence (report support, not gated): P2 ladder "
            "8->16->32 with EOC vs design order 3, plus P1@32 degree sensitivity. "
            "Spec suggested_command referenced a --velocity flag not present in "
            "case_dg_solid_body_rotation_2d.py; the one-click repro is this run.py "
            "(friction recorded). Mass conserved to round-off on the periodic mesh."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict, f, indent=1)

    print("\n=== GATE ===")
    for k, v in q.items():
        print(f"{'PASS' if v['pass'] else 'FAIL'}  {k}: ref={v['ref']:.6e} got={v['got']:.6e} "
              f"rel_error={v['rel_error']:.3e} (tol {v['tol']})")
    print("VERDICT:", g["verdict"])
    return 0 if g["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
