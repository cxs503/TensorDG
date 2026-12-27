#!/usr/bin/env python3
"""DG-SMOOTH-BUMP-ROT-EOC benchmark (mission 35585, round 3).

2D C1 compact smooth-bump rigid-body rotation design-order convergence ladder
(P1/P2/P3 x 16/32/64 cells) on the periodic unit square.

Physics
-------
u_t + div(a u) = 0,  a = omega * (-(y-1/2), x-1/2),  omega = 2*pi,
so one full revolution takes T = 1.  Initial condition is the C1 compact
smooth bump

    u0(x, y) = (1 - (r/R)^2)^2  for r <= R,  0 otherwise,
    R = 0.15,  center = (0.5, 0.35),  peak = 1.0.

After T = 1 the exact solution equals the initial condition (full
rotation).  The disk-relative L1 error

    ||u_h - u_exact||_{L1(D)} / ||u_exact||_{L1(D)},
    D = disk of radius 0.28 about (0.5, 0.5)

is measured on the 3x3 ladder of (degree, mesh).  The disk restriction is
required because the rigid-rotation velocity is discontinuous across the
periodic seam; the seam error stays on its own characteristic circle and
never enters the disk interior (see tensordg.advection_2d_var.DGAdvection2D
docstrings).  The bump trajectory (circle of radius 0.15 about the centre)
lies inside D; the disk mask coverage of the reference L1 mass is recorded
in results.json so the masked norm is fully quantified.

Reference (step-0 check, 2026-12-26)
-------------------------------------
For smooth solutions the DG method with classical RK4 time integration
achieves the design order p+1 in space (Cockburn & Shu 1998, J. Comput.
Phys. 141, 199-224; LeVeque 2002, Ch. 19).  At fixed CFL, dt ~ h, and the
global RK4 time error is O(dt^4) = O(h^4), which does not degrade the
observed order for p <= 3.  Refs 2.0 / 3.0 / 4.0 confirmed, no correction.

Gate
----
rel_error = |EOC - (p+1)| / (p+1) <= 0.1 for every degree (spec rel_tol).
EOC per degree = log-log slope of the disk-relative L1 error over the full
16 -> 64 ladder; per-interval slopes are reported in results.json.

Reuses the existing TensorDG capability (tensordg.advection_2d_var.
DGAdvection2D: modal DG + upwind flux + periodic + RK4); no new solver.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/run.py \
        --json benchmarks/DG-SMOOTH-BUMP-ROT-EOC/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    rotated_profile,
    smooth_bump,
    solid_body_rotation,
)

MISSION_ID = 35585
ROUND = 3
ROT_CENTER = (0.5, 0.5)


def load_case() -> dict:
    with open(CASE_DIR / "case.json") as f:
        return json.load(f)


def run_one(p: int, n: int, prm: dict) -> dict:
    """Run one (degree, mesh) leg; return the raw row."""
    omega = float(prm["omega"])
    cfl = float(prm["cfl"])
    final_time = float(prm["final_time"])
    bump_center = tuple(prm["bump_center"])
    bump_radius = float(prm["bump_radius"])
    disk_radius = float(prm["disk_radius"])
    disk_center = tuple(prm.get("disk_center", ROT_CENTER))

    def profile(x, y, t=0.0):
        return smooth_bump(x, y, t, center=bump_center,
                             radius=bump_radius, peak=1.0)

    solver = DGAdvection2D(degree=p, ncells=n, device="cpu",
                           dtype=torch.float64)
    coeff0 = solver.project(profile)
    mass0 = solver.mass(coeff0)
    peak0_avg, peak0_nodal = solver.peak(coeff0)

    velocity = solid_body_rotation(omega=omega, center=ROT_CENTER)
    t0 = time.time()
    result = solver.solve(coeff0, velocity, final_time=final_time, cfl=cfl,
                          record_mass=True)
    wall = time.time() - t0

    coeff1 = result["coeff"]
    mass1 = solver.mass(coeff1)
    peak1_avg, peak1_nodal = solver.peak(coeff1)

    exact = rotated_profile(profile, omega, center=ROT_CENTER)
    l1 = solver.l1_error(coeff1, exact, t=final_time, radius=disk_radius,
                         center=disk_center)
    l2 = solver.l2_error(coeff1, exact, t=final_time, radius=disk_radius,
                         center=disk_center)

    row = {
        "degree": p,
        "ncells": n,
        "h": 1.0 / n,
        "steps": result["meta"]["steps"],
        "dt": result["meta"]["dt"],
        "dofs": result["meta"]["dofs"],
        "mass_initial": mass0,
        "mass_final": mass1,
        "mass_drift_rel": result["meta"]["mass_drift_rel"],
        "peak_initial_avg": peak0_avg,
        "peak_final_avg": peak1_avg,
        "peak_retention_avg": peak1_avg / peak0_avg if peak0_avg else 0.0,
        "peak_initial_nodal": peak0_nodal,
        "peak_final_nodal": peak1_nodal,
        "peak_retention_nodal": peak1_nodal / peak0_nodal if peak0_nodal else 0.0,
        "l1_absolute": l1["absolute_l1"],
        "l1_reference": l1["reference_l1"],
        "l1_relative": l1["relative_l1"],
        "l1_disk_coverage": l1["coverage"],
        "l2_relative": l2["relative_l2"],
        "wall_s": wall,
    }
    return row, coeff0, coeff1


def eoc_table(rows: list[dict], degrees: list[int], ncells: list[int]) -> dict:
    """Per-interval and full-ladder log-log slopes per degree."""
    out = {}
    if len(ncells) < 2:
        return out
    for p in degrees:
        errs = {r["ncells"]: r["l1_relative"] for r in rows if r["degree"] == p}
        intervals = {}
        for i in range(len(ncells) - 1):
            n0, n1 = ncells[i], ncells[i + 1]
            intervals[f"{n0}->{n1}"] = (
                math.log(errs[n0] / errs[n1]) / math.log(n1 / n0))
        n0, n1 = ncells[0], ncells[-1]
        full = math.log(errs[n0] / errs[n1]) / math.log(n1 / n0)
        out[f"P{p}"] = {
            "eoc_full_ladder": full,
            "intervals": intervals,
            "errors": {str(n): errs[n] for n in ncells},
        }
    return out


def make_convergence_figure(rows, degrees, ncells, eocs, out_png: Path):
    """Log-log error ladder with design-order reference lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    markers = {1: "o", 2: "s", 3: "^"}
    for p in degrees:
        pts = sorted((r["ncells"], r["l1_relative"])
                     for r in rows if r["degree"] == p)
        ns = [q[0] for q in pts]
        es = [q[1] for q in pts]
        eoc_v = eocs.get(f"P{p}", {}).get("eoc_full_ladder")
        lab = (f"P{p} (EOC {eoc_v:.2f})" if eoc_v is not None else f"P{p}")
        ax.loglog(ns, es, marker=markers[p], color=f"C{p-1}", label=lab)
    # design-order reference lines (slopes p+1), each anchored at the
    # first point of its own curve
    for p in degrees:
        slope = p + 1
        anchor = next((r["ncells"], r["l1_relative"])
                      for r in rows if r["degree"] == p
                      and r["ncells"] == ncells[0])
        n_ref = [ncells[0], ncells[-1]]
        e_ref = [anchor[1], anchor[1] * (ncells[-1] / ncells[0]) ** (-slope)]
        ax.loglog(n_ref, e_ref, linestyle="--", color=f"C{p-1}", alpha=0.45,
                 label=f"design order {slope}" if p == degrees[0] else None)
    ax.set_xlabel("cells per side n (h = 1/n)")
    ax.set_ylabel("disk-relative L1 error (T=1, disk r=0.28)")
    ax.set_title("Smooth-bump rigid rotation: DG design-order ladder")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="DG-SMOOTH-BUMP-ROT-EOC benchmark")
    parser.add_argument("--json", default=str(CASE_DIR / "results.json"),
                        help="results JSON output path")
    parser.add_argument("--degrees", default="1,2,3")
    parser.add_argument("--ncells", default="16,32,64")
    parser.add_argument("--snapshot", default="2,32",
                        help="degree,ncells leg whose modal states are saved "
                             "for field figures (empty to skip)")
    parser.add_argument("--no-verdict", action="store_true",
                        help="skip verdict.json (partial/smoke runs)")
    args = parser.parse_args()

    case = load_case()
    prm = case["params"]
    degrees = [int(v) for v in args.degrees.split(",")]
    ncells = [int(v) for v in args.ncells.split(",")]
    full_ladder = (degrees == [1, 2, 3] and ncells == [16, 32, 64])

    rows = []
    snapshots = {}
    snap_key = None
    if args.snapshot.strip():
        snap_key = tuple(int(v) for v in args.snapshot.split(","))

    for p in degrees:
        for n in ncells:
            print(f"[{MISSION_ID}] running P{p} n={n} ...", flush=True)
            row, coeff0, coeff1 = run_one(p, n, prm)
            rows.append(row)
            if (p, n) == snap_key:
                snapshots = {"coeff0": coeff0.cpu(), "coeff1": coeff1.cpu(),
                             "degree": p, "ncells": n}
            print(f"    steps={row['steps']} dt={row['dt']:.3e} "
                  f"l1_rel={row['l1_relative']:.6e} "
                  f"mass_drift={row['mass_drift_rel']:.2e} "
                  f"peak_ret={row['peak_retention_nodal']:.6f} "
                  f"wall={row['wall_s']:.1f}s", flush=True)

    eocs = eoc_table(rows, degrees, ncells)

    results = {
        "code": case["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": prm,
        "rows": rows,
        "eoc": eocs,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{MISSION_ID}] results -> {out_json}", flush=True)

    fig_dir = CASE_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_convergence_figure(rows, degrees, ncells, eocs,
                            fig_dir / "convergence.png")
    print(f"[{MISSION_ID}] figure -> {fig_dir / 'convergence.png'}",
          flush=True)

    if snapshots:
        art_dir = CASE_DIR / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        snap_path = art_dir / f"snapshot_p{snap_key[0]}_n{snap_key[1]}.pt"
        torch.save(snapshots, snap_path)
        print(f"[{MISSION_ID}] snapshot -> {snap_path}", flush=True)

    if args.no_verdict:
        print(f"[{MISSION_ID}] --no-verdict: skipping verdict.json", flush=True)
        return

    # ---- gate -----------------------------------------------------------
    rel_tol = float(case["tolerance"]["rel_tol"])
    ref_map = {r["quantity"].split("L1, ")[1].split(",")[0]: r["value"]
               for r in case["ref"]}
    got, rel_err, ok = {}, {}, True
    for p in degrees:
        key = f"P{p}"
        g = eocs[key]["eoc_full_ladder"]
        r = ref_map[key]
        got[key] = g
        rel_err[key] = abs(g - r) / abs(r)
        ok = ok and rel_err[key] <= rel_tol
    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if ok else "FAIL",
        "ref": ref_map,
        "got": got,
        "rel_error": rel_err,
        "tolerance": case["tolerance"],
        "repro_cmd": ("PYTHONPATH=. python3 "
                      "benchmarks/DG-SMOOTH-BUMP-ROT-EOC/run.py --json "
                      "benchmarks/DG-SMOOTH-BUMP-ROT-EOC/results.json"),
        "artifacts": [
            "benchmarks/DG-SMOOTH-BUMP-ROT-EOC/results.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-EOC/figures/convergence.png",
        ],
        "notes": "",
    }
    with open(CASE_DIR / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"[{MISSION_ID}] verdict: {verdict['verdict']} "
          f"(rel_err={ {k: round(v, 4) for k, v in rel_err.items()} })",
          flush=True)


if __name__ == "__main__":
    main()
