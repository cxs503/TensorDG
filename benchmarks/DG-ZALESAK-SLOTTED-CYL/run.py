"""DG-ZALESAK-SLOTTED-CYL benchmark runner.

2D Zalesak slotted-cylinder rigid-body rotation on the periodic unit square.
Inviscid passive scalar advected by rigid rotation (omega=2*pi); after one full
revolution (T=1) every characteristic is a closed circle so u(T)=u(0) exactly
(self-anchored reference, LeVeque 2002 Ch.19 / Zalesak 1979).

Metrics (all self-anchored):
  * disk-relative L1 error after one revolution (disk |x-(0.5,0.5)|<=0.45)
  * peak retention (nodal max / exact max)
  * global mass drift over one revolution

Usage:
  PYTHONPATH=. python3 benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py [ncells]
"""
import sys, os, math, json, torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
from tensordg.advection_2d_var import (DGAdvection2D, solid_body_rotation,
                                       slotted_cylinder, rotated_profile)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- spec (case.json) ----
ncells = int(sys.argv[1]) if len(sys.argv) > 1 else 100
degree = 2
cfl = 0.5
omega = 2.0 * math.pi
rot_center = (0.5, 0.5)
disk_radius = 0.45          # L1-error mask radius
final_time = 1.0
bell_center = (0.5, 0.75)
bell_radius = 0.15
slot_width = 0.05
slot_x_start = bell_center[0]   # slot starts at disk centre, extends +x (clipped by disk)


def ic(x, y, t=0.0):
    return slotted_cylinder(x, y, t, center=bell_center, radius=bell_radius,
                            slot_width=slot_width, slot_x_start=slot_x_start)


def main():
    log = []
    def L(m):
        log.append(m); print(m, flush=True)

    L(f"START ncells={ncells} degree={degree} cfl={cfl}")
    solver = DGAdvection2D(degree=degree, ncells=ncells, device="cpu",
                           dtype=torch.float64)
    coeff0 = solver.project(ic, t=0.0)
    mass0 = solver.mass(coeff0)
    L(f"PROJECT mass0={mass0:.12f} max0={float(coeff0.abs().max()):.6f}")

    result = solver.solve(coeff0, solid_body_rotation(omega, rot_center),
                          final_time, cfl=cfl)
    coeff = result["coeff"]
    mass1 = solver.mass(coeff)
    L(f"SOLVE steps={result['meta']['steps']} dt={result['meta']['dt']:.3e} "
      f"mass1={mass1:.12f}")

    if not torch.isfinite(coeff).all():
        L("CRASH: non-finite solution")
        with open(os.path.join(HERE, "log.txt"), "w") as f:
            f.write("\n".join(log))
        sys.exit(1)

    # exact solution at t=T is the initial slotted cylinder (full revolution)
    exact = rotated_profile(ic, omega, rot_center)

    # metric 1: disk-relative L1 error
    l1 = solver.l1_error(coeff, exact, t=final_time, radius=disk_radius,
                         center=rot_center)
    relative_l1_disk = l1["relative_l1"]

    # metric 2: peak retention (nodal max / exact max)
    peak_num = float(solver.nodal(coeff).max().item())
    peak_exact = 1.0
    peak_retention = peak_num / peak_exact

    # metric 3: global mass drift
    mass_drift_rel = abs(mass1 - mass0) / abs(mass0)

    results = {
        "ncells": ncells, "degree": degree, "cfl": cfl,
        "relative_l1_disk": relative_l1_disk,
        "absolute_l1_disk": l1["absolute_l1"],
        "reference_l1_disk": l1["reference_l1"],
        "coverage": l1["coverage"],
        "peak_retention": peak_retention,
        "peak_nodal": peak_num,
        "mass_drift_rel": mass_drift_rel,
        "mass0": mass0, "mass1": mass1,
        "meta": result["meta"],
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    L("RESULTS " + json.dumps({k: results[k] for k in
        ("relative_l1_disk", "peak_retention", "mass_drift_rel")}))
    L("DONE")


if __name__ == "__main__":
    main()
