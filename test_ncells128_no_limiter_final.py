import torch
import sys
import json
sys.path.insert(0, '/root/tp-agent/work/m35429')
from tensordg.advection_2d_var import DGAdvection2D, solid_body_rotation, slotted_cylinder, rotated_profile

degree = 2
ncells = 128
cfl = 0.5
omega = 2.0 * 3.141592653589793
final_time = 1.0
disk_radius = 0.45
rot_center = (0.5, 0.5)
bell_center = (0.5, 0.5)
bell_radius = 0.15
slot_width = 0.05
slot_x_start = 0.5

def ic(x, y, t=0.0):
    return slotted_cylinder(x, y, t, center=bell_center, radius=bell_radius,
                            slot_width=slot_width, slot_x_start=slot_x_start)

solver = DGAdvection2D(degree=degree, ncells=ncells, device="cpu",
                       dtype=torch.float64, limiter="none")
coeff0 = solver.project(ic, t=0.0)
mass0 = solver.mass(coeff0)

result = solver.solve(coeff0, solid_body_rotation(omega, rot_center),
                      final_time, cfl=cfl)
coeff = result["coeff"]
mass1 = solver.mass(coeff)

exact = rotated_profile(ic, omega, rot_center)
l1 = solver.l1_error(coeff, exact, t=final_time, radius=disk_radius,
                     center=rot_center)
relative_l1_disk = l1["relative_l1"]

results = {
    "ncells": ncells,
    "degree": degree,
    "cfl": cfl,
    "relative_l1_disk": relative_l1_disk,
    "mass_drift_rel": abs(mass1 - mass0) / abs(mass0),
}

with open("/root/tp-agent/work/m35429/benchmarks/DG-SLOTTED-CYL-ROT-64-P2/results_n128.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"relative_l1_disk: {relative_l1_disk}")
print(f"mass_drift_rel: {abs(mass1 - mass0) / abs(mass0)}")
