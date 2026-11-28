"""Verify transient SIPG section heat through x=3/8 on a unit plate."""
import json
import math

import numpy as np
import torch

from tensordg.poisson_2d_bc import poisson_face_powers_2d
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d


def measure(n):
    # The transverse cosine satisfies the two natural insulated boundaries.
    options = dict(bc=dict(left="dirichlet", right="dirichlet", bottom="neumann", top="neumann"),
                   dirichlet_values={"left": 1., "right": 0.})
    def initial(x, y):
        return (1-x + torch.sin(3*math.pi*x)*torch.cos(4*math.pi*y)
                + .15*torch.sin(5*math.pi*x))
    times = np.linspace(0., .012, n+1)
    _, _, states, means = solve_transient_diffusion_2d(
        initial, times, ncells=n, degree=2, method="sdirk2", return_interval_means=True, **options)
    cut = 3*n//8
    # Use the actual SDIRK interval means for signed energy. Reconstruct an
    # affine section power with this mean and the end value to locate a reversal.
    transfer = np.zeros(2)
    roots = []
    input_heat = []
    for i, (dt, mean) in enumerate(zip(np.diff(times), means)):
        mean_x, _ = poisson_face_powers_2d(mean, **options)
        end_x, _ = poisson_face_powers_2d(states[i+1], **options)
        west, section, east = mean_x[[0, cut, -1]].sum(dim=1).tolist()
        input_heat.append([dt*(west-section), dt*(section-east)])
        end = end_x[cut].sum().item()
        start = 2*section-end
        if start*end < 0:
            fraction = start/(start-end)
            roots.append(times[i]+dt*fraction)
            portions = (.5*dt*fraction*start, .5*dt*(1-fraction)*end)
        else:
            portions = (dt*section,)
        for heat in portions:
            transfer[int(heat > 0)] += abs(heat)
    assert len(roots) == 1
    rate = 25*math.pi**2
    cosine = math.cos(15*math.pi/8)
    amplitude = .75*math.pi*cosine
    root = math.log(amplitude)/rate
    def primitive(t):
        return t+amplitude*math.expm1(-rate*t)/rate
    left = -primitive(root)
    reference = np.array([left, primitive(times[-1])+left])
    delta = (states[1:, :, :, 0, 0]-states[0, :, :, 0, 0]).numpy()/n**2
    stored = np.column_stack((delta[:, :cut].sum(axis=(1, 2)), delta[:, cut:].sum(axis=(1, 2))))
    exact_storage = (.15/(5*math.pi)*np.expm1(-rate*times[1:, None])*np.array([1-cosine, 1+cosine]))
    return dict(n=n, steps=n, reversal_s=roots[0], analytic_reversal_s=root, reversal_error_s=abs(roots[0]-root),
                left_right_heat_J=transfer.tolist(), analytic_left_right_heat_J=reference.tolist(),
                directional_error_J=np.max(abs(transfer-reference)), storage_history_error_J=np.max(abs(stored-exact_storage)),
                subdomain_balance_J=np.max(abs(stored-np.cumsum(input_heat, axis=0))))


if __name__ == "__main__":
    runs = [measure(n) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("directional_error_J", "storage_history_error_J", "reversal_error_s"):
        assert all(b[key] < a[key] for a, b in zip(runs, runs[1:]))
    assert runs[-1]["directional_error_J"] < 5e-7
    assert runs[-1]["reversal_error_s"] < 5e-7
    assert runs[-1]["storage_history_error_J"] < 1e-6
    assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
