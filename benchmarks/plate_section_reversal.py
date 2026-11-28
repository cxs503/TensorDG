"""Verify transient SIPG section heat through x=3/8 on a unit plate."""
import argparse
import json
import math

import numpy as np
import torch

from tensordg.poisson_2d_bc import poisson_face_powers_2d
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d


def measure(n, *, double_reversal=False):
    # The transverse cosine satisfies the two natural insulated boundaries.
    options = dict(bc=dict(left="dirichlet", right="dirichlet", bottom="neumann", top="neumann"),
                   dirichlet_values={"left": 1., "right": 0.})
    if double_reversal:
        exact_roots = np.array([.003, .015])
        wave = np.array([3., 5.])*math.pi
        coefficients = np.linalg.solve(np.exp(-exact_roots[:, None]*wave**2), np.ones(2))
        cosine = np.cos(3*wave/8)
        slow, fast = coefficients/(wave*cosine)
    else:
        slow, fast = 0., .15

    def initial(x, y):
        axial = torch.sin(3*math.pi*x)
        return 1-x + axial*(torch.cos(4*math.pi*y)+slow) + fast*torch.sin(5*math.pi*x)
    steps = 2*n if double_reversal else n
    times = np.linspace(0., .025 if double_reversal else .012, steps+1)
    _, _, states, means = solve_transient_diffusion_2d(
        initial, times, ncells=n, degree=2, method="sdirk2", return_interval_means=True, **options)
    cut = 3*n//8
    # Use the actual SDIRK interval means for signed energy. Reconstruct an
    # affine section power with this mean and the end value to locate a reversal.
    transfer = np.zeros(2)
    roots = []
    lobes = [0.]
    split_residual = 0.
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
        if double_reversal:
            lobes[-1] += portions[0]
            if len(portions) == 2:
                lobes.append(portions[1])
                split_residual = max(split_residual, abs(sum(portions)-dt*section))
        for heat in portions:
            transfer[int(heat > 0)] += abs(heat)
    delta = (states[1:, :, :, 0, 0]-states[0, :, :, 0, 0]).numpy()/n**2
    stored = np.column_stack((delta[:, :cut].sum(axis=(1, 2)), delta[:, cut:].sum(axis=(1, 2))))
    if double_reversal:
        assert len(roots) == 2 and lobes[0] > 0 > lobes[1] and lobes[2] > 0
        endpoints = np.r_[0., exact_roots, times[-1]]
        reference = np.diff(endpoints + np.expm1(-endpoints[:, None]*wave**2) @ (coefficients/wave**2))
        integrals = (np.array([slow, fast])/wave)[:, None]*np.column_stack((1-cosine, 1+cosine))
        exact_storage = np.expm1(-times[1:, None]*wave**2) @ integrals
        return dict(n=n, steps=steps, reversal_times_s=roots, analytic_reversal_times_s=exact_roots.tolist(),
                    signed_lobe_heat_J=lobes, analytic_signed_lobe_heat_J=reference.tolist(),
                    reversal_error_s=np.max(abs(roots-exact_roots)), directional_error_J=np.max(abs(lobes-reference)),
                    split_step_residual_J=split_residual, storage_history_error_J=np.max(abs(stored-exact_storage)),
                    subdomain_balance_J=np.max(abs(stored-np.cumsum(input_heat, axis=0))))
    assert len(roots) == 1
    rate = 25*math.pi**2
    cosine = math.cos(15*math.pi/8)
    amplitude = .75*math.pi*cosine
    root = math.log(amplitude)/rate
    def primitive(t):
        return t+amplitude*math.expm1(-rate*t)/rate
    left = -primitive(root)
    reference = np.array([left, primitive(times[-1])+left])
    exact_storage = (.15/(5*math.pi)*np.expm1(-rate*times[1:, None])*np.array([1-cosine, 1+cosine]))
    return dict(n=n, steps=n, reversal_s=roots[0], analytic_reversal_s=root, reversal_error_s=abs(roots[0]-root),
                left_right_heat_J=transfer.tolist(), analytic_left_right_heat_J=reference.tolist(),
                directional_error_J=np.max(abs(transfer-reference)), storage_history_error_J=np.max(abs(stored-exact_storage)),
                subdomain_balance_J=np.max(abs(stored-np.cumsum(input_heat, axis=0))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double-reversal", action="store_true", help="check three signed heat intervals")
    args = parser.parse_args()
    runs = [measure(n, double_reversal=args.double_reversal) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("directional_error_J", "storage_history_error_J", "reversal_error_s"):
        assert all(b[key] < a[key] for a, b in zip(runs, runs[1:]))
    if args.double_reversal:
        assert max(row["split_step_residual_J"] for row in runs) < 1e-12
        assert runs[-1]["directional_error_J"] < 4e-5
        assert runs[-1]["reversal_error_s"] < 2e-5
    else:
        assert runs[-1]["directional_error_J"] < 5e-7
        assert runs[-1]["reversal_error_s"] < 5e-7
        assert runs[-1]["storage_history_error_J"] < 1e-6
    assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
