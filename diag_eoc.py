#!/usr/bin/env python3
"""Quick EOC diagnostic: P1/P2 at 8x8 and 16x16, t=0.5.

Checks whether the DG solver attains design order at benchmark resolutions.
"""
import math
import os
import sys
import time

import torch

torch.set_num_threads(int(os.environ.get("KOVASZNAY_THREADS", "8")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tensordg.kovasznay import (  # noqa: E402
    decay_rate,
    default_domain,
    solve_kovasznay_dg_2d,
    velocity_l2_error,
)

RE = 40.0
K = 6.283185307179586
SOUND = 60.0
DOMAIN = default_domain(K)


def run(degree, ncells, tmax):
    t0 = time.time()
    x, y, coeff, metadata = solve_kovasznay_dg_2d(
        ncells=ncells, degree=degree, reynolds=RE, wavenumber=K,
        sound_speed=SOUND, final_time=tmax, chunks=8, cfl=0.5,
        prandtl=0.71, outlet="prescribed", initial_mode="exact",
        initial=None, domain=DOMAIN,
    )
    info = metadata["kovasznay"]
    err = velocity_l2_error(
        coeff, (ncells, ncells), degree, DOMAIN, RE, K,
        pressure_offset=info["pressure_offset"],
    )
    return float(err["velocity"]), time.time() - t0


def main():
    tmax = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    results = {}
    for deg in (1, 2):
        for nc in (8, 16):
            e, w = run(deg, nc, tmax)
            results[(deg, nc)] = e
            print(f"P{deg} {nc}x{nc} t={tmax}: L2={e:.6e}  wall={w:.1f}s", flush=True)
    # EOC
    for deg in (1, 2):
        e1 = results[(deg, 8)]
        e2 = results[(deg, 16)]
        if e1 > 1e-15 and e2 > 1e-15:
            eoc = math.log(e1 / e2) / math.log(2.0)
            print(f"P{deg} EOC (8->16): {eoc:.3f}  (design {deg+1})", flush=True)
    print("P1/P2 ratio @16:", results[(1, 16)] / results[(2, 16)], flush=True)


if __name__ == "__main__":
    main()
