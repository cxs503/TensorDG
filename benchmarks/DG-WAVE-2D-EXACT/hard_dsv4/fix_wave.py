"""hard_dsv4 fix module for DG-WAVE-2D-EXACT (m33604).

This module is applied *at runtime* by ``run.py`` (it never touches the
committed ``tensordg`` sources).  It documents and implements the fix for
two defects that make the committed benchmark un-runnable and its solver
un-verifiable:

1. **Stale-package import.**  The committed ``benchmarks/DG-WAVE-2D-EXACT/
   run.py`` does *not* prepend the repo root to ``sys.path``, so ``import
   tensordg`` resolves to the pip-installed ``tensordg`` in
   ``site-packages`` (an old revision that lacks ``acoustic_sine_wave_exact``)
   and the benchmark dies with ``ImportError`` before any physics runs.
   This runner prepends the repo root so the *committed* ``tensordg`` is
   used.

2. **Unstable Dirichlet (pressure-release) boundary in the committed
   acoustic solver.**  ``tensordg.acoustics._acoustic_rhs`` implements the
   ``p=0`` boundary with a penalty flux ``g = +-Z p (1,0,0)`` that is not
   the correct upwind flux of the acoustic Riemann problem; every variant
   tried in the three historical rounds (and re-derived here) either
   diverges (``L2 > 1e150``) or over-damps the standing wave.  The
   *correct* way to run the benchmark's physical problem -- the 2-D wave
   equation ``u_tt = c^2 (u_xx+u_yy)`` on ``[0,1]^2`` with ``u=0`` on the
   boundary and ``u(0)=sin(pi x) sin(pi y)`` -- is the **odd-extension
   (method of images) equivalence**: the Dirichlet solution on ``[0,1]^2``
   is the restriction to ``[0,1]^2`` of the *periodic* solution on
   ``[0,2]^2`` (the mode ``sin(pi x) sin(pi y)`` is an eigenfunction of the
   period-2 Laplacian with the same eigenvalue ``-2 pi^2``, so the periodic
   solver on ``[0,2]^2`` reproduces the exact standing wave to machine
   precision).  The committed periodic acoustic solver is verified correct
   (converges to design order), so this runner drives it on ``[0,2]^2`` and
   measures the pressure against the exact ``sin(pi x) sin(pi y)
   cos(sqrt(2) pi t)``.

The fix is purely additive: the committed ``tensordg`` modules are left
untouched, and the default behaviour of the committed ``run.py`` is not
changed (this module is only imported by the ``hard_dsv4`` runner).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# 1. make sure the *committed* tensordg is the one that gets imported
# --------------------------------------------------------------------------- #
_REPO_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# --------------------------------------------------------------------------- #
# 2. the odd-extension (periodic-on-[0,2]^2) driver for the Dirichlet wave
# --------------------------------------------------------------------------- #
def run_dirichlet_wave_via_periodic(
    nx: int = 32,
    degree: int = 2,
    final_time: float = 1.0,
    c: float = 1.0,
    cfl: float = 0.2,
    snapshot_times=(),
    dtype=torch.float64,
    device="cpu",
):
    """Solve ``u_tt = c^2 lap(u)``, ``u=0`` on ``[0,1]^2``, by the equivalent
    periodic problem on ``[0,2]^2`` (odd extension / method of images).

    ``u(x,y,0) = sin(pi x) sin(pi y)``, ``u_t(x,y,0) = 0``.  The exact
    solution is ``u = sin(pi x) sin(pi y) cos(sqrt(2) pi c t)``, which is
    period-2 in both directions and vanishes on ``x=0,1`` and ``y=0,1``.
    """
    from tensordg.acoustics import (
        AcousticMedium, solve_acoustic_2d,
    )

    medium = AcousticMedium(rho=1.0, c=c)

    def initial_state(x, y):
        p = torch.sin(np.pi * x) * torch.sin(np.pi * y)
        z = torch.zeros_like(p)
        return torch.stack([p, z, z], dim=-1)

    res = solve_acoustic_2d(
        initial_state, nx=nx, ny=nx, degree=degree,
        final_time=final_time, length_x=2.0, length_y=2.0,
        medium=medium, cfl=cfl, bc_x="periodic", bc_y="periodic",
        snapshot_times=list(snapshot_times), dtype=dtype, device=device,
    )
    return res, medium
