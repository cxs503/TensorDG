"""hard_dsv4 fix module for DG-HEAT-2D-GAUSS (m33604).

This module is applied *at runtime* by ``run.py`` (it never touches the
committed ``tensordg`` sources).  It repairs two defects that make the
committed benchmark un-runnable and its reference un-verifiable:

1. **Broken import / stripped operator pack.**  The committed
   ``tensordg/transient_diffusion_2d.py`` imports
   ``poisson_cell_mean_flux_2d`` and the extended ``assemble_poisson_2d_bc``
   (``sparse=``, ``reaction=``, ``conductivity=``, ...) from
   ``tensordg.poisson_2d_bc``, but the committed ``poisson_2d_bc.py`` is a
   stripped-down revision that no longer carries those symbols (the full
   revision is preserved in the repo as ``tensordg/poisson_2d_bc.py.bak``).
   We restore the full operator pack from ``.bak`` and re-apply the
   ``periodic`` boundary support that the historical DG-HEAT-2D-GAUSS runs
   used (``_ALLOWED`` gains ``"periodic"`` and the wrap-around face between
   cell ``nx-1`` and cell ``0`` is assembled exactly like an interior SIPG
   face).

2. **Reference defect (the central finding of this round).**  The committed
   ``case.json``/``run.py`` use the *free-space* 2-D heat kernel
   ``u = (sigma0^2/(sigma0^2+2t)) exp(-r^2/(2(sigma0^2+2t)))`` as the exact
   solution of the *periodic* unit-square problem.  That kernel is the
   solution on the **infinite plane**; on a period-1 square the exact
   solution is the **periodic sum** of that kernel over all integer images
   ``(x-0.5-m, y-0.5-n)``.  At ``t=0.1`` (``sigma=sqrt(0.21)=0.458``) the
   nearest images sit at distance 1 and contribute ``~37%`` of the central
   peak, so the free-space kernel is *not* a valid reference: the true
   periodic solution is ``~89.6%`` (relative L2) away from it.  This module
   therefore also provides :func:`periodic_exact` -- the independently
   derived, correct reference -- and documents the free-space-vs-periodic
   gap so the verdict is an honest measurement of the *solver* against the
   *correct* reference.

The fix is purely additive: the committed ``tensordg`` modules are left
untouched, and the default behaviour of the committed ``run.py`` is not
changed (this module is only imported by the ``hard_dsv4`` runner).
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# 1. restore the full SIPG operator pack (poisson_2d_bc) + periodic support
# --------------------------------------------------------------------------- #
_BAK = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
    "tensordg", "poisson_2d_bc.py.bak",
)


def _periodic_patch(source: str) -> str:
    """Re-apply the historical ``periodic`` BC support on top of the .bak pack.

    The patch is the one committed in ``add599c2`` (DG-HEAT-2D-GAUSS round 1):
    ``_ALLOWED`` gains ``"periodic"``, the four boundary sides are skipped in
    the boundary-face loop, and a wrap-around SIPG face (jump = [u_0 - u_N],
    average derivative = 0.5*(du_0 + du_N)) is assembled between cell ``0``
    and cell ``nx-1`` / ``ny-1``.
    """
    # 1a. allow "periodic" in _resolve_bc
    source = source.replace(
        '_ALLOWED = ("dirichlet", "neumann", "robin")',
        '_ALLOWED = ("dirichlet", "neumann", "robin", "periodic")',
    )
    # 1b. skip the four boundary sides when they are periodic
    marker = "        centers = y if axis == \"x\" else x"
    assert marker in source, "boundary-loop marker not found in .bak pack"
    source = source.replace(
        marker,
        "        if types[side] == \"periodic\":\n"
        "            continue\n"
        "        centers = y if axis == \"x\" else x",
    )
    # 1c. append the periodic wrap-around face assembly before the forcing term
    forcing_marker = "    # ---- forcing ---------------------------------------------------------"
    assert forcing_marker in source, "forcing marker not found in .bak pack"
    periodic_faces = (
        "    # ---- periodic wrap-around faces (historical add599c2) ----------\n"
        "    if types.get(\"left\") == \"periodic\" or types.get(\"right\") == \"periodic\":\n"
        "        tr_0, dr_0 = _face_basis(phi, phi_left, dphi_left, \"x\", 2.0/hx)\n"
        "        tr_N, dr_N = _face_basis(phi, phi_right, dphi_right, \"x\", 2.0/hx)\n"
        "        jump_x = torch.cat((tr_0, -tr_N), dim=1)\n"
        "        avg_deriv_x = 0.5 * torch.cat((dr_0, dr_N), dim=1)\n"
        "        face_x = -measure_x*(jump_x.T*weights) @ avg_deriv_x\n"
        "        face_x = face_x + measure_x*(avg_deriv_x.T*weights) @ jump_x\n"
        "        face_x = face_x + penalty*modes*modes/hx*measure_x*(jump_x.T*weights) @ jump_x\n"
        "        for iy in range(ny):\n"
        "            add(torch.cat((dofs(0, iy), dofs(nx-1, iy))), k_x[0, iy]*face_x)\n"
        "    if types.get(\"bottom\") == \"periodic\" or types.get(\"top\") == \"periodic\":\n"
        "        tr_0, dr_0 = _face_basis(phi, phi_left, dphi_left, \"y\", 2.0/hy)\n"
        "        tr_N, dr_N = _face_basis(phi, phi_right, dphi_right, \"y\", 2.0/hy)\n"
        "        jump_y = torch.cat((tr_0, -tr_N), dim=1)\n"
        "        avg_deriv_y = 0.5 * torch.cat((dr_0, dr_N), dim=1)\n"
        "        face_y = -measure_y*(jump_y.T*weights) @ avg_deriv_y\n"
        "        face_y = face_y + measure_y*(avg_deriv_y.T*weights) @ jump_y\n"
        "        face_y = face_y + penalty*modes*modes/hy*measure_y*(jump_y.T*weights) @ jump_y\n"
        "        for ix in range(nx):\n"
        "            add(torch.cat((dofs(ix, 0), dofs(ix, ny-1))), k_y[ix, 0]*face_y)\n"
        "\n"
    )
    source = source.replace(forcing_marker, periodic_faces + forcing_marker)
    return source


def install_poisson_2d_bc() -> None:
    """Replace ``tensordg.poisson_2d_bc`` with the full + periodic operator pack."""
    with open(_BAK, "r") as fh:
        source = fh.read()
    source = _periodic_patch(source)
    mod = types.ModuleType("tensordg.poisson_2d_bc")
    # the .bak pack uses relative imports (from .poisson_2d import ...)
    mod.__package__ = "tensordg"
    exec(compile(source, _BAK, "exec"), mod.__dict__)
    sys.modules["tensordg.poisson_2d_bc"] = mod


# --------------------------------------------------------------------------- #
# 2. the correct (periodic) reference for the heat-kernel benchmark
# --------------------------------------------------------------------------- #
def periodic_exact(x: torch.Tensor, y: torch.Tensor, t: float, *,
                   sigma0: float = 0.1, center=(0.5, 0.5), nimg: int = 4) -> torch.Tensor:
    """True period-1 solution of ``u_t = u_xx + u_yy`` on the unit square.

    ``u(x,y,t) = sum_{m,n=-nimg..nimg} K(x-(0.5+m), y-(0.5+n), t)`` with
    ``K`` the free-space heat kernel.  The images at ``|m|,|n| >= 2`` are
    ``< exp(-8/0.42) ~ 5e-9`` of the peak at ``t=0.1``, so ``nimg=4`` is
    exact to far below the reported error levels.
    """
    sigma2 = sigma0 ** 2 + 2.0 * t
    amp = sigma0 ** 2 / sigma2
    total = torch.zeros_like(x)
    for m in range(-nimg, nimg + 1):
        for n in range(-nimg, nimg + 1):
            r2 = (x - (center[0] + m)) ** 2 + (y - (center[1] + n)) ** 2
            total = total + amp * torch.exp(-r2 / (2.0 * sigma2))
    return total


def free_space_exact(x: torch.Tensor, y: torch.Tensor, t: float, *,
                     sigma0: float = 0.1, center=(0.5, 0.5)) -> torch.Tensor:
    """The committed benchmark reference: the free-space heat kernel."""
    r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
    sigma2 = sigma0 ** 2 + 2.0 * t
    return (sigma0 ** 2 / sigma2) * torch.exp(-r2 / (2.0 * sigma2))
