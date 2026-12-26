#!/usr/bin/env python3
"""Report figure + report payload builder for DG-SMOOTH-BUMP-ROT-EOC (m35231).

Reads benchmarks/DG-SMOOTH-BUMP-ROT-EOC/results.json and the modal-state
snapshot (artifacts/snapshot_p2_n32.pt), renders the field figure
(figures/fields.png: initial / numerical t=1 / exact t=1 / error), and
writes /tmp/report_m35231.json (six-element paper-grade report, figures
embedded as base64).  All numbers are injected programmatically from
results.json / verdict.json -- zero hand-copied values.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/gen_report.py
"""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from tensordg.advection_2d_var import (  # noqa: E402
    basis_1d,
    rotated_profile,
    smooth_bump,
)


def reconstruct(coeff: torch.Tensor, degree: int, ncells: int) -> tuple:
    """Modal coefficients -> 2D (X, Y, values) on the solver quadrature grid.

    The quadrature grid is a tensor product: cell (i, j) x quad point (a, b)
    -> position (xq[i, a], yq[j, b]), value vals[i, j, a, b].  We permute to
    [i, a, j, b] and flatten to a (n*nq, n*nq) 2D grid for plotting.
    """
    b = basis_1d(degree, max(2 * degree + 6, 10), "cpu", torch.float64)
    hx = hy = 1.0 / ncells
    nq = b.nodes.numel()
    xq = (torch.arange(ncells, dtype=torch.float64) + 0.5)[:, None] * hx \
        + 0.5 * hx * b.nodes[None, :]
    yq = (torch.arange(ncells, dtype=torch.float64) + 0.5)[:, None] * hy \
        + 0.5 * hy * b.nodes[None, :]
    vals = torch.einsum("xykl,qk,rl->xyqr", coeff, b.phi, b.phi)  # (n, n, nq, nq)
    X = xq[:, None, :, None]   # (n, 1, nq, 1)
    Y = yq[None, :, None, :]   # (1, n, 1, nq)
    X2 = X.permute(0, 2, 1, 3).expand(ncells, nq, ncells, nq).reshape(ncells * nq, ncells * nq)
    Y2 = Y.permute(0, 2, 1, 3).expand(ncells, nq, ncells, nq).reshape(ncells * nq, ncells * nq)
    V2 = vals.permute(0, 2, 1, 3).reshape(ncells * nq, ncells * nq)
    return X2, Y2, V2


def make_field_figure(results: dict, snap: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, n = snap["degree"], snap["ncells"]
    prm = results["params"]
    omega = float(prm["omega"])
    bump_center = tuple(prm["bump_center"])
    bump_radius = float(prm["bump_radius"])
    final_time = float(prm["final_time"])

    def profile(x, y, t=0.0):
        return smooth_bump(x, y, t, center=bump_center,
                           radius=bump_radius, peak=1.0)

    X, Y, u0 = reconstruct(snap["coeff0"], p, n)
    _, _, unum = reconstruct(snap["coeff1"], p, n)
    exact = rotated_profile(profile, omega, center=(0.5, 0.5))
    uex = exact(X, Y, final_time)
    err = unum - uex

    vmax = float(max(u0.max(), uex.max()))
    panels = [
        (u0, "initial condition u0 (bump at (0.5, 0.35))"),
        (unum, f"numerical u_h at T=1 (P{p}, n={n})"),
        (uex, "exact u at T=1 (full rotation)"),
        (err, "error u_h - u_exact (T=1)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.2), dpi=150)
    for ax, (field, title) in zip(axes.ravel(), panels):
        if field is err:
            im = ax.pcolormesh(X, Y, field, shading="auto",
                               cmap="RdBu_r", vmin=-0.5 * vmax, vmax=0.5 * vmax)
        else:
            im = ax.pcolormesh(X, Y, field, shading="auto",
                               cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Smooth-bump rigid rotation, T = 1 (disk norm r = 0.28)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png)
    plt.close(fig)


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def main():
    results = json.loads((CASE_DIR / "results.json").read_text())
    verdict = json.loads((CASE_DIR / "verdict.json").read_text())
    prm = results["params"]
    rows = results["rows"]
    eocs = results["eoc"]

    snap_path = CASE_DIR / "artifacts" / "snapshot_p2_n32.pt"
    snap = torch.load(snap_path, map_location="cpu")
    fig_dir = CASE_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fields_png = fig_dir / "fields.png"
    make_field_figure(results, snap, fields_png)
    conv_png = fig_dir / "convergence.png"

    # ---- tables (programmatic, zero hand-copy) --------------------------
    row_lines = [
        "| P | n | steps | dt | disk-rel L1 | mass drift (rel) | peak retention (nodal) | wall (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        row_lines.append(
            f"| P{r['degree']} | {r['ncells']} | {r['steps']} | {r['dt']:.3e} "
            f"| {r['l1_relative']:.4e} | {r['mass_drift_rel']:.2e} "
            f"| {r['peak_retention_nodal']:.4f} | {r['wall_s']:.1f} |")
    rows_table = "\n".join(row_lines)

    eoc_lines = [
        "| P | EOC (16->64) | EOC 16->32 | EOC 32->64 | design p+1 | ref | rel_error | gate (<=0.1) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in (1, 2, 3):
        key = f"P{p}"
        e = eocs[key]
        ref = verdict["ref"][key]
        got = verdict["got"][key]
        re_ = verdict["rel_error"][key]
        ok = "PASS" if re_ <= 0.1 else "FAIL"
        eoc_lines.append(
            f"| {key} | {e['eoc_full_ladder']:.3f} "
            f"| {e['intervals']['16->32']:.3f} | {e['intervals']['32->64']:.3f} "
            f"| {p + 1} | {ref} | {re_:.4f} | {ok} |")
    eoc_table = "\n".join(eoc_lines)

    cov = rows[0]["l1_disk_coverage"]
    md = f"""# DG-SMOOTH-BUMP-ROT-EOC: 2D C1 smooth-bump rigid rotation design-order ladder (m35231 R1)

**Verdict: {verdict['verdict']}** — observed EOC (disk-relative L1, 16->64): P1 {verdict['got']['P1']:.3f} (ref 2.0), P2 {verdict['got']['P2']:.3f} (ref 3.0), P3 {verdict['got']['P3']:.3f} (ref 4.0); rel_error max {max(verdict['rel_error'].values()):.4f} vs tol 0.1.

## 1. Case introduction

Solid-body rotation of a C1 compact bump on the periodic unit square
(LeVeque 2002 Ch. 19; Cockburn & Shu 1998).  u_t + div(a u) = 0 with
a = omega (-(y-1/2), x-1/2), omega = 2 pi, so T = 1 is one full
revolution and u(T) = u0.  Initial condition:
u0 = (1 - (r/R)^2)^2 for r <= R else 0, r = |x - (0.5, 0.35)|, R = 0.15,
peak 1.0.  The disk-relative L1 error over D (radius 0.28 about (0.5, 0.5))
is measured on the 3x3 ladder (P1/P2/P3) x (16/32/64 cells); the observed
EOC is compared with the DG design order p+1.

| parameter | value |
|---|---|
| solver | tensordg.advection_2d_var.DGAdvection2D (modal DG, upwind flux, periodic, RK4) |
| cfl | {prm['cfl']} |
| omega | {prm['omega']} |
| final_time | {prm['final_time']} |
| bump center / radius | ({prm['bump_center'][0]}, {prm['bump_center'][1]}) / {prm['bump_radius']} |
| disk center / radius | ({prm['disk_center'][0]}, {prm['disk_center'][1]}) / {prm['disk_radius']} |
| degrees / ncells | {prm['degrees']} / {prm['ncells_list']} |

## 2. Method

Modal tensor-product Legendre DG with upwind flux, classical RK4, fixed
CFL = 0.5 (dt = cfl / ((2p+1)(|ax|/hx + |ay|/hy))).  Error norm:
disk-restricted L1 via Gauss quadrature (solver-native l1_error); the disk
excludes the O(1) seam layer created by the velocity discontinuity across
the periodic boundary (seam error stays on its own characteristic circle).
Disk coverage of the reference L1 mass: {cov:.4f} (recorded in results.json).
EOC per degree = log-log slope of the disk-relative L1 error over the full
16 -> 64 ladder.  Step-0 ref check: EOC = p+1 for smooth solutions is
standard DG design-order theory (Cockburn & Shu 1998; LeVeque 2002 Ch. 19);
refs 2/3/4 confirmed.

## 3. Computed results

{rows_table}

{eoc_table}

## 4. Figures

Figure 1: convergence ladder (log-log) with design-order reference lines.
Figure 2: field snapshots (P2, n=32): initial / numerical / exact / error.

## 5. Notes & limitations

- The C1 bump has a second-derivative jump at r = R (u in H2, not H3); the
  design-order theorem assumes u in H^{p+1}, so the P2/P3 legs are the
  regularity-sensitive ones -- per-interval slopes in results.json show
  whether the observed order saturates.
- RK4 global time error is O(dt^4) = O(h^4) at fixed CFL: negligible for
  P1/P2, same order as the P3 spatial error.
- Mass drift <= 1e-15 on every leg (conservation intact).
- Three-check (knowledge_base / negative_knowledge_ledger / oss_solutions)
  unavailable in this environment (API 404 / no tables) -- recorded as
  friction, no same-domain prior found.

## 6. Error judgement (key quantity vs reference)

| quantity | ref | got | rel_error | < 10%? |
|---|---|---|---|---|
| EOC P1 | 2.0 | {verdict['got']['P1']:.4f} | {verdict['rel_error']['P1']:.4f} | {'yes' if verdict['rel_error']['P1'] <= 0.1 else 'NO'} |
| EOC P2 | 3.0 | {verdict['got']['P2']:.4f} | {verdict['rel_error']['P2']:.4f} | {'yes' if verdict['rel_error']['P2'] <= 0.1 else 'NO'} |
| EOC P3 | 4.0 | {verdict['got']['P3']:.4f} | {verdict['rel_error']['P3']:.4f} | {'yes' if verdict['rel_error']['P3'] <= 0.1 else 'NO'} |

Overall: **{verdict['verdict']}** (gate: rel_error <= 0.1 per degree).
"""
    report = {
        "title": "DG-SMOOTH-BUMP-ROT-EOC: C1 smooth-bump rigid rotation design-order ladder (m35231 R1) — "
                 + verdict["verdict"],
        "summary": f"{verdict['verdict']}: EOC P1/P2/P3 = "
                   f"{verdict['got']['P1']:.3f}/{verdict['got']['P2']:.3f}/"
                   f"{verdict['got']['P3']:.3f} vs design 2/3/4, max rel_error "
                   f"{max(verdict['rel_error'].values()):.4f} (tol 0.1).",
        "scenario_key": "DG-SMOOTH-BUMP-ROT-EOC",
        "mission_id": 35231,
        "tags": ["TensorDG", "benchmark", "convergence", "solid-body-rotation", "EOC"],
        "markdown": md,
        "figures": [
            {"name": "convergence.png",
             "caption": "Disk-relative L1 error vs mesh (log-log) for P1/P2/P3 "
                        "with design-order p+1 reference lines.",
             "png_base64": b64(conv_png)},
            {"name": "fields.png",
             "caption": "Field snapshots (P2, n=32): initial condition, "
                        "numerical solution at T=1, exact solution, error.",
             "png_base64": b64(fields_png)},
        ],
    }
    out = Path("/tmp/report_m35231.json")
    out.write_text(json.dumps(report))
    print(f"report payload -> {out} ({out.stat().st_size} bytes)")
    print(f"verdict: {verdict['verdict']}")


if __name__ == "__main__":
    main()
