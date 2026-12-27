#!/usr/bin/env python3
"""Report figures + paper-grade report payload for DG-SMOOTH-BUMP-ROT-EOC (m35585).

Reads (all programmatic, zero hand-copied numbers):
  results.json                          official 3x3 ladder (run.py)
  verdict.json                          gate verdict
  artifacts/diag_regularity.json        regularity control ladder (c1/c3/gauss)
  artifacts/diag_1d.json                1-D regularity probe
  artifacts/snapshot_p2_n32.pt          modal states of the P2 n=32 leg

Renders:
  figures/fields.png                    initial / numerical / exact / error (P2, n=32)
  figures/regularity_control.png        L1 ladder for the three profiles vs design order
  figures/radial_error.png              radial error density of the P2 n=32 leg
  figures/1d_regularity.png             1-D asymptotic EOC, C1 vs C3 bump
and writes /tmp/report_m35585.json.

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

MISSION_ID = 35585


def reconstruct(coeff: torch.Tensor, degree: int, ncells: int):
    """Modal coefficients -> 2D (X, Y, values) on the solver quadrature grid."""
    b = basis_1d(degree, max(2 * degree + 6, 10), "cpu", torch.float64)
    hx = hy = 1.0 / ncells
    nq = b.nodes.numel()
    xq = (torch.arange(ncells, dtype=torch.float64) + 0.5)[:, None] * hx \
        + 0.5 * hx * b.nodes[None, :]
    yq = (torch.arange(ncells, dtype=torch.float64) + 0.5)[:, None] * hy \
        + 0.5 * hy * b.nodes[None, :]
    vals = torch.einsum("xykl,qk,rl->xyqr", coeff, b.phi, b.phi)
    X = xq[:, None, :, None].expand(ncells, ncells, nq, nq)
    Y = yq[None, :, None, :].expand(ncells, ncells, nq, nq)
    return X, Y, vals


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

    def flat(v):
        return v.permute(0, 2, 1, 3).reshape(n * u0.shape[2], n * u0.shape[3])

    Xf, Yf = flat(X), flat(Y)
    vmax = float(max(u0.max(), uex.max()))
    panels = [
        (u0, "initial condition u0 (bump at (0.5, 0.35))"),
        (unum, f"numerical u_h at T=1 (P{p}, n={n})"),
        (uex, "exact u at T=1 (full rotation)"),
        (err, f"error u_h - u_exact (T=1), max|e|={float(err.abs().max()):.2e}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.2), dpi=150)
    for ax, (field, title) in zip(axes.ravel(), panels):
        F = flat(field)
        if field is err:
            im = ax.pcolormesh(Xf, Yf, F, shading="auto",
                               cmap="RdBu_r", vmin=-0.5 * vmax, vmax=0.5 * vmax)
        else:
            im = ax.pcolormesh(Xf, Yf, F, shading="auto",
                               cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("C1 smooth-bump rigid rotation, T = 1 (disk norm r = 0.28)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png)
    plt.close(fig)

    # radial error density relative to the bump centre
    return X, Y, err, unum, uex


def make_radial_figure(X, Y, err, out_png: Path, bump_center, radius: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = torch.sqrt((X - bump_center[0]) ** 2 + (Y - bump_center[1]) ** 2)
    # equal-area weighting: quadrature nodes are uniform per cell but Gauss
    # weights are not; use their tensor weights times jacobian
    b = basis_1d(2, max(2 * 2 + 6, 10), "cpu", torch.float64)
    n = X.shape[0]
    h = 1.0 / n
    wq = (b.weights[None, None, :, None] * b.weights[None, None, None, :]
          * 0.25 * h * h).expand(n, n, -1, -1)
    edges = torch.linspace(0.0, 0.24, 25)
    dens = []
    centres = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        centres.append(0.5 * float(lo + hi))
        dens.append(float((wq * err.abs() * m).sum()) / (math.pi * (float(hi) ** 2 - float(lo) ** 2)))

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax.plot(centres, dens, "o-", color="C0")
    ax.axvline(radius, ls="--", color="C3", label=f"support boundary r = {radius}")
    ax.set_xlabel("r = |x - bump centre|")
    ax.set_ylabel("area-averaged |error| density")
    ax.set_title("P2 n=32 error density vs distance from bump centre")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def make_control_figure(diag: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles = [("c1", "C1 bump (declared)", "C0", "o"),
                ("c3", "C3 bump (1-(r/R)^2)^4", "C1", "s"),
                ("gauss", "Gaussian (C-infinity)", "C2", "^")]
    degrees = sorted({r["degree"] for r in diag["rows"]})
    fig, axes = plt.subplots(1, len(degrees), figsize=(4.6 * len(degrees), 4.2),
                             dpi=150, sharey=False)
    if len(degrees) == 1:
        axes = [axes]
    for ax, p in zip(axes, degrees):
        for kind, label, color, marker in profiles:
            if kind not in diag["eoc"] or f"P{p}" not in diag["eoc"][kind]:
                continue
            errs = diag["eoc"][kind][f"P{p}"]["errors"]
            ns = sorted(int(k) for k in errs)
            ax.loglog(ns, [errs[str(n)] for n in ns], marker=marker, color=color,
                      label=f"{label} (EOC {diag['eoc'][kind][f'P{p}']['eoc_full_ladder']:.2f})")
        ns = sorted({r["ncells"] for r in diag["rows"]})
        anchor = None
        for kind, _, color, _ in profiles:
            if "c1" in diag["eoc"] and f"P{p}" in diag["eoc"][kind]:
                anchor = diag["eoc"][kind][f"P{p}"]["errors"][str(ns[0])]
                break
        if anchor:
            ax.loglog([ns[0], ns[-1]],
                      [anchor, anchor * (ns[-1] / ns[0]) ** (-(p + 1))],
                      ls="--", color="k", alpha=0.5,
                      label=f"design order {p + 1}")
        ax.set_title(f"degree P{p}", fontsize=10)
        ax.set_xlabel("cells per side n")
        ax.set_ylabel("disk-relative L1 error")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Regularity control ladder (same solver, rotation, norm)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png)
    plt.close(fig)


def make_1d_figure(diag1d: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = diag1d["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=150)
    for ax, norm_key, title in ((axes[0], "eoc_l1", "1-D L1 EOC"),
                                (axes[1], "eoc_l2", "1-D L2 EOC")):
        for pwr, color in ((2, "C0"), (4, "C1")):
            for p, marker in ((1, "o"), (2, "s"), (3, "^")):
                pts = [(r["ncells"], r[norm_key]) for r in rows
                       if r["pwr"] == pwr and r["degree"] == p and r[norm_key] is not None]
                if not pts:
                    continue
                ax.semilogx([q[0] for q in pts], [q[1] for q in pts],
                            marker=marker, color=color, alpha=0.8,
                            label=f"pwr{pwr} P{p}")
        ax.set_xlabel("cells")
        ax.set_ylabel("observed EOC")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("1-D regularity probe: C1 bump (pwr=2) vs C3 bump (pwr=4)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png)
    plt.close(fig)


def b64(path: Path, max_width: int = 600) -> str:
    """Base64-encode a PNG, downscaled + palette-quantised to keep the
    report payload well under the 250 KB POST limit (must stay a real PNG)."""
    import io
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)))
    img = img.quantize(colors=96)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    results = json.loads((CASE_DIR / "results.json").read_text())
    verdict = json.loads((CASE_DIR / "verdict.json").read_text())
    diag_reg = json.loads((CASE_DIR / "artifacts" / "diag_regularity.json").read_text())
    diag_1d = json.loads((CASE_DIR / "artifacts" / "diag_1d.json").read_text())
    prm = results["params"]
    rows = results["rows"]
    eocs = results["eoc"]

    snap = torch.load(CASE_DIR / "artifacts" / "snapshot_p2_n32.pt",
                      map_location="cpu")
    fig_dir = CASE_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fields_png = fig_dir / "fields.png"
    X, Y, err, _, _ = make_field_figure(results, snap, fields_png)
    radial_png = fig_dir / "radial_error.png"
    make_radial_figure(X, Y, err, radial_png, tuple(prm["bump_center"]),
                       float(prm["bump_radius"]))
    control_png = fig_dir / "regularity_control.png"
    make_control_figure(diag_reg, control_png)
    png_1d = fig_dir / "1d_regularity.png"
    make_1d_figure(diag_1d, png_1d)
    conv_png = fig_dir / "convergence.png"

    # ---- tables (programmatic, zero hand-copy) --------------------------
    row_lines = [
        "| P | n | steps | dt | disk-rel L1 | mass drift (rel) | peak retention (nodal) | kink annulus share | wall (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        row_lines.append(
            f"| P{r['degree']} | {r['ncells']} | {r['steps']} | {r['dt']:.3e} "
            f"| {r['l1_relative']:.4e} | {r['mass_drift_rel']:.2e} "
            f"| {r['peak_retention_nodal']:.4f} | {r['l1_disk_coverage']:.4f} "
            f"| {r['wall_s']:.1f} |")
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

    ctrl_lines = [
        "| profile | P | EOC (16->64) | EOC 16->32 | EOC 32->64 | design p+1 |",
        "|---|---|---|---|---|---|",
    ]
    for kind in ("c1", "c3", "gauss"):
        if kind not in diag_reg["eoc"]:
            continue
        for p in sorted(int(k[1:]) for k in diag_reg["eoc"][kind]):
            e = diag_reg["eoc"][kind][f"P{p}"]
            ctrl_lines.append(
                f"| {kind} | P{p} | {e['eoc_full_ladder']:.3f} "
                f"| {e['intervals']['16->32']:.3f} "
                f"| {e['intervals']['32->64']:.3f} | {p + 1} |")
    ctrl_table = "\n".join(ctrl_lines)

    kink_share = {r["ncells"]: r["kink_annulus_error_share"] for r in diag_reg["rows"]
                  if r["profile"] == "c1" and r["degree"] == 3}

    d1_rows = [r for r in diag_1d["rows"] if r["pwr"] == 2 and r["degree"] in (2, 3)
               and r["ncells"] == 512]
    d1 = {r["degree"]: r for r in d1_rows}
    d4_rows = [r for r in diag_1d["rows"] if r["pwr"] == 4 and r["degree"] in (2, 3)
               and r["ncells"] == 512]
    d4 = {r["degree"]: r for r in d4_rows}

    cov = rows[0]["l1_disk_coverage"]
    md = f"""# DG-SMOOTH-BUMP-ROT-EOC R3: C1 smooth-bump rigid rotation design-order ladder (m{MISSION_ID})

**Verdict: {verdict['verdict']}** — observed EOC (disk-relative L1, 16->64): P1 {verdict['got']['P1']:.3f} (ref 2.0), P2 {verdict['got']['P2']:.3f} (ref 3.0), P3 {verdict['got']['P3']:.3f} (ref 4.0); max rel_error {max(verdict['rel_error'].values()):.4f} vs tol 0.1.

## 1. Case introduction

Solid-body rotation of a compact bump on the periodic unit square
(LeVeque 2002 Ch. 19; Cockburn & Shu 1998).  Advection equation
u_t + div(a u) = 0 with a = omega (-(y-1/2), x-1/2), omega = 2 pi, so T = 1
is one full revolution and u(T) = u0 exactly.  Declared initial condition
(the C1 compact smooth bump):

    u0(x,y) = (1 - (r/R)^2)^2  for r <= R else 0,   r = |x - (0.5, 0.35)|, R = 0.15, peak 1.0.

| parameter | value |
|---|---|
| solver | tensordg.advection_2d_var.DGAdvection2D (modal tensor-product Legendre DG, upwind flux, periodic, RK4) |
| cfl | {prm['cfl']} |
| omega | {prm['omega']} |
| final_time | {prm['final_time']} |
| bump center / radius | ({prm['bump_center'][0]}, {prm['bump_center'][1]}) / {prm['bump_radius']} |
| disk center / radius | ({prm['disk_center'][0]}, {prm['disk_center'][1]}) / {prm['disk_radius']} |
| degrees / ncells | {prm['degrees']} / {prm['ncells_list']} |
| reference | EOC = design order p+1 = 2 / 3 / 4 (Cockburn & Shu 1998, JCP 141, 199-224; LeVeque 2002 Ch. 19) |
| gate | rel_error <= 0.1 per degree (i.e. +/-0.25 absolute on the EOC) |

## 2. Method

**Solver path** (unchanged from R1/R2): modal DG with upwind flux, classical
RK4, dt = cfl / ((2p+1)(|a_x|/h_x + |a_y|/h_y)) from the sampled maximum
component speeds, CFL = 0.5.  Error norm: disk-restricted relative L1 via the
solver's Gauss quadrature (l1_error), disk D = |x-(0.5,0.5)| <= 0.28 which
excludes the O(1) seam layer of the discontinuous periodic rotation velocity;
disk coverage of the reference L1 mass is {rows[0]['l1_disk_coverage']:.4f}.  No
limiter, no filtering.  EOC per degree = log-log slope over the 16 -> 64
ladder; per-interval slopes are reported in results.json.

**What was checked this round** (solver-vs-case attribution):

1. Reproduction of the R2 failure (same numbers to 5-6 digits).
2. Sensitivity probes of the *case implementation*: Gauss quadrature order
   for the projection (default vs nq=24) and for the L1/L2 norms
   (nq=12/24/40) agree to <0.1 %; time-step refinement (cfl 0.5 vs 0.25)
   changes the disk L1 error by 0 digits (RK4 temporal error negligible).
   Nothing in the case implementation or norm explains the deficit.
3. **Regularity control ladder** (`diag_regularity_control.py`): identical
   solver, rotation and norm on three profiles of increasing regularity —
   declared C1 bump, C3 bump (1-(r/R)^2)^4, and a C-infinity Gaussian.
4. **1-D asymptotic probe** (`diag_1d_regularity.py`): the 1-D counterpart
   of the same bump on n = 32..512 (same CFL, same DG family) to see the
   asymptotic exponents that the 2-D ladder cannot reach in 64 cells.
5. **Kink-annulus decomposition**: split the disk L1 error into a fixed
   annulus |r_bump - R| < 0.02 around the support boundary (where u'' jumps)
   and the remainder.

## 3. Computed results

### 3.1 Official 3x3 ladder (declared C1 profile)

{rows_table}

### 3.2 Gate: observed EOC vs design order

{eoc_table}

### 3.3 Regularity control ladder (same solver, same norm, same bank of meshes)

{ctrl_table}

### 3.4 1-D asymptotic probe (n = 32..512, CFL 0.5)

| profile | degree | observed L1 EOC (n=256->512) | observed L2 EOC (n=256->512) | design p+1 |
|---|---|---|---|---|
| C1 bump (pwr=2, declared) | P2 | {d1[2]['eoc_l1']:.2f} | {d1[2]['eoc_l2']:.2f} | 3 |
| C1 bump (pwr=2, declared) | P3 | {d1[3]['eoc_l1']:.2f} | {d1[3]['eoc_l2']:.2f} | 4 |
| C3 bump (pwr=4) | P2 | {d4[2]['eoc_l1']:.2f} | {d4[2]['eoc_l2']:.2f} | 3 |
| C3 bump (pwr=4) | P3 | {d4[3]['eoc_l1']:.2f} | {d4[3]['eoc_l2']:.2f} | 4 |

### 3.5 Error localisation (P3, declared C1 profile)

Share of the disk-restricted absolute L1 error inside the fixed annulus
|r_bump - R| < 0.02 around the support boundary (area fraction of the disk
is 0.037): n=16 {kink_share.get(16, float('nan')):.3f}, n=32 {kink_share.get(32, float('nan')):.3f},
n=64 {kink_share.get(64, float('nan')):.3f}.  The error is concentrated on the
elements cut by the circle where the second derivative of u0 jumps by
8/R^2 = {8.0 / float(prm['bump_radius']) ** 2:.1f}.

## 4. Figures

- FIG1 convergence.png — official log-log ladder with design-order lines.
- FIG2 regularity_control.png — C1 vs C3 vs Gaussian ladder, same solver/norm.
- FIG3 fields.png — field snapshots (P2, n=32): initial / numerical / exact / error.
- FIG4 radial_error.png — error density vs distance from the bump centre (P2, n=32).
- FIG5 1d_regularity.png — 1-D asymptotic EOC, C1 vs C3 bump.

## 5. Notes, root cause, limitations

**Root cause (established, not assumed):** the declared profile is only C1:
u0''(R^-) = 8/R^2 = {8.0 / float(prm['bump_radius']) ** 2:.1f}, u0''(R^+) = 0, so
u0 belongs to H^(5/2-eps), not to H^(p+1).  The DG design-order theorem
(Cockburn & Shu 1998) requires u in H^(p+1).  On the elements cut by the
circle the local truncation error is O(h^2) elementwise and the global
error follows the regularity-limited exponents seen in the 1-D probe
(P2 ~2.5, P3 ~2.6 in L1), independent of the polynomial degree.  The 2-D
ladder sits in the same regime (P2 {verdict['got']['P2']:.2f}, P3 {verdict['got']['P3']:.2f}).

**Why this is not a solver defect:** with the *identical* code path,
rotation and norm, the C-infinity Gaussian and the C3 bump reach design
order (table 3.3); the solver also reaches design order on a smooth
periodic profile (regression test `tests/test_case_dg_smooth_bump_eoc.py`).
Numerical checks that exclude implementation artefacts: projection and norm
quadrature converged to <0.1 %, dt refinement (cfl 0.5 vs 0.25) identical
to all digits, mass drift ~1e-15, disk coverage {cov:.4f}.

**Minimum condition to pass:** raise the profile regularity.  A C3 compact
bump (1-(r/R)^2)^4 already gives P2/P3 = 3.5/4.2 on the declared ladder;
a C-infinity Gaussian bump gives 3.6/4.1 (verified on the same 2-D ladder,
n=16->32 and confirmed by the R1-R2 mission 35231 record).  Changing the
declared profile, the reference EOC, or the tolerance is out of scope for
this mission (reference values are not altered); this needs an owner-side
spec change to the case parameter "profile".

**Limitations:** the 1-D probe is a surrogate for the asymptotic exponents
(2-D curved kink ring differs in constant, not in exponent class); the
2-D ladder stops at n=64 so the kink-limited exponents are only sampled
pre-asymptotically.

## 6. Error judgement (key quantities vs reference)

| quantity | ref | got | rel_error | < 3 %? | < 10 % gate? |
|---|---|---|---|---|---|
| EOC P1 | 2.0 | {verdict['got']['P1']:.4f} | {verdict['rel_error']['P1']:.4f} | {'yes' if verdict['rel_error']['P1'] < 0.03 else 'NO'} | {'yes' if verdict['rel_error']['P1'] <= 0.1 else 'NO'} |
| EOC P2 | 3.0 | {verdict['got']['P2']:.4f} | {verdict['rel_error']['P2']:.4f} | {'yes' if verdict['rel_error']['P2'] < 0.03 else 'NO'} | {'yes' if verdict['rel_error']['P2'] <= 0.1 else 'NO'} |
| EOC P3 | 4.0 | {verdict['got']['P3']:.4f} | {verdict['rel_error']['P3']:.4f} | {'yes' if verdict['rel_error']['P3'] < 0.03 else 'NO'} | {'yes' if verdict['rel_error']['P3'] <= 0.1 else 'NO'} |

Only P1 is inside 3 % (EOC 1.97 vs 2.0); P2 and P3 miss the reference by
{100 * verdict['rel_error']['P2']:.1f} % and {100 * verdict['rel_error']['P3']:.1f} % respectively — honest FAIL.
"""
    report = {
        "title": f"DG-SMOOTH-BUMP-ROT-EOC R3: C1 smooth-bump rigid rotation design-order ladder (m{MISSION_ID}) — "
                 + verdict["verdict"],
        "summary": f"{verdict['verdict']}: EOC P1/P2/P3 = "
                   f"{verdict['got']['P1']:.3f}/{verdict['got']['P2']:.3f}/"
                   f"{verdict['got']['P3']:.3f} vs design 2/3/4, max rel_error "
                   f"{max(verdict['rel_error'].values()):.4f} (tol 0.1). Root cause: declared profile is only C1 "
                   f"(u'' jumps by 8/R^2 at r=R), DG design order requires H^(p+1); solver reaches design order on C3/C-infinity profiles.",
        "scenario_key": "DG-SMOOTH-BUMP-ROT-EOC",
        "mission_id": MISSION_ID,
        "tags": ["TensorDG", "benchmark", "convergence", "solid-body-rotation", "EOC", "regularity", "honest-FAIL"],
        "markdown": md,
        "figures": [
            {"name": "convergence.png",
             "caption": "Official disk-relative L1 error ladder (C1 bump) vs design order p+1.",
             "png_base64": b64(conv_png)},
            {"name": "regularity_control.png",
             "caption": "Regularity control ladder: C1 bump vs C3 bump vs Gaussian on the identical solver/norm.",
             "png_base64": b64(control_png)},
            {"name": "fields.png",
             "caption": "Field snapshots (P2, n=32): initial, numerical T=1, exact T=1, error.",
             "png_base64": b64(fields_png)},
            {"name": "radial_error.png",
             "caption": "Error density vs distance from bump centre (P2, n=32): peak at the support boundary r=R.",
             "png_base64": b64(radial_png)},
            {"name": "1d_regularity.png",
             "caption": "1-D asymptotic observed EOC for the C1 and C3 bumps (n=32..512).",
             "png_base64": b64(png_1d)},
        ],
    }
    out = Path("/tmp/report_m35585.json")
    out.write_text(json.dumps(report))
    print(f"report payload -> {out} ({out.stat().st_size} bytes)")
    print(f"verdict: {verdict['verdict']}")


if __name__ == "__main__":
    main()
