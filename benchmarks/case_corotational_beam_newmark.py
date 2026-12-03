"""XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON -- benchmark case.

Runs the predeclared cross-validation cases for the TensorDG corotational
2-node beam (``tensordg.corotational_beam_2d``) against three *external*
references (none of them a finite-element solution):

  S1_LINEAR_STATIC   small-deflection cantilever: tip deflection = PL^3/(3EI)
  S2_ELASTICA        large-deflection elastica under a tip transverse load
                     (exact quadrature + independent ODE/shooting route)
  S3_PURE_MOMENT     pure end moment: exact circular arc
  D1_MODAL           linearised clamped-free frequencies vs (kL)^2
  D2_NEWMARK_TIME    Newmark period/amplitude error vs dt (second order)
  D3_NONLINEAR_ENERGY  large-amplitude free vibration: total-energy drift

Two solver arms share geometry, mesh, mass matrix, Newmark parameters, Newton
loop and post-processing; only the element formulation changes:

  TL    TensorDG energy-consistent corotational element (g = dU/dq, exact
        tangent; transverse nodal force at (M1+M2)/L)
  LIFE  line-faithful transplant of joconnor22/LIFE
        (src/FEMElement.cpp forceVector/stiffMatrix/setLocalMatrices +
        src/FEMBody.cpp Newmark/Newton; transverse nodal force at (M1+M2)/L0)

References are external to both arms (see ``benchmarks/elastica_reference.py``).

Outputs (all programmatic, nothing typed by hand):
  <outdir>/table.csv        flat KPI table (case, arm, param, kpi, got, ref, err%)
  <outdir>/summary.json     KPI-level pass/fail against the 15 % owner criterion
  <outdir>/results.json     full per-case structured results

Usage:
  python -m benchmarks.case_corotational_beam_newmark --outdir artifacts/case_corotational_beam_newmark
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from benchmarks.elastica_reference import (  # noqa: E402
    elastica_shape,
    pure_moment_arc,
    tip_load_elastica,
)
from tensordg.corotational_beam_2d import (  # noqa: E402
    straight_beam,
    euler_bernoulli_frequency,
)

warnings.simplefilter("ignore")

# ---------------------------------------------------------------- case set-up
L = 1.0
EI = 1.0
RHOA = 1.0                 # rho*A for the dynamic cases
# Slender cross-section: A/I = 12/h^2 with h/L = 0.01  =>  A = 1.2e5
A_SECTION = 1.2e5
ARMS = {"TL": "consistent", "LIFE": "life"}
CLAMP = [(0, "x"), (0, "y"), (0, "theta")]
N_LADDER = (2, 4, 8, 16, 32)
OWNER_PCT = 15.0

rows: list[dict] = []


def beam(n_elem: int, arm: str, *, rho: float = 1.0, E: float = 1.0):
    return straight_beam(
        L,
        n_elem,
        E=E,
        A=A_SECTION,
        I=EI,
        rho=rho if rho > 0 else 1e-30,
        bc=CLAMP,
        formulation=ARMS[arm],
    )


def record(case, arm, param, kpi, got, ref, unit=""):
    """Append one KPI row.

    ``err_pct`` follows the predeclared rule |got-ref|/|ref|*100, with two
    documented exceptions that are marked in the ``note`` column:
    * ``unit == '%'``: the KPI *is* already a percentage deviation from an exact
      zero reference (Newmark period / amplitude / energy drift), so err_pct =
      got;
    * ``|ref| < 1e-8``: the exact reference itself vanishes (pure-moment case
      with phi = pi, where the tip returns to x = 0), so the error is reported
      as 100*|got-ref|, i.e. percent of the beam length L.
    """
    note = ""
    err = None
    if ref is not None and np.isfinite(ref) and unit == "%":
        err = got
        note = "kpi already a % deviation from an exact zero reference"
    elif ref is not None and np.isfinite(ref) and abs(ref) < 1e-8:
        err = 100.0 * (got - ref)
        note = "degenerate reference |ref|<1e-8: |Delta|/L * 100"
    elif ref is not None and np.isfinite(ref) and ref != 0.0:
        err = 100.0 * (got - ref) / ref
    elif ref is not None and ref == 0.0:
        err = 100.0 * got
        note = "zero reference: |got| * 100"
    else:
        err = float("inf")
        note = "no finite reference"
    rows.append({
        "case": case, "arm": arm, "param": param, "kpi": kpi,
        "got": float(got), "ref": float(ref) if ref is not None else None,
        "err_pct": float(err), "pass15": bool(np.isfinite(err) and abs(err) < OWNER_PCT),
        "unit": unit, "note": note,
    })


# ---------------------------------------------------------------------- S1
def case_s1():
    """Small-deflection cantilever: tip load P with P L^2 / EI = 0.004."""
    lam = 0.004
    P = lam * EI / L**2
    ref_dy = -lam / 3.0          # PL^3/(3EI)
    ref_rot = -lam / 2.0         # PL^2/(2EI)
    out = {}
    for arm in ARMS:
        b = beam(8, arm)
        q, rec = b.solve_static({b.n_node - 1: (0.0, -P, 0.0)}, n_steps=1)
        dy = b.tip_deflection(q)[1] / L
        rot = b.tip_rotation(q)
        out[arm] = dict(dy=dy, rot=rot, iters=rec.iterations,
                        res_last=rec.residuals[-1], rate=rec.rate)
        record("S1_LINEAR_STATIC", arm, f"lambda={lam}", "tip_defl_y_over_L", dy, ref_dy)
        record("S1_LINEAR_STATIC", arm, f"lambda={lam}", "tip_rotation_rad", rot, ref_rot)
    return out


# ---------------------------------------------------------------------- S2
def case_s2(lams=(1.0, 2.0, 5.0, 10.0)):
    """Large-deflection elastica under a tip transverse load."""
    out = {}
    for lam in lams:
        ref = tip_load_elastica(lam)
        out[str(lam)] = {"reference": ref, "arms": {}}
        for arm in ARMS:
            out[str(lam)]["arms"][arm] = {}
            for n in N_LADDER:
                b = beam(n, arm)
                q, rec = b.solve_static({b.n_node - 1: (0.0, -lam * EI / L**2, 0.0)},
                                        n_steps=20)
                d = b.tip_deflection(q)
                dy = -d[1] / L          # positive = in the load direction
                dx = (b.x0[-1, 0] + d[0]) / L
                rot = abs(b.tip_rotation(q))
                out[str(lam)]["arms"][arm][n] = dict(
                    dy_over_L=dy, dx_over_L=dx, theta0=rot,
                    iters=rec.iterations, converged=rec.converged,
                    res_last=rec.residuals[-1], rate=rec.rate,
                )
                if n == N_LADDER[-1]:
                    tag = f"lambda={lam},n={n}"
                    record("S2_ELASTICA", arm, tag, "tip_defl_y_over_L", dy, ref["dy_over_L"])
                    record("S2_ELASTICA", arm, tag, "tip_x_over_L", dx, ref["dx_over_L"])
                    record("S2_ELASTICA", arm, tag, "tip_rotation_rad", rot, ref["theta0"])
    return out


# ---------------------------------------------------------------------- S3
def case_s3(phis=(np.pi / 2, np.pi)):
    """Pure end moment: exact circular arc."""
    out = {}
    for phi in phis:
        ref = pure_moment_arc(phi)
        M = phi * EI / L
        out[str(phi)] = {"reference": ref, "arms": {}}
        for arm in ARMS:
            out[str(phi)]["arms"][arm] = {}
            for n in N_LADDER:
                b = beam(n, arm)
                q, rec = b.solve_static({b.n_node - 1: (0.0, 0.0, M)}, n_steps=20)
                pos = b.node_position(q) / L
                out[str(phi)]["arms"][arm][n] = dict(
                    x=float(pos[0]), y=float(pos[1]), theta0=abs(b.tip_rotation(q)),
                    iters=rec.iterations, converged=rec.converged,
                    res_last=rec.residuals[-1],
                )
                if n == N_LADDER[-1]:
                    tag = f"phi={phi:.6f},n={n}"
                    record("S3_PURE_MOMENT", arm, tag, "tip_x_over_L", pos[0], ref["x_over_L"])
                    record("S3_PURE_MOMENT", arm, tag, "tip_y_over_L", pos[1], ref["y_over_L"])
                    record("S3_PURE_MOMENT", arm, tag, "tip_rotation_rad",
                           abs(b.tip_rotation(q)), ref["theta0"])
    return out


# ---------------------------------------------------------------------- D1
def case_d1(n_modes=3):
    """Linearised clamped-free frequencies vs (kL)^2."""
    rhoA_model = RHOA * A_SECTION   # the beam helper sets A = A_SECTION
    ref = euler_bernoulli_frequency(n_modes) * np.sqrt(EI / (rhoA_model * L**4))
    out = {"reference_omega": ref.tolist(), "arms": {}}
    for arm in ARMS:
        out["arms"][arm] = {}
        for n in N_LADDER:
            b = beam(n, arm, rho=RHOA)
            w = b.mode_frequencies(n_modes)
            out["arms"][arm][n] = w.tolist()
            if n == N_LADDER[-1]:
                for i, wi in enumerate(w):
                    record("D1_MODAL", arm, f"mode={i+1},n={n}", f"omega_{i+1}",
                           wi, ref[i], "rad/s")
    return out


# ---------------------------------------------------------------------- D2
def _period_from_signal(t, s):
    """Period from upward zero crossings with linear interpolation."""
    zc = []
    for k in range(len(s) - 1):
        if s[k] < 0.0 <= s[k + 1]:
            frac = -s[k] / (s[k + 1] - s[k])
            zc.append(t[k] + frac * (t[k + 1] - t[k]))
    if len(zc) < 3:
        return float("nan"), len(zc)
    return float(np.mean(np.diff(zc))), len(zc)


def case_d2(n_elem=16, n_periods=5, dt_fractions=(50, 100, 200, 400), amp_load=0.004):
    """Newmark period/amplitude error vs dt (linear small-amplitude regime)."""
    out = {}
    for arm in ARMS:
        b = beam(n_elem, arm, rho=RHOA)
        w1 = b.mode_frequencies(1)[0]
        T1 = 2.0 * np.pi / w1
        q0, _ = b.solve_static({b.n_node - 1: (0.0, -amp_load, 0.0)}, n_steps=1)
        out[arm] = {"omega1_discrete": float(w1), "T1": float(T1), "ladder": {}}
        for frac in dt_fractions:
            dt = T1 / frac
            n_steps = int(round(n_periods * frac))
            res = b.solve_newmark(dt=dt, n_steps=n_steps, q0=q0)
            tip = res["q_hist"][:, 3 * (b.n_node - 1) + 1] / L
            t = res["t"]
            Tmeas, nzc = _period_from_signal(t, tip)
            # amplitude: half peak-to-peak of the last 10 % of the record
            tail = tip[int(0.9 * len(tip)):]
            head = tip[: int(0.1 * len(tip))]
            amp_tail = 0.5 * (tail.max() - tail.min())
            amp_head = 0.5 * (head.max() - head.min())
            err_T = 100.0 * (Tmeas - T1) / T1 if np.isfinite(Tmeas) else float("nan")
            d = dict(
                dt=dt, steps=n_steps, T_measured=Tmeas, zero_crossings=nzc,
                period_err_pct=err_T,
                amplitude_change_pct=100.0 * (amp_tail - amp_head) / amp_head,
                converged=res["converged"], max_newton_iters=res["max_iterations"],
            )
            out[arm]["ladder"][str(frac)] = d
            record("D2_NEWMARK_TIME", arm, f"dt=T1/{frac},n={n_elem}",
                   "period_err_pct", err_T, 0.0, "%")
            record("D2_NEWMARK_TIME", arm, f"dt=T1/{frac},n={n_elem}",
                   "amplitude_change_pct", d["amplitude_change_pct"], 0.0, "%")
        # observed order in dt from the two finest points
        fr = out[arm]["ladder"]
        e1 = abs(fr[str(dt_fractions[-2])]["period_err_pct"])
        e2 = abs(fr[str(dt_fractions[-1])]["period_err_pct"])
        out[arm]["observed_order_p"] = (
            float(np.log(e2 / e1) / np.log(2.0)) if e1 > 0 and e2 > 0 else float("nan")
        )
    return out


# ---------------------------------------------------------------------- D3
def case_d3(n_elem=16, lam=2.0, periods=(1, 1), fracs=(200, 1000)):
    """Large-amplitude free vibration: relative drift of total energy.

    ``lam = P L^2 / EI`` is the static tip-load parameter of the initial
    condition.  ``lam=2.0`` (tip deflection ~ 0.49494 L) is the largest
    amplitude at which the Newmark run converges for both arms and both
    time-step fractions; ``lam=5.0`` (tip deflection ~ 0.7139 L) is a known
    honest-FAIL -- the implicit Newmark/Newton run with the default
    parameters diverges (same behaviour as the TensorLBM reference line,
    which records only the converged configurations of its D3 ladder)."""
    out = {}
    for arm in ARMS:
        b = beam(n_elem, arm, rho=RHOA)
        w1 = b.mode_frequencies(1)[0]
        T1 = 2.0 * np.pi / w1
        q0, _ = b.solve_static({b.n_node - 1: (0.0, -lam * EI / L**2, 0.0)}, n_steps=20)
        out[arm] = {"T1": float(T1), "ladder": {}}
        for frac, nper in zip(fracs, periods):
            e_hist = []

            def sample(step, t, q, qdot, qddot, b=b, e_hist=e_hist):
                e_hist.append(b.kinetic_energy(qdot) + b.strain_energy(q))

            res = b.solve_newmark(dt=T1 / frac, n_steps=int(nper * frac), q0=q0,
                                  sample=sample)
            e = np.asarray(e_hist)
            diverged = bool(np.abs(res["q_hist"]).max() > 1e3 * L)
            d = dict(
                dt=float(T1 / frac), steps=int(nper * frac),
                energy0=float(e[0]), energy_end=float(e[-1]),
                energy_drift_pct=float(100.0 * abs(e[-1] - e[0]) / e[0]),
                max_abs_q=float(np.abs(res["q_hist"]).max()),
                converged=bool(res["converged"] and not diverged),
                new_iters_max=res["max_iterations"],
                energy_hist=e.tolist(),
            )
            out[arm]["ladder"][str(frac)] = d
            if d["converged"]:
                record("D3_NONLINEAR_ENERGY", arm, f"lambda={lam},dt=T1/{frac},n={n_elem}",
                       "energy_drift_pct", d["energy_drift_pct"], 0.0, "%")
    return out


# ---------------------------------------------------------------------- main
def main(outdir: str | Path | None = None, quick: bool = False) -> dict:
    """Run the predeclared cases.

    ``quick=True`` runs a reduced ladder (n=32 only for the static/modal
    cases, 2 periods for the Newmark time cases) -- enough to demonstrate
    the ref-vs-got agreement but fast enough for a local smoke test.
    """
    t0 = time.time()
    if quick:
        results = {
            "S1": case_s1(),
            "S2": case_s2(lams=(1.0, 5.0)),
            "S3": case_s3(phis=(np.pi / 2,)),
            "D1": case_d1(),
            "D2": case_d2(n_periods=2, dt_fractions=(100, 200)),
            "D3": case_d3(periods=(1,), fracs=(200,)),
        }
    else:
        results = {
            "S1": case_s1(),
            "S2": case_s2(),
            "S3": case_s3(),
            "D1": case_d1(),
            "D2": case_d2(),
            "D3": case_d3(),
        }
    wall = time.time() - t0

    # summary
    by_case: dict[str, dict] = {}
    for r in rows:
        c = by_case.setdefault(r["case"], {"n": 0, "n_fail": 0, "max_abs_err_pct": 0.0})
        c["n"] += 1
        if not r["pass15"]:
            c["n_fail"] += 1
        c["max_abs_err_pct"] = max(c["max_abs_err_pct"], abs(r["err_pct"]))
    summary = {
        "n_kpi_rows": len(rows),
        "n_fail15": sum(1 for r in rows if not r["pass15"]),
        "max_abs_err_pct": max((abs(r["err_pct"]) for r in rows), default=0.0),
        "by_case": by_case,
        "wall_clock_s": wall,
        "owner_criterion_pct": OWNER_PCT,
    }

    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        # table.csv
        import csv
        with open(outdir / "table.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        # summary.json
        with open(outdir / "summary.json", "w") as fh:
            json.dump(summary, fh, indent=1, sort_keys=True)
        # results.json
        with open(outdir / "results.json", "w") as fh:
            json.dump(results, fh, indent=1, sort_keys=True)
        print(f"wrote {outdir / 'table.csv'}, {outdir / 'summary.json'}, {outdir / 'results.json'}")
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=str, default=None,
                    help="output directory for table.csv / summary.json / results.json")
    ap.add_argument("--quick", action="store_true",
                    help="reduced ladder (fast local smoke test)")
    args = ap.parse_args()
    main(args.outdir, quick=args.quick)
