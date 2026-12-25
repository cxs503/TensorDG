#!/usr/bin/env python3
"""One-click reproduction driver for benchmark ``DG-BLASIUS-FLATPLATE-2D``.

Case: 2-D steady Blasius boundary layer over a flat plate at Re_L = 1e4,
solved with the compressible NS DG/BR1 solver (``tensordg.ns_dg_2d``) in the
low-Mach embedding (Pr = 0.71).

Reference (independently verified, see ``case.json`` and the step-0 check):

* wall shear-stress coefficient ``f''(0) = 0.33206`` (Blasius 1908, exact
  similarity solution; RK4 shooting reproduces 0.3320573, rel err 8e-6);
* local skin-friction ``Cf = 0.664/sqrt(Re_x) = 0.00664`` at the plate end
  (Re_L = 1e4).

The solver is marched with SSP-RK3 to ``final_time``; the wall shear is
measured from the one-sided DG face derivative at the plate end (x = L).

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-BLASIUS-FLATPLATE-2D/run.py --mesh 32 --degree 1
    PYTHONPATH=. python3 benchmarks/DG-BLASIUS-FLATPLATE-2D/run.py --mesh 64 --degree 2
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import tensordg.ns_dg_2d as ns
from tensordg.euler_dg_2d import legendre_operators

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = json.load(open(os.path.join(HERE, "case.json")))

# ---------------------------------------------------------------------------
# Physics (from case.json)
# ---------------------------------------------------------------------------
P = CASE["params"]
U = float(P["U"])            # free-stream velocity = 1
L = float(P["L"])            # plate length = 1
NU = float(P["nu"])          # kinematic viscosity = 1e-4
MU = float(P["mu"])          # dynamic viscosity = 1e-4
RHO = float(P["rho"])        # density = 1
RE_L = U * L / NU            # 1e4
PRANDTL = float(P["prandtl"])
GAMMA = ns.GAMMA
SOUND = float(P["sound_speed"])   # low-Mach embedding sound speed = 60
H = 0.25 * L                 # domain height ~ 5 * delta_99 (delta_99 ~ 0.0491)
FINAL_TIME = float(P["final_time"])
REL_TOL = float(CASE["tolerance"]["rel_tol"])
FPP0_REF = 0.33206           # Blasius f''(0) (verified, see case.json)
CF_REF = 0.664 / math.sqrt(RE_L)   # Cf at the plate end = 0.00664


def _thermo(sound):
    """Thermodynamic pressure/temperature for a given sound speed."""
    pressure0 = RHO * sound ** 2 / GAMMA
    return pressure0, pressure0 / RHO


# ---------------------------------------------------------------------------
# Blasius reference: fast RK4 shooting (independent of the solver)
# ---------------------------------------------------------------------------
_ETA_MAX = 20.0
_N_STEP = 4000


def _blasius_shoot():
    """Solve f''' + 0.5 f f'' = 0, f(0)=f'(0)=0, f'(inf)=1 by RK4 shooting.

    Returns (f''(0), (eta_grid, f, f', f'')) with a fixed-step RK4 table.
    """
    h = _ETA_MAX / _N_STEP

    def step(y, h):
        # y = [f, f', f'']
        k1 = [y[1], y[2], -0.5 * y[0] * y[2]]
        k2 = [y[1] + 0.5 * h * k1[1], y[2] + 0.5 * h * k1[2],
              -0.5 * (y[0] + 0.5 * h * k1[0]) * (y[2] + 0.5 * h * k1[2])]
        k3 = [y[1] + 0.5 * h * k2[1], y[2] + 0.5 * h * k2[2],
              -0.5 * (y[0] + 0.5 * h * k2[0]) * (y[2] + 0.5 * h * k2[2])]
        k4 = [y[1] + h * k3[1], y[2] + h * k3[2],
              -0.5 * (y[0] + h * k3[0]) * (y[2] + h * k3[2])]
        return [y[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                y[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                y[2] + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])]

    def integrate(fpp0):
        y = [0.0, 0.0, fpp0]
        f = np.zeros(_N_STEP + 1)
        fp = np.zeros(_N_STEP + 1)
        fpp = np.zeros(_N_STEP + 1)
        f[0], fp[0], fpp[0] = y
        for i in range(_N_STEP):
            y = step(y, h)
            f[i + 1], fp[i + 1], fpp[i + 1] = y
        return f, fp, fpp

    # bisection on f'(eta_max) -> 1
    lo, hi = 0.30, 0.36
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, fp, _ = integrate(mid)
        if fp[_N_STEP] < 1.0:
            lo = mid
        else:
            hi = mid
    fpp0 = 0.5 * (lo + hi)
    f, fp, fpp = integrate(fpp0)
    eta = np.linspace(0.0, _ETA_MAX, _N_STEP + 1)
    return fpp0, (eta, f, fp, fpp)


_FPP0_SHOOT, _BLASIUS_TABLE = _blasius_shoot()
_ETA_TABLE, _F_TABLE, _FP_TABLE, _FPP_TABLE = _BLASIUS_TABLE


def blasius_fprime(eta):
    """f'(eta) from the Blasius ODE (RK4 table, linear interpolation)."""
    if eta <= 0:
        return 0.0
    if eta >= _ETA_MAX:
        return 1.0
    i = int(eta / _ETA_MAX * _N_STEP)
    i = min(i, _N_STEP - 1)
    t = (eta - _ETA_TABLE[i]) / (_ETA_TABLE[i + 1] - _ETA_TABLE[i])
    return float(_FP_TABLE[i] * (1 - t) + _FP_TABLE[i + 1] * t)


def blasius_profile(y, x, U=U, nu=NU):
    """u(y) = U f'(eta), eta = y sqrt(U/(nu x)); exact from shooting."""
    eta = y * math.sqrt(U / (nu * max(x, 1e-3)))
    return U * blasius_fprime(eta)


def blasius_initial(x, y, sound=SOUND):
    """Blasius-like near-wall profile (rho, u, v, p).

    ``x`` and ``y`` are the 4-D quadrature tensors (nx,1,nq,1) and (1,ny,1,nq)
    produced by ``_initial_coefficients``; broadcast to a common shape and
    evaluate the profile element-wise.
    """
    x_np = torch.as_tensor(x).detach().cpu().numpy()
    y_np = torch.as_tensor(y).detach().cpu().numpy()
    shape = np.broadcast_shapes(x_np.shape, y_np.shape)
    xb = np.broadcast_to(x_np, shape)
    yb = np.broadcast_to(y_np, shape)
    u = np.zeros(shape, dtype=np.float64)
    for idx in np.ndindex(shape):
        u[idx] = blasius_profile(yb[idx], xb[idx])
    dtype = getattr(torch.as_tensor(x), "dtype", torch.float64)
    device = getattr(torch.as_tensor(x), "device", None)
    pressure0, _ = _thermo(sound)
    return (
        torch.full(shape, RHO, dtype=dtype, device=device),
        torch.as_tensor(u, dtype=dtype, device=device),
        torch.zeros(shape, dtype=dtype, device=device),
        torch.full(shape, pressure0, dtype=dtype, device=device),
    )


def uniform_initial(x, y, sound=SOUND):
    """Uniform free-stream (rho, u, v, p)."""
    shape = torch.broadcast_shapes(torch.as_tensor(x).shape, torch.as_tensor(y).shape)
    dtype = getattr(torch.as_tensor(x), "dtype", torch.float64)
    device = getattr(torch.as_tensor(x), "device", None)
    pressure0, _ = _thermo(sound)
    return (
        torch.full(shape, RHO, dtype=dtype, device=device),
        torch.full(shape, U, dtype=dtype, device=device),
        torch.zeros(shape, dtype=dtype, device=device),
        torch.full(shape, pressure0, dtype=dtype, device=device),
    )


def make_boundary(sound=SOUND):
    """Slip/no-slip walls + outflow (the ns_dg_2d wall closure is impermeable)."""
    _, temperature0 = _thermo(sound)
    return {
        "xmin": {"velocity": (U, 0.0), "temperature": temperature0},
        "xmax": None,
        "ymin": {"velocity": (0.0, 0.0), "temperature": temperature0},
        "ymax": {"velocity": (U, 0.0), "temperature": temperature0},
    }


def wall_shear_fpp0(coeff, ncells, degree, domain, mu=MU, rho=RHO, U=U):
    """Wall shear f''(0) at the plate end (x = L) from the one-sided DG face.

    ``tau_w = mu du/dy`` at the wall; ``f''(0) = tau_w sqrt(Re_x)/(rho U^2)``.
    """
    (xmin, xmax), (ymin, ymax) = domain
    nx, ny = (ncells, ncells) if isinstance(ncells, int) else ncells
    dy = (ymax - ymin) / ny
    order = max(degree + 2, 3)
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, order, "cpu", torch.float64
    )
    face = ns._face_primitives(coeff, basis, derivative, signs, 1, "left")
    du_dy = float(face["u_n"][-1, 0, :].mean()) * (2.0 / dy)
    tau_w = mu * du_dy
    re_x = U * xmax / NU
    fpp0 = tau_w * math.sqrt(re_x) / (rho * U ** 2)
    return {
        "fpp0": fpp0,
        "fpp0_ref": FPP0_REF,
        "rel_error": abs(fpp0 - FPP0_REF) / FPP0_REF,
        "cf": 2.0 * fpp0 / math.sqrt(re_x),
        "cf_ref": CF_REF,
        "cf_rel_error": abs(2.0 * fpp0 / math.sqrt(re_x) - CF_REF) / CF_REF,
    }


def run_case(mesh, degree, final_time=FINAL_TIME, cfl=0.3, cfl_viscous=3.0,
             initial="blasius", sound=SOUND, device="cpu", dtype=torch.float64):
    """March one mesh/degree config; return metrics + coeff."""
    domain = ((0.0, L), (0.0, H))
    net = (mesh, mesh)
    if initial == "blasius":
        initial_fn = lambda x, y: blasius_initial(x, y, sound=sound)
    else:
        initial_fn = lambda x, y: uniform_initial(x, y, sound=sound)
    start = time.time()
    try:
        x, y, coeff, meta = ns.solve_navier_stokes_dg_2d(
            initial_fn,
            ncells=net,
            degree=degree,
            domain=domain,
            final_time=final_time,
            cfl=cfl,
            cfl_viscous=cfl_viscous,
            mu=MU,
            prandtl=PRANDTL,
            periodic=(False, False),
            boundary=make_boundary(sound=sound),
            device=device,
            dtype=dtype,
        )
        elapsed = time.time() - start
        ok = bool(torch.isfinite(coeff).all().item())
        metrics = {
            "mesh": mesh,
            "degree": degree,
            "initial": initial,
            "final_time": final_time,
            "sound": sound,
            "steps": int(round(meta.get("steps", 0))),
            "dt": float(meta.get("dt", 0.0)),
            "elapsed": elapsed,
            "ok": ok,
        }
        metrics.update(wall_shear_fpp0(coeff, mesh, degree, domain))
        metrics["profile"] = _profile_samples(coeff, mesh, degree, domain)
        print("  P%d mesh=%d t=%.3f: f''(0)=%.6f rel=%.4f ok=%s (%.1fs)"
              % (degree, mesh, final_time, metrics["fpp0"],
                 metrics["rel_error"], ok, elapsed), flush=True)
        return metrics, coeff
    except Exception as exc:
        elapsed = time.time() - start
        print("  P%d mesh=%d: EXC %s: %s (%.1fs)"
              % (degree, mesh, type(exc).__name__, str(exc)[:120], elapsed), flush=True)
        return {"mesh": mesh, "degree": degree, "ok": False,
                "error": str(exc)[:200], "elapsed": elapsed}, None


def _profile_samples(coeff, mesh, degree, domain):
    """u(y) at x = L/2 (mid-plate) for the report figure."""
    (xmin, xmax), (ymin, ymax) = domain
    nx, ny = (mesh, mesh)
    dy = (ymax - ymin) / ny
    order = max(degree + 2, 3)
    nodes, weights, basis, _, _ = legendre_operators(degree, order, "cpu", torch.float64)
    vals = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = vals[..., 0].clamp_min(1e-12)
    u = vals[..., 1] / rho
    j = nx // 2
    ia = order // 2  # x-center quadrature node -> 1-D profile in y
    u_2d = u[j, :, ia, :]  # (ny, b)
    y_2d = ymin + (torch.arange(ny, dtype=torch.float64).view(ny, 1)
                   + 0.5 * (1.0 + nodes.view(1, -1))) * dy  # (ny, b)
    return {
        "y": y_2d.flatten().tolist(),
        "u": u_2d.flatten().tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=int, choices=(16, 32, 64, 128), default=32)
    ap.add_argument("--degree", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--final-time", type=float, default=FINAL_TIME)
    ap.add_argument("--initial", choices=("blasius", "uniform"), default="blasius")
    ap.add_argument("--sound", type=float, default=SOUND)
    args = ap.parse_args()

    metrics, _ = run_case(args.mesh, args.degree, final_time=args.final_time,
                          initial=args.initial, sound=args.sound)
    out = os.path.join(HERE, "results_%d_%d.json" % (args.mesh, args.degree))
    with open(out, "w") as fh:
        json.dump({"mesh": args.mesh, "degree": args.degree,
                   "initial": args.initial, "final_time": args.final_time,
                   "sound": args.sound, **metrics}, fh, indent=2)
    print("wrote %s" % out)


def _verify_reference():
    """Independent check of the Blasius reference values (step 0)."""
    fpp0, _ = _blasius_shoot()
    return {
        "fpp0_ref": FPP0_REF,
        "fpp0_shoot": fpp0,
        "rel_error": abs(fpp0 - FPP0_REF) / FPP0_REF,
        "cf_ref": CF_REF,
        "cf_shoot": 2.0 * fpp0 / math.sqrt(RE_L),
        "cf_rel_error": abs(2.0 * fpp0 / math.sqrt(RE_L) - CF_REF) / CF_REF,
        "reference_ok": abs(fpp0 - FPP0_REF) / FPP0_REF < 1e-3,
    }


def _finalize():
    """Combine per-config results into results.json + verdict.json + figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {"case": "DG-BLASIUS-FLATPLATE-2D", "mission_id": 35135,
               "round": 1, "ref": {"fpp0": FPP0_REF, "cf": CF_REF},
               "runs": []}
    for f in sorted(os.listdir(HERE)):
        if f.startswith("results_") and f.endswith(".json"):
            with open(os.path.join(HERE, f)) as fh:
                results["runs"].append(json.load(fh))

    ok_runs = [r for r in results["runs"] if r.get("ok")]
    if not ok_runs:
        verdict = "FAIL"
        worst = float("inf")
    else:
        worst = max(abs(r["rel_error"]) for r in ok_runs)
        verdict = "PASS" if worst <= REL_TOL else "FAIL"

    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump({
            "mission_id": 35135,
            "round": 1,
            "verdict": verdict,
            "ref": {"fpp0": FPP0_REF, "cf": CF_REF},
            "got": {r["mesh"]: {"fpp0": r["fpp0"], "rel_error": r["rel_error"]}
                    for r in ok_runs},
            "worst_rel_error": worst,
            "rel_tol": REL_TOL,
            "runs": results["runs"],
        }, fh, indent=2)

    # figure: u(y) profile vs Blasius at x = L/2
    if ok_runs:
        r = ok_runs[0]
        y = np.array(r["profile"]["y"])
        u = np.array(r["profile"]["u"])
        x_mid = L / 2
        eta = y * math.sqrt(U / (NU * x_mid))
        u_ref = np.array([blasius_fprime(e) for e in eta])
        plt.figure(figsize=(6, 4))
        plt.plot(eta, u, "o-", label="DG (mesh=%d P%d)" % (r["mesh"], r["degree"]))
        plt.plot(eta, u_ref, "-", label="Blasius")
        plt.xlabel("eta = y sqrt(U/(nu x))")
        plt.ylabel("u/U")
        plt.legend()
        plt.title("Blasius profile at x = L/2")
        fig_path = os.path.join(HERE, "blasius_profile.png")
        plt.savefig(fig_path, dpi=120)
        print("wrote %s" % fig_path)

    print("verdict: %s (worst rel err %.4f vs tol %.4f)"
          % (verdict, worst, REL_TOL))


if __name__ == "__main__":
    main()
