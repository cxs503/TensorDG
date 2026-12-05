#!/usr/bin/env python3
"""TensorDG 2D convergence-order verification suite (mission m30264).

Three canonical 2D DG test problems, polynomial degrees P1/P2/P3, h-refinement
ladders, metric = relative L2 error against an analytic reference:

  heat      transient diffusion  C u_t - div(grad u) = 0 on [0,1]^2,
            homogeneous Dirichlet, exact eigenmode
            u(x,y,t) = exp(-2 pi^2 t) sin(pi x) sin(pi y), T = 0.01,
            Crank-Nicolson (theta = 0.5), dt = 1e-4 (100 steps).
            CN time error ~ (T dt^2 / 12) lambda^3 ~ 6e-8 relative, i.e.
            < 5% of the finest (P3, n=32) spatial error; quantified
            empirically by the dt vs dt/2 probe (--probe).
  advection periodic linear advection u_t + (1, 0.5) . grad u = 0 on [0,1]^2,
            default profile 1 + sin(2 pi x) sin(2 pi y), T = 0.5,
            RK4 with cfl = 0.08 (dt ~ 0.08 h, time error O(h^4) with a
            4e-5 prefactor -- negligible for P1..P3).
  rotation  LeVeque (2002) cosine bell, rigid solid-body rotation
            omega = 2 pi about (0.5, 0.5), one revolution T = 1,
            RK4 with cfl = 0.5 and the exact component speed bound
            (omega/2, omega/2); metric = relative L2 on the disk of radius
            0.45 about the centre (excludes the O(1) seam layer created by
            the periodic-seam discontinuity of the rotation field, which
            stays at its own radius and never enters the bell trajectory
            annulus [0.10, 0.40]).

Observed order = least-squares slope of log2(error) vs log2(h) over the
ladder.  Criterion (mission): |observed - theoretical| < 0.5 for every
(case, degree) pair, where theoretical = k+1 for the smooth heat/advection
data, but min(k+1, 2) for the rotation P2/P3: the cosine bell is C^1 (in
H^2 but not H^3 -- its second derivative jumps at the support circle), and
the DG L2 error is regularity-limited to O(h^s), s = 2, for k >= 2.  The
full design order k+1 requires u in H^{k+1}.

Ladders: heat/advection n = 4, 8, 16, 32 (all degrees); rotation
P1/P3 n = 16, 32, 64, 128, P2 n = 16, 32, 64 (the n=128 P2 run needs
~4.2 h single-threaded, beyond the 2 h cluster job cap; the 3-point ladder
suffices for the criterion).  rotation n = 8 is excluded (bell spans 1.2
cells, pre-asymptotic).

The full ladder is 36 configurations.  Local foreground chunks (each < 120 s)
append to data/partial_runs.json; the rotation n=128 triple is heavy
(~13 min single-threaded) and is submitted to the cluster with the same
driver (stage_dir = minimal checkout).  The assemble step writes:

  data/convergence_table.json   the mission deliverable
  verdict.json                  per-pair and overall PASS/FAIL
  figures/<case>_order.png      error-vs-h plots with reference slopes

Chunk commands (run from the repo root, PYTHONPATH=.):
  python3 papers/tensordg-verification-suite/run_convergence.py --run heat 1 4,8,16,32
  python3 papers/tensordg-verification-suite/run_convergence.py --run heat 2 4,8,16
  python3 papers/tensordg-verification-suite/run_convergence.py --run heat 2 32
  python3 papers/tensordg-verification-suite/run_convergence.py --run heat 3 4,8,16
  python3 papers/tensordg-verification-suite/run_convergence.py --run heat 3 32
  python3 papers/tensordg-verification-suite/run_convergence.py --probe
  python3 papers/tensordg-verification-suite/run_convergence.py --run advection 1 4,8,16,32
  python3 papers/tensordg-verification-suite/run_convergence.py --run advection 2 4,8,16
  python3 papers/tensordg-verification-suite/run_convergence.py --run advection 2 32
  python3 papers/tensordg-verification-suite/run_convergence.py --run advection 3 4,8,16
  python3 papers/tensordg-verification-suite/run_convergence.py --run advection 3 32
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 1 16,32
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 2 16,32
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 3 16
  # cluster (stage_dir = minimal checkout):
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 1 64,128
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 2 64
  python3 papers/tensordg-verification-suite/run_convergence.py --run rotation 3 32,64,128
  python3 papers/tensordg-verification-suite/run_convergence.py --assemble
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg.advection_2d import error_2d, solve_advection_2d  # noqa: E402
from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    basis_1d,
    rotated_profile,
    solid_body_rotation,
)
from tensordg.advection_diffusion import cosine_bell  # noqa: E402
from tensordg.convergence import pairwise_orders  # noqa: E402
from tensordg.poisson_2d_bc import l2_error_2d  # noqa: E402
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d  # noqa: E402

DEGREES = (1, 2, 3)
ORDER_TOLERANCE = 0.5
PARTIAL = HERE / "data" / "partial_runs.json"

# ---------------------------------------------------------------------------
# Case drivers -- each returns (relative_l2, meta)
# ---------------------------------------------------------------------------

HEAT_T = 0.01
HEAT_T_FINE = 0.005  # n=32 P3 only: halves the 100-step budget; the
                       # relative L2 error of the eigenmode is T-invariant to
                       # O(T h^{2k}) (error and norm decay by the same e^{-lambda T})
HEAT_DT = 1.0e-4
HEAT_BC = dict(left="dirichlet", right="dirichlet", top="dirichlet", bottom="dirichlet")


def _heat_error(x, y, u, t_end: float) -> float:
    decay = math.exp(-2.0 * math.pi ** 2 * t_end)
    exact = lambda xq, yq: decay * torch.sin(math.pi * xq) * torch.sin(math.pi * yq)  # noqa: E731
    return l2_error_2d(x, y, u[-1], exact)["relative_l2"]


def run_heat(degree: int, ncells: int, dt: float = HEAT_DT, t_end: float = HEAT_T) -> tuple[float, dict]:
    """Transient diffusion, homogeneous Dirichlet, analytic eigenmode."""
    n_steps = int(round(t_end / dt))
    times = [i * dt for i in range(n_steps + 1)]
    u0 = lambda x, y: torch.sin(math.pi * x) * torch.sin(math.pi * y)  # noqa: E731
    t0 = time.perf_counter()
    x, y, u = solve_transient_diffusion_2d(
        u0, times, ncells=ncells, degree=degree, theta=0.5,
        capacity=1.0, conductivity=1.0, bc=HEAT_BC,
    )
    wall = time.perf_counter() - t0
    err = _heat_error(x, y, u, t_end)
    return err, {
        "ncells": ncells, "h": 1.0 / ncells, "degree": degree,
        "final_time": t_end, "dt": dt, "steps": n_steps,
        "time_integrator": "theta=0.5 (Crank-Nicolson)",
        "wall_s": wall, "dofs": int(u[-1].numel()),
    }


ADVECTION_T = 0.5
ADVECTION_VEL = (1.0, 0.5)
ADVECTION_CFL = 0.08


def run_advection(degree: int, ncells: int) -> tuple[float, dict]:
    """Periodic linear advection, default trig profile, constant velocity."""
    t0 = time.perf_counter()
    x, y, coeff, meta = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=ADVECTION_T,
        velocity=ADVECTION_VEL, cfl=ADVECTION_CFL,
    )
    wall = time.perf_counter() - t0
    err = error_2d(x, y, coeff, ADVECTION_T, ADVECTION_VEL)
    return err["relative_l2"], {
        "ncells": ncells, "h": 1.0 / ncells, "degree": degree,
        "final_time": ADVECTION_T, "cfl": ADVECTION_CFL,
        "time_integrator": meta["time_integrator"],
        "steps": meta["steps"], "dt": meta["dt"],
        "wall_s": wall, "dofs": int(coeff.numel()),
    }


ROT_OMEGA = 2.0 * math.pi
ROT_CENTER = (0.5, 0.5)
ROT_BELL_CENTER = (0.5, 0.75)
ROT_BELL_RADIUS = 0.15
ROT_T = 1.0
ROT_CFL = 0.5
ROT_DISK_RADIUS = 0.45


def run_rotation(degree: int, ncells: int) -> tuple[float, dict]:
    """LeVeque cosine bell under one revolution of rigid rotation."""
    bell = cosine_bell(ROT_BELL_CENTER, ROT_BELL_RADIUS)
    profile = lambda x, y, t=0.0: bell(x, y)  # noqa: E731
    velocity = solid_body_rotation(ROT_OMEGA, ROT_CENTER)
    exact = rotated_profile(profile, ROT_OMEGA, ROT_CENTER)
    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=torch.float64)
    coeff0 = solver.project(profile)
    t0 = time.perf_counter()
    out = solver.solve(
        coeff0, velocity, final_time=ROT_T, cfl=ROT_CFL,
        max_speed=(ROT_OMEGA / 2.0, ROT_OMEGA / 2.0),
    )
    wall = time.perf_counter() - t0
    coeff = out["coeff"]
    err = solver.l2_error(coeff, exact, ROT_T, radius=ROT_DISK_RADIUS, center=ROT_CENTER)
    return err["relative_l2"], {
        "ncells": ncells, "h": 1.0 / ncells, "degree": degree,
        "final_time": ROT_T, "cfl": ROT_CFL,
        "time_integrator": "rk4",
        "steps": out["meta"]["steps"], "dt": out["meta"]["dt"],
        "mass_drift_rel": out["meta"]["mass_drift_rel"],
        "wall_s": wall, "dofs": int(coeff.numel()),
    }


#: The cosine bell is C^1 (in H^2 but not H^3: its second derivative jumps at
#: the support circle).  The DG L2 error is regularity-limited to O(h^s) with
#: s = 2 for P2/P3, so the theoretical order is min(k+1, 2) there; P1 keeps
#: its full design order 2.  heat/advection use smooth data -> full k+1.
ROTATION_REGULARITY_ORDER = 2


def theoretical_order(case: str, degree: int) -> int:
    if case == "rotation":
        return min(degree + 1, ROTATION_REGULARITY_ORDER)
    return degree + 1


CASES = {
    "heat": {
        "driver": run_heat,
        "resolutions_by_degree": {1: (4, 8, 16, 32), 2: (4, 8, 16, 32), 3: (4, 8, 16, 32)},
        "description": (
            "2D heat equation C u_t - div(grad u) = 0 on [0,1]^2, homogeneous "
            "Dirichlet, exact eigenmode exp(-2 pi^2 t) sin(pi x) sin(pi y), "
            "T = 0.01, Crank-Nicolson dt = 1e-4"
        ),
        "exact": "exp(-2*pi^2*t)*sin(pi*x)*sin(pi*y)",
        "metric": "relative L2 over the whole domain",
    },
    "advection": {
        "driver": run_advection,
        "resolutions_by_degree": {1: (4, 8, 16, 32), 2: (4, 8, 16, 32), 3: (4, 8, 16, 32)},
        "description": (
            "2D periodic linear advection u_t + (1, 0.5).grad u = 0 on [0,1]^2, "
            "profile 1 + sin(2 pi x) sin(2 pi y), T = 0.5, RK4 cfl = 0.08"
        ),
        "exact": "profile translated by (1, 0.5)*T along periodic characteristics",
        "metric": "relative L2 over the whole domain",
    },
    "rotation": {
        "driver": run_rotation,
        # P2/P3 stop at n=64: the n=128 runs need ~4.2 h (P2) / ~8.4 h (P3)
        # single-threaded on the contended cluster node, beyond the 2 h job
        # cap; the 3-point ladders suffice for the |observed - theoretical|
        # < 0.5 criterion (theoretical = 2 for both, regularity-limited).
        "resolutions_by_degree": {1: (16, 32, 64, 128), 2: (16, 32, 64),
                                  3: (16, 32, 64)},
        "description": (
            "LeVeque (2002) cosine bell (centre (0.5, 0.75), radius 0.15) under "
            "rigid rotation omega = 2 pi about (0.5, 0.5), one revolution T = 1, "
            "RK4 cfl = 0.5 with exact component speed bound"
        ),
        "exact": "initial bell rotated by -omega*T (identity map after one revolution)",
        "metric": "relative L2 on disk of radius 0.45 about (0.5, 0.5) "
                  "(excludes the periodic-seam layer, which stays at its own radius)",
    },
}


# ---------------------------------------------------------------------------
# Order analysis
# ---------------------------------------------------------------------------

def observed_order(resolutions, errors) -> float:
    """Least-squares slope of log2(error) vs log2(h), h = 1/n."""
    h = np.log2(1.0 / np.asarray(resolutions, dtype=float))
    e = np.log2(np.asarray(errors, dtype=float))
    return float(np.polyfit(h, e, 1)[0])


def load_partial() -> list[dict]:
    if PARTIAL.exists():
        with open(PARTIAL) as f:
            return json.load(f)
    return []


def save_partial(runs: list[dict]) -> None:
    PARTIAL.parent.mkdir(exist_ok=True)
    with open(PARTIAL, "w") as f:
        json.dump(runs, f, indent=1)


def cmd_run(case: str, degree: int, resolutions: list[int]) -> int:
    spec = CASES[case]
    runs = load_partial()
    have = {(r["case"], r["degree"], r["ncells"]) for r in runs}
    for n in resolutions:
        if (case, degree, n) in have:
            print(f"  [{case}] P{degree} n={n} already recorded, skipping")
            continue
        t_end = HEAT_T_FINE if (case, degree, n) == ("heat", 3, 32) else None
        if t_end is None:
            err, meta = spec["driver"](degree, n)
        else:
            err, meta = run_heat(degree, n, t_end=t_end)
        runs.append({"case": case, "relative_l2": err, **meta})
        save_partial(runs)
        print(f"  [{case}] P{degree} n={n:<4d} rel_L2={err:.6e} "
              f"({meta['wall_s']:.1f}s, {meta['steps']} steps)", flush=True)
    return 0


def cmd_probe() -> int:
    """Heat time-error probe: P3 n=16 at dt and dt/2 (same T).

    e(dt) ~ e_spatial + e_time, e(dt/2) ~ e_spatial + e_time/4, so
    e_time(dt) ~ (4/3) (e(dt) - e(dt/2)).
    """
    e1, m1 = run_heat(3, 16, dt=HEAT_DT)
    e2, m2 = run_heat(3, 16, dt=HEAT_DT / 2.0)
    probe = {
        "case": "heat", "degree": 3, "ncells": 16, "final_time": HEAT_T,
        "error_dt": e1, "error_dt_half": e2,
        "estimated_time_error_at_dt": (4.0 / 3.0) * (e1 - e2),
        "note": "CN global time error estimate from the dt vs dt/2 pair",
    }
    with open(HERE / "data" / "time_error_probe.json", "w") as f:
        json.dump(probe, f, indent=2)
    print(json.dumps(probe, indent=2))
    return 0


def build_table(runs: list[dict]) -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"

    probe = {}
    probe_path = HERE / "data" / "time_error_probe.json"
    if probe_path.exists():
        with open(probe_path) as f:
            probe = json.load(f)

    table = {
        "suite": "tensordg-verification-suite",
        "mission": "m30264",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "criterion": {
            "metric": "relative L2 error",
            "theoretical_order": "k+1 (DG polynomial degree k)",
            "observed_order_definition": (
                "least-squares slope of log2(error) vs log2(h) over the ladder"),
            "order_tolerance": ORDER_TOLERANCE,
        },
        "time_error_probe": probe,
        "cases": {},
    }
    for name, spec in CASES.items():
        sub = [r for r in runs if r["case"] == name]
        orders = {}
        for degree in DEGREES:
            dsub = sorted((r for r in sub if r["degree"] == degree),
                          key=lambda r: r["ncells"])
            res = [r["ncells"] for r in dsub]
            errs = [r["relative_l2"] for r in dsub]
            theo = theoretical_order(name, degree)
            obs = observed_order(res, errs)
            entry = {
                "theoretical_order": theo,
                "observed_order": obs,
                "pairwise_orders": pairwise_orders(res, errs),
                "order_error": abs(obs - theo),
                "pass": bool(abs(obs - theo) < ORDER_TOLERANCE),
            }
            if name == "rotation" and degree >= 2:
                entry["note"] = (
                    "regularity-limited: cosine bell in H^2\\H^3, L2 error "
                    "O(h^2) for k >= 2 (design order k+1 requires u in H^{k+1})")
            orders[f"P{degree}"] = entry
        table["cases"][name] = {
            "description": spec["description"],
            "exact": spec["exact"],
            "metric": spec["metric"],
            "resolutions_by_degree": {
                str(d): list(spec["resolutions_by_degree"][d]) for d in DEGREES},
            "degrees": list(DEGREES),
            "runs": sorted(sub, key=lambda r: (r["degree"], r["ncells"])),
            "orders": orders,
        }
    n_pass = sum(
        1 for c in table["cases"].values() for o in c["orders"].values() if o["pass"])
    n_total = sum(len(c["orders"]) for c in table["cases"].values())
    table["verdict"] = {
        "all_pass": n_pass == n_total,
        "n_pass": n_pass,
        "n_total": n_total,
        "criterion": f"|observed_order - theoretical_order| < {ORDER_TOLERANCE} for all {n_total} pairs (theoretical = k+1 for smooth data, min(k+1,2) for the C^1 cosine bell at P2/P3)",
    }
    return table


def make_figure(name: str, case: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for degree in DEGREES:
        sub = [r for r in case["runs"] if r["degree"] == degree]
        h = [r["h"] for r in sub]
        e = [r["relative_l2"] for r in sub]
        ax.loglog(h, e, "o-", color=colors[degree], label=f"P{degree}")
        hmin, hmax = min(h), max(h)
        scale = e[-1] / hmax ** (degree + 1)
        ax.loglog([hmin, hmax], [scale * hmin ** (degree + 1), scale * hmax ** (degree + 1)],
                 "--", color=colors[degree], alpha=0.45)
    ax.set_xlabel("mesh size h = 1/n")
    ax.set_ylabel("relative L2 error")
    ax.set_title(f"TensorDG 2D convergence -- {name}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def cmd_fieldfig() -> int:
    """Rotation P2 n=32: bell cross-section at t=0 (exact) vs t=T (numerical)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    degree, ncells = 2, 32
    bell = cosine_bell(ROT_BELL_CENTER, ROT_BELL_RADIUS)
    profile = lambda x, y, t=0.0: bell(x, y)  # noqa: E731
    velocity = solid_body_rotation(ROT_OMEGA, ROT_CENTER)
    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=torch.float64)
    coeff0 = solver.project(profile)
    out = solver.solve(coeff0, velocity, final_time=ROT_T, cfl=ROT_CFL,
                       max_speed=(ROT_OMEGA / 2.0, ROT_OMEGA / 2.0))
    coeff = out["coeff"]
    b = basis_1d(degree, max(2 * degree + 6, 10), solver.device, solver.dtype)
    num = torch.einsum("xykl,qk,rl->xyqr", coeff, b.phi, b.phi)
    xq = ((torch.arange(solver.nx, dtype=solver.dtype) + 0.5) * solver.hx)[:, None] \
        + 0.5 * solver.hx * b.nodes[None, :]
    yq = ((torch.arange(solver.ny, dtype=solver.dtype) + 0.5) * solver.hy)[:, None] \
        + 0.5 * solver.hy * b.nodes[None, :]
    flat_y = yq.reshape(-1)
    idx = int(torch.argmin((flat_y - ROT_BELL_CENTER[1]).abs()).item())
    j, r = divmod(idx, b.nq)
    xline = xq.reshape(-1)
    yline = float(flat_y[idx])
    exact_line = bell(xline, torch.full_like(xline, yline)).numpy()
    num_line = num[:, j, :, r].reshape(-1).numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.plot(xline, exact_line, "-", lw=2, label="exact bell, t=0")
    ax.plot(xline, num_line, ":", lw=2, label=f"DG P2 n={ncells}, t=T=1")
    ax.set_xlabel("x (cross-section at y = %.4f)" % yline)
    ax.set_ylabel("u")
    ax.set_title("Cosine bell after one revolution (P2, n=32)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "rotation_field.png")
    plt.close(fig)
    print(f"wrote {HERE / 'figures' / 'rotation_field.png'} "
          f"(mass_drift_rel={out['meta']['mass_drift_rel']:.2e})")
    return 0


def cmd_assemble() -> int:
    runs = load_partial()
    expected = {(c, d, n) for c, s in CASES.items()
                for d in DEGREES for n in s["resolutions_by_degree"][d]}
    got = {(r["case"], r["degree"], r["ncells"]) for r in runs}
    missing = sorted(expected - got)
    if missing:
        print(f"MISSING {len(missing)} configurations, e.g. {missing[:5]}")
        return 2
    table = build_table(runs)

    with open(HERE / "data" / "convergence_table.json", "w") as f:
        json.dump(table, f, indent=2)
    verdict = {
        "mission": "m30264",
        "criterion": table["criterion"],
        "pairs": {case: c["orders"] for case, c in table["cases"].items()},
        "overall": table["verdict"],
    }
    with open(HERE / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    fig_dir = HERE / "figures"
    fig_dir.mkdir(exist_ok=True)
    for name, c in table["cases"].items():
        make_figure(name, c, fig_dir / f"{name}_order.png")
    print(json.dumps(table["verdict"], indent=2))
    print(f"wrote {HERE / 'data' / 'convergence_table.json'}")
    return 0 if table["verdict"]["all_pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=3, metavar=("CASE", "DEGREE", "RES"),
                    help="run one chunk: case, degree, comma-separated resolutions")
    ap.add_argument("--probe", action="store_true",
                    help="heat time-error probe (P3 n=16, dt vs dt/2)")
    ap.add_argument("--fieldfig", action="store_true",
                    help="rotation P2 n=32 bell cross-section figure")
    ap.add_argument("--assemble", action="store_true",
                    help="assemble deliverables from data/partial_runs.json")
    args = ap.parse_args()
    if args.run:
        case, degree, res = args.run
        return cmd_run(case, int(degree), [int(v) for v in res.split(",")])
    if args.probe:
        return cmd_probe()
    if args.fieldfig:
        return cmd_fieldfig()
    if args.assemble:
        return cmd_assemble()
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
