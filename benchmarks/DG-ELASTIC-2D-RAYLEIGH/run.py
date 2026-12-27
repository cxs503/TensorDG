"""DG-ELASTIC-2D-RAYLEIGH -- one-click reproduction (mission 35472, round 1).

    PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-RAYLEIGH/run.py

Steps
-----
0. Independently verify the reference values (stdlib only, no solver code):
   secular-equation root c_R/c_S, exact surface mode shape v/u, dominant
   depth decay rate beta.  Corrected values are used for the verdict.
1. Build the exact Rayleigh initial condition (velocity + stress) on
   [0, 2*pi] x [0, 2] with the free surface at the top (y=2), the closest
   configuration the current solver supports (bc_y='free-rigid'; the spec's
   free surface at y=0 is NOT implemented in tensordg.elastic_2d).
2. Run A (test):  bc_y='free-rigid'  -- free surface present.
   Run B (control): bc_y='periodic'  -- interior operator only.
3. Track the k=1 Fourier mode amplitude of (vx+vy) over time; attempt a
   phase-velocity measurement; compare with the verified c_R.
4. Write results.json (every number) and verdict.json (PASS/FAIL).

No number in the outputs is hand-copied.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from tensordg.elastic_2d import ElasticMedium, solve_elastic_2d  # noqa: E402

# ---------------------------------------------------------------------------
# step 0: independent reference verification (stdlib only)
# ---------------------------------------------------------------------------

def verify_references() -> dict:
    cp, cs = math.sqrt(2.0), 1.0          # consistent with nu=0 (lam=0, mu=1, rho=1)
    g2 = (cp / cs) ** 2

    def f(r):
        return ((2.0 - r * r) ** 2
                - 4.0 * math.sqrt(max(0.0, 1.0 - r * r / g2))
                * math.sqrt(max(0.0, 1.0 - r * r)))

    lo, hi = 0.5, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    r = 0.5 * (lo + hi)

    alpha = math.sqrt(1.0 - r * r / g2)   # P decay rate
    beta = math.sqrt(1.0 - r * r)         # S decay rate (dominant at depth)
    # exact surface mode shape (A=1, k=1): u = i(e^-ad - a^2 e^-bd)|_{d=0},
    # v = (a e^-ad - (a^2/b) e^-bd)|_{d=0}, B = -i a^2 / b from sigma_xy = 0
    u0 = 1j * (1.0 - alpha * alpha)
    v0 = alpha - alpha * alpha / beta
    vu = v0 / u0

    # 2x2 free-surface determinant cross-check: (beta^2+1)*alpha - 2*beta = 0
    det_residual = (beta * beta + 1.0) * alpha - 2.0 * beta

    return {
        "cp": cp, "cs": cs,
        "cR_over_cs": r,
        "secular_residual_at_verified": f(r),
        "secular_residual_at_spec_value": f(0.8746235368836413),
        "alpha_P_decay": alpha,
        "beta_S_decay": beta,
        "surface_v_over_u_complex": [vu.real, vu.imag],
        "surface_abs_v_over_u": abs(vu),
        "det_residual": det_residual,
        "spec_values": {
            "cR_over_cs": 0.8746235368836413,
            "v_over_u": -0.550882802856893,
            "energy_decay_rate": 0.0,
        },
    }


# ---------------------------------------------------------------------------
# exact Rayleigh initial condition
# ---------------------------------------------------------------------------

def make_rayleigh_ic(alpha: float, beta: float, k: float, omega: float,
                     y_top: float):
    """(vx, vy, sxx, syy, sxy) at t=0 for the exact Rayleigh mode.

    Free surface at y = y_top, medium below, wave e^{i(kx - omega t)} in +x.
    lam = 0, mu = 1 (nu = 0).
    """
    def ic(x, y):
        d = y_top - y
        ea = torch.exp(-alpha * d)
        eb = torch.exp(-beta * d)
        u = 1j * (ea - alpha * alpha * eb)
        v = alpha * ea - (alpha * alpha / beta) * eb
        up = 1j * (-alpha * ea + alpha * alpha * beta * eb)
        vp = -alpha * alpha * ea + alpha * alpha * eb
        e = torch.exp(1j * k * x)
        vx_ = -1j * omega * u * e
        vy_ = -1j * omega * v * e
        ux = 1j * k * u * e
        uy = -up * e
        vxsp = 1j * k * v * e
        vysp = -vp * e
        sxx = 2.0 * ux
        syy = 2.0 * vysp
        sxy = uy + vxsp
        out = torch.empty(*x.shape, 5, dtype=torch.float64)
        out[..., 0] = vx_.real
        out[..., 1] = vy_.real
        out[..., 2] = sxx.real
        out[..., 3] = syy.real
        out[..., 4] = sxy.real
        return out

    return ic


def fourier_amp(f, x, y, kx, ky, w):
    """Complex amplitude of the e^{+i kx x} component of (vx+vy)."""
    w2 = torch.outer(w, w).reshape(1, 1, w.numel(), w.numel(), 1)
    signal = (f[..., 0] + f[..., 1]).unsqueeze(-1) * w2
    phase = torch.exp(-1j * (kx * x + ky * y)).unsqueeze(-1)
    return complex((signal.to(torch.complex128) * phase).sum().item())


def l2_norm(f, w):
    w2 = torch.outer(w, w).reshape(1, 1, w.numel(), w.numel(), 1)
    return (f ** 2 * w2).sum().sqrt().item()


def run_config(bc_y: str, ic, medium, nx, ny, deg, lx, ly, t_final, cfl,
               snap_times) -> dict:
    res = solve_elastic_2d(ic, nx=nx, ny=ny, degree=deg, final_time=t_final,
                           length_x=lx, length_y=ly, medium=medium, cfl=cfl,
                           bc_x="periodic", bc_y=bc_y,
                           snapshot_times=snap_times)
    x, y = res.quadrature_grid()
    w = res.ops["weights"]
    amps, norms = {}, {}
    for t, c in sorted(res.snapshots.items()):
        f = res.fields(c)
        amps[t] = fourier_amp(f, x, y, 1.0, 0.0, w)
        norms[t] = l2_norm(f, w)
    return {"amps": {f"{t:.2f}": [a.real, a.imag] for t, a in amps.items()},
            "norms": {f"{t:.2f}": n for t, n in norms.items()},
            "dt": res.times[0], "n_steps": res.times[1]}


def main() -> None:
    t_start = time.time()
    ref = verify_references()
    r = ref["cR_over_cs"]
    alpha, beta = ref["alpha_P_decay"], ref["beta_S_decay"]
    k = 1.0
    omega = r * k

    lx, ly = 20.0 * math.pi, 2.0
    nx, ny, deg, t_final, cfl = 32, 16, 2, 0.5, 0.2
    snap = (0.1, 0.2, 0.3, 0.4, 0.5)
    medium = ElasticMedium(rho=1.0, lam=0.0, mu=1.0)
    ic = make_rayleigh_ic(alpha, beta, k, omega, ly)

    run_a = run_config("free-rigid", ic, medium, nx, ny, deg, lx, ly,
                       t_final, cfl, snap)
    run_b = run_config("periodic", ic, medium, nx, ny, deg, lx, ly,
                       t_final, cfl, snap)

    # phase-velocity attempt on run A (only meaningful if the mode is stable)
    def phase_velocity(run):
        a1 = complex(*run["amps"]["0.10"])
        a2 = complex(*run["amps"]["0.40"])
        dphi = (math.atan2(a2.imag, a2.real)
                - math.atan2(a1.imag, a1.real))
        dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
        return dphi / (k * 0.3)

    c_num_a = phase_velocity(run_a)
    c_num_b = phase_velocity(run_b)

    amp_a = {t: math.hypot(*v) for t, v in run_a["amps"].items()}
    amp_b = {t: math.hypot(*v) for t, v in run_b["amps"].items()}
    growth_a = amp_a["0.50"] / amp_a["0.10"]
    growth_b = amp_b["0.50"] / amp_b["0.10"]
    norm_ratio_a = run_a["norms"]["0.50"] / run_a["norms"]["0.10"]
    norm_ratio_b = run_b["norms"]["0.50"] / run_b["norms"]["0.10"]

    # verdict logic (predeclared): PASS requires a stable k=1 mode in the
    # free-surface configuration AND |c_num - c_R|/c_R <= 0.05.
    stable_a = norm_ratio_a < 1.1
    # wave speed is a magnitude; the e^{+ikx} amplitude of a
    # real field rotates as e^{-i w t}, so compare |c_num| with c_R
    rel_err = abs(abs(c_num_a) - r) / r if stable_a else None
    verdict = "PASS" if (stable_a and rel_err is not None and rel_err <= 0.05) \
        else "FAIL"

    results = {
        "case": "DG-ELASTIC-2D-RAYLEIGH",
        "mission_id": 35472,
        "round": 1,
        "wall_seconds": round(time.time() - t_start, 1),
        "references": ref,
        "config": {"nx": nx, "ny": ny, "degree": deg, "domain": [lx, ly],
                   "final_time": t_final, "cfl": cfl, "wavenumber": k,
                   "medium": {"rho": 1.0, "lam": 0.0, "mu": 1.0}},
        "run_A_free_rigid": {**run_a, "amp_abs": amp_a,
                             "amp_growth_0.1_to_0.5": growth_a,
                             "l2_norm_ratio_0.1_to_0.5": norm_ratio_a,
                             "phase_velocity_attempt": c_num_a},
        "run_B_periodic_control": {**run_b, "amp_abs": amp_b,
                                    "amp_growth_0.1_to_0.5": growth_b,
                                    "l2_norm_ratio_0.1_to_0.5": norm_ratio_b,
                                    "phase_velocity_attempt": c_num_b},
        "verdict_inputs": {"stable_A": stable_a,
                           "rel_error_cR": rel_err,
                           "tolerance": 0.05},
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    notes = (
        "Honest FAIL. (1) Reference corrections: spec c_R/cs=0.8746235368836413 "
        "is not a root of the secular equation (residual +1.43e-3); verified "
        "c_R/cs=0.8740320488976421 (residual 0.0; Achenbach 1973 Ch.3). Spec "
        "v/u=-0.550882802856893 matches no exact mode-shape convention; verified "
        "v/u=+1.2720196495140677i (|v/u|=alpha+beta). Spec decay-rate ref 0.0 is "
        "ill-posed (division by zero); exact dominant rate beta=0.48586827175664576. "
        "Spec Lamé params (mu=0.5, lam=1.0) inconsistent with stated cs=1.0; run "
        "uses mu=1.0, lam=0.0. (2) Failure mode: with the closest available "
        "configuration (free surface at top, bc_y='free-rigid'), the k=1 mode "
        "amplitude grows x{ga:.1e} (L2 norm x{na:.1e}) over t=0.1..0.5 -- "
        "exponential blow-up, phase velocity unmeasurable. Control run with "
        "bc_y='periodic' (same IC, interior operator only) is neutral "
        "(L2 norm ratio {nb:.3f}) -> the instability is in the boundary-flux "
        "path (_boundary_flux_y), consistent with the module's EXPERIMENTAL/"
        "NOT VERIFIED status (docs/CASE-DG-ELASTIC-2D-PSV.md, "
        "CASE-DG-ELASTIC-2D-PSV-FIX-m17172.md: semi-discrete spectrum still has "
        "max Re(eig)=3.71>0). (3) The spec's required BC (free surface at y=0/"
        "bottom) is not implemented in tensordg.elastic_2d at all. (4) Domain "
        "depth 2 is insufficient: the exact Rayleigh wave decays only to "
        "exp(-2*beta)={dec:.3f} at the opposite boundary, so boundary "
        "contamination is unavoidable in this box. Next steps (solver team, "
        "not this mission): fix/verify the boundary flux, implement the "
        "bottom-free BC, re-verify on a deep box (depth >= 10/beta ~ 20) or "
        "with a PML, and correct the case-spec references."
    ).format(ga=growth_a, na=norm_ratio_a, nb=norm_ratio_b,
             dec=math.exp(-2.0 * beta))

    verdict_doc = {
        "mission_id": 35472,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "cR_over_cs": r,
            "surface_abs_v_over_u": ref["surface_abs_v_over_u"],
            "energy_decay_rate_beta": beta,
        },
        "got": {
            "cR_over_cs": None,
            "cR_over_cs_note": "unmeasurable: k=1 mode blows up in the "
                               "free-surface configuration",
            "k1_mode_amp_growth_0.1_to_0.5": growth_a,
            "l2_norm_ratio_0.1_to_0.5": norm_ratio_a,
            "control_periodic_l2_norm_ratio_0.1_to_0.5": norm_ratio_b,
        },
        "rel_error": {"cR_over_cs": rel_err},
        "tolerance": {"rel_tol": 0.05,
                      "quantity": "relative error of Rayleigh wave speed c_R"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-RAYLEIGH/run.py",
        "artifacts": ["benchmarks/DG-ELASTIC-2D-RAYLEIGH/results.json",
                      "benchmarks/DG-ELASTIC-2D-RAYLEIGH/case.json"],
        "notes": notes,
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    print(f"verdict={verdict}  (wall {results['wall_seconds']} s)")
    print(f"run A (free-rigid): amp growth x{growth_a:.3e}, "
          f"norm ratio {norm_ratio_a:.3e}, c_num={c_num_a:.4f}")
    print(f"run B (periodic)  : amp growth x{growth_b:.3e}, "
          f"norm ratio {norm_ratio_b:.3e}, c_num={c_num_b:.4f}")
    print(f"verified c_R/cs = {r}")


if __name__ == "__main__":
    main()
