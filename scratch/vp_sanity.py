"""Quick sanity check: vortex pair initial condition + short DG run."""
import time
import torch

from tensordg import euler_dg_2d as dg2

GAMMA = 1.4
PI = torch.pi


def vortex_pair_initial(x, y, centers, circs, r0, rho0=1.0, p0=1.0):
    u = torch.zeros_like(x)
    v = torch.zeros_like(y)
    for (cx, cy), g in zip(centers, circs):
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        r2s = torch.where(r2 < 1e-30, torch.full_like(r2, 1e-30), r2)
        f = (1.0 - torch.exp(-r2 / r0**2)) / r2s
        u = u - (g / (2 * PI)) * f * (y - cy)
        v = v + (g / (2 * PI)) * f * (x - cx)
    rho = torch.full_like(x, rho0)
    p = torch.full_like(y, p0)
    return rho, u, v, p


def vorticity_integral(coeff, x, y, dx, dy, nodes, weights, basis, derivative):
    """Integrate omega = dv/dx - du/dy over the domain via modal derivatives."""
    nx, ny = coeff.shape[0], coeff.shape[1]
    # coeff: [nx, ny, k, l, 4]; u = comp 1/rho... use primitive at quad points
    # Evaluate derivatives directly from modal coefficients.
    # u(x,y) = sum_kl c_kl P_k(xi) P_l(eta); du/dx = (1/dx) sum c_kl P_k'(xi) P_l(eta)
    # We need primitive u,v. Get them by evaluating conservative->primitive at quad pts.
    # Simpler: evaluate u,v at quad points, then differentiate via modal deriv of the
    # *primitive* fields. But coeff stores conservative. Instead compute omega via
    # finite difference on a fine evaluation grid of u,v.
    # Here we just return placeholder; real measurement done in run.py.
    return None


def main():
    torch.set_num_threads(4)
    ncells = 16
    degree = 2
    final_time = 0.05
    cfl = 0.5
    domain = ((0.0, 1.0), (0.0, 1.0))
    centers = [(0.25, 0.5), (0.75, 0.5)]
    circs = [1.0, -1.0]
    r0 = 0.05

    def initial(x, y):
        return vortex_pair_initial(x, y, centers, circs, r0)

    t0 = time.time()
    x, y, coeff, meta = dg2.solve_euler_dg_2d(
        initial, ncells=ncells, degree=degree, domain=domain,
        final_time=final_time, cfl=cfl, periodic=(True, True),
        initial_projection="l2", device="cpu", dtype=torch.float64,
    )
    dt_wall = time.time() - t0
    print(f"steps={meta['steps']} dt={meta['dt']:.3e} wall={dt_wall:.1f}s")
    print(f"extrap to t=1.0: {dt_wall * (1.0 / final_time):.0f}s for {ncells} cells")

    # Evaluate u, v at cell centers (mode 00 = cell average of conservative)
    avg = coeff[..., 0, 0, :]
    rho = avg[..., 0]
    u = avg[..., 1] / rho
    v = avg[..., 2] / rho
    print(f"max|u|={u.abs().max().item():.3f} max|v|={v.abs().max().item():.3f}")
    print(f"min rho={rho.min().item():.4f} max rho={rho.max().item():.4f}")
    p = (GAMMA - 1) * (avg[..., 3] - 0.5 * (avg[..., 1]**2 + avg[..., 2]**2) / rho)
    print(f"min p={p.min().item():.4f} max p={p.max().item():.4f}")


if __name__ == "__main__":
    main()
