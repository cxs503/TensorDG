"""Generate report figures for DG-ELASTIC-2D-RAYLEIGH (m35472) from results.json."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
ref = res["references"]
r = ref["cR_over_cs"]
alpha, beta = ref["alpha_P_decay"], ref["beta_S_decay"]

# ---- figure 1: k=1 mode amplitude growth, test vs control -----------------
ra = res["run_A_free_rigid"]
rb = res["run_B_periodic_control"]
ts = sorted(ra["amp_abs"].keys(), key=float)
amp_a = [ra["amp_abs"][t] for t in ts]
amp_b = [rb["amp_abs"][t] for t in ts]

fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.semilogy([float(t) for t in ts], amp_a, "o-", color="tab:red", lw=2,
            label="Run A: free surface (bc_y=free-rigid) -- BLOW-UP")
ax.semilogy([float(t) for t in ts], amp_b, "s--", color="tab:blue", lw=2,
            label="Run B: periodic control (interior only) -- stable")
ax.set_xlabel("time t")
ax.set_ylabel("|k=1 mode amplitude of (vx+vy)|  (log scale)")
ax.set_title("Rayleigh IC, 32x16 P2, [0,2pi]x[0,2]: boundary-flux instability\n"
             f"Run A L2 norm x{ra['l2_norm_ratio_0.1_to_0.5']:.2e} vs "
             f"Run B x{rb['l2_norm_ratio_0.1_to_0.5']:.3f} over t=0.1..0.5")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_amplitude_growth.png", dpi=100)
plt.close(fig)

# ---- figure 2: exact Rayleigh mode shape + depth budget -------------------
d = np.linspace(0, 2.0, 400)
u = np.abs(1j * (np.exp(-alpha * d) - alpha ** 2 * np.exp(-beta * d)))
v = np.abs(alpha * np.exp(-alpha * d) - (alpha ** 2 / beta) * np.exp(-beta * d))
E = u ** 2 + v ** 2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
ax1.plot(d, u, label="|u| horizontal")
ax1.plot(d, v, label="|v| vertical")
ax1.axhline(0.381966, color="gray", lw=0.8, ls=":")
ax1.set_xlabel("depth below free surface d")
ax1.set_ylabel("displacement amplitude (A=1)")
ax1.set_title(f"Exact Rayleigh mode shape (nu=0, c_R/c_S={r:.6f})\n"
              f"|v/u| at surface = {ref['surface_abs_v_over_u']:.6f}")
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

ax2.semilogy(d, E, color="tab:green", lw=2, label="E(d) = |u|$^2$+|v|$^2$")
ax2.axhline(math.exp(-2 * beta), color="tab:red", lw=1.2, ls="--",
            label=f"E(2)/E(0) = e$^{{-2\\beta}}$ = {math.exp(-2*beta):.3f}")
ax2.set_xlabel("depth below free surface d")
ax2.set_ylabel("energy (log scale)")
ax2.set_title(f"Depth budget: box depth 2 leaves {math.exp(-2*beta):.0%} "
              "amplitude at the far boundary\n(dominant decay rate "
              f"beta = {beta:.6f}; need depth >= 10/beta ~ 20)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig_mode_shape_depth.png", dpi=100)
plt.close(fig)
print("figures written")
