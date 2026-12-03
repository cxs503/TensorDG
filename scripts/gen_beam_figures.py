"""Generate figures for the corotational beam benchmark report."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.case_corotational_beam_newmark import beam, ARMS, N_LADDER, L, EI, A_SECTION, CLAMP
from benchmarks.elastica_reference import tip_load_elastica

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# S2 Elastica: tip deflection vs lambda
lams = [1.0, 2.0, 5.0, 10.0]
refs = {lam: tip_load_elastica(lam)["dy_over_L"] for lam in lams}
arms_data = {"TL": [], "LIFE": []}
for arm in ARMS:
    for lam in lams:
        b = beam(32, arm)
        q, _ = b.solve_static({b.n_node - 1: (0.0, -lam * EI / L**2, 0.0)}, n_steps=20)
        dy = -b.tip_deflection(q)[1] / L
        arms_data[arm].append(dy)

axes[0].plot(lams, [refs[lam] for lam in lams], "k--", label="Exact elastica", marker="o")
axes[0].plot(lams, arms_data["TL"], "b-", label="TensorDG (consistent)", marker="s")
axes[0].plot(lams, arms_data["LIFE"], "r-", label="LIFE transplant", marker="^")
axes[0].set_xlabel("Load parameter λ = P L² / EI")
axes[0].set_ylabel("Tip deflection y/L")
axes[0].set_title("S2: Large-deflection elastica (n=32)")
axes[0].legend()
axes[0].grid(True)

# D1 Modal: frequency convergence
n_modes = 3
ref_freqs = []
for i in range(n_modes):
    # (kL)^2 * sqrt(EI / (rho A L^4))
    # We need the (kL)^2 values
    from tensordg.corotational_beam_2d import euler_bernoulli_frequency
    kl2 = euler_bernoulli_frequency(n_modes)
    ref_freqs.append(kl2[i] * np.sqrt(EI / (A_SECTION * L**4)))

ns = [2, 4, 8, 16, 32]
for arm in ARMS:
    freqs = []
    for n in ns:
        b = beam(n, arm)
        w = b.mode_frequencies(n_modes)
        freqs.append(w[0])  # first mode
    axes[1].plot(ns, freqs, "-o", label=f"{arm}")

axes[1].axhline(ref_freqs[0], color="k", linestyle="--", label="Exact ω₁")
axes[1].set_xlabel("Number of elements")
axes[1].set_ylabel("First natural frequency ω₁ (rad/s)")
axes[1].set_title("D1: Modal convergence (first mode)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
fig.savefig(REPO / "artifacts" / "case_corotational_beam_newmark" / "elastica_modal.png", dpi=150)
print("Saved elastica_modal.png")
