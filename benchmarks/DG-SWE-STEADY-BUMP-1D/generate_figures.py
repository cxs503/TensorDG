"""Generate figures for DG-SWE-STEADY-BUMP-1D benchmark report."""
import os
import sys

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add the worktree to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tensordg.swe_steady_bump import (
    bump_steady_state,
    bump_bed,
    DOMAIN,
    DISCHARGE,
    GRAVITY,
)

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(CASE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def main():
    # Compute exact solution
    x_exact = torch.linspace(DOMAIN[0], DOMAIN[1], 401, dtype=torch.float64)
    exact = bump_steady_state(x_exact)
    z_b = bump_bed(x_exact)
    h = exact["h"]
    u = exact["u"]
    
    # Compute Froude number profile
    froude = u / torch.sqrt(GRAVITY * h)
    
    # Plot 1: Free surface and bed
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_exact, exact["eta"], "k-", lw=2, label="Exact free surface")
    ax.plot(x_exact, z_b, "k--", lw=1, label="Bed $z_b$")
    ax.plot(x_exact, h, "C0:", lw=1.5, label="Exact depth $h$")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Elevation [m]")
    ax.set_title("Steady free surface over the bump")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "free_surface.png"), dpi=150)
    plt.close(fig)
    print(f"Saved {os.path.join(FIGURES_DIR, 'free_surface.png')}")
    
    # Plot 2: Froude number
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_exact, froude, "C1-", lw=2, label="Froude number $Fr$")
    ax.axhline(1.0, color="k", linestyle="--", lw=1, label="Critical ($Fr=1$)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Froude number")
    ax.set_title("Froude number distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "froude_number.png"), dpi=150)
    plt.close(fig)
    print(f"Saved {os.path.join(FIGURES_DIR, 'froude_number.png')}")


if __name__ == "__main__":
    main()
