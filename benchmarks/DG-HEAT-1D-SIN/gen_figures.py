#!/usr/bin/env python3
"""Generate figures for DG-HEAT-1D-SIN benchmark report."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._modal_1d import sample, save_profile
from tensordg.heat_1d import exact_temperature, heat_error, solve_heat_1d


def main():
    ncells = 16
    degree = 2
    penalty = 20.0
    final_time = 0.1
    device = "cpu"
    dtype = torch.float64

    centers, coeff, metadata = solve_heat_1d(
        ncells=ncells, degree=degree, final_time=final_time, penalty=penalty, device=device, dtype=dtype
    )

    # Sample numerical solution
    x_sample, numerical = sample(coeff, 801)
    exact = exact_temperature(torch.as_tensor(x_sample, dtype=dtype), final_time).numpy()

    # Plot 1: Profile comparison
    save_profile(
        'benchmarks/DG-HEAT-1D-SIN/profile.png',
        x_sample, numerical, exact,
        f'1D Heat Equation Profile at t={final_time} (P{degree}, {ncells} cells)',
        ylabel='Temperature'
    )

    # Plot 2: Space-time solution (simplified)
    times = np.linspace(0, final_time, 21)
    xx, tt = np.meshgrid(x_sample, times)
    exact_xt = exact_temperature(
        torch.as_tensor(xx, dtype=dtype),
        torch.as_tensor(tt, dtype=dtype)
    ).numpy()
    numerical_xt = np.zeros_like(exact_xt)
    for i, t in enumerate(times):
        _, coeff_t, _ = solve_heat_1d(ncells, degree, float(t), penalty=penalty, device=device, dtype=dtype)
        _, vals = sample(coeff_t, len(x_sample))
        numerical_xt[i, :] = vals
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    vmin = min(numerical_xt.min(), exact_xt.min())
    vmax = max(numerical_xt.max(), exact_xt.max())
    levels = np.linspace(vmin, vmax, 41)
    for ax, field, title in zip(axes[:2], (numerical_xt, exact_xt), ("DG Numerical", "Exact")):
        image = ax.contourf(xx, tt, field, levels=levels, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        fig.colorbar(image, ax=ax, shrink=0.86)
    image = axes[2].contourf(xx, tt, np.abs(numerical_xt - exact_xt), levels=40, cmap="magma")
    axes[2].set_title("Absolute Error")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("t")
    fig.colorbar(image, ax=axes[2], shrink=0.86)
    fig.suptitle("Heat equation space-time solution")
    fig.savefig('benchmarks/DG-HEAT-1D-SIN/space_time.png', dpi=160)
    plt.close(fig)

    print("Figures generated: profile.png, space_time.png")


if __name__ == "__main__":
    main()
