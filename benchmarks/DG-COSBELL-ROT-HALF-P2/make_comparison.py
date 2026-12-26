#!/usr/bin/env python3
"""Generate comparison figures for DG-COSBELL-ROT-HALF-P2 audit."""
import base64
import io
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(CASE_DIR, "figures")
RESULTS_JSON = os.path.join(CASE_DIR, "results.json")

# Load results
with open(RESULTS_JSON) as f:
    results = json.load(f)

errors = results["errors"]

# Load field data
numerical = np.load(os.path.join(FIGURE_DIR, "numerical.npy"))
exact = np.load(os.path.join(FIGURE_DIR, "exact.npy"))
error = np.load(os.path.join(FIGURE_DIR, "error.npy"))
xq = np.load(os.path.join(FIGURE_DIR, "xq.npy"))
yq = np.load(os.path.join(FIGURE_DIR, "yq.npy"))

# Average over quadrature points to get cell-centered values
nx, ny, nq1, nq2 = numerical.shape
numerical_avg = numerical.mean(axis=(2, 3))
exact_avg = exact.mean(axis=(2, 3))
error_avg = error.mean(axis=(2, 3))

# Create figure
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: Numerical solution
im1 = axes[0].contourf(numerical_avg, levels=20, cmap='viridis')
axes[0].set_title('Numerical Solution (ncells=30, P2)')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(im1, ax=axes[0])

# Plot 2: Exact solution
im2 = axes[1].contourf(exact_avg, levels=20, cmap='viridis')
axes[1].set_title('Exact Solution (Rigid Rotation)')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.colorbar(im2, ax=axes[1])

# Plot 3: Error
im3 = axes[2].contourf(error_avg, levels=20, cmap='hot')
axes[2].set_title('Absolute Error |u_num - u_exact|')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
plt.colorbar(im3, ax=axes[2])

plt.tight_layout()
fig_path = os.path.join(FIGURE_DIR, "comparison.png")
fig.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close(fig)

# Convert to base64
with open(fig_path, 'rb') as f:
    fig_base64 = base64.b64encode(f.read()).decode('utf-8')

# Save figure info
fig_info = {
    "name": "comparison.png",
    "caption": "Comparison of numerical solution, exact solution, and absolute error for DG-COSBELL-ROT-HALF-P2 (ncells=30, P2, half revolution)",
    "png_base64": fig_base64,
    "errors": errors,
    "ncells": 30,
}

with open(os.path.join(FIGURE_DIR, "fig_info.json"), 'w') as f:
    json.dump(fig_info, f, indent=2)

print(f"Figure saved to {fig_path}")
print(f"Figure size: {os.path.getsize(fig_path)} bytes")
print(f"Error metrics: {json.dumps(errors, indent=2)}")
