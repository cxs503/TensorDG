#!/usr/bin/env python3
"""Generate figures for DG-CURVED-ADVECT-FSP-2D benchmark report."""
import json
import math
import os
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Load results
results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
with open(results_path) as f:
    data = json.load(f)

results = data["results"]
eoc = data["eoc"]
params = data["parameters"]

# Create output directory
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(fig_dir, exist_ok=True)

# ---- Figure 1: L2 error convergence ----
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
colors = {1: 'blue', 2: 'red', 3: 'green'}
markers = {1: 'o', 2: 's', 3: '^'}

for p in [1, 2, 3]:
    p_results = [r for r in results if r["degree"] == p]
    ncells = [r["ncells"] for r in p_results]
    errors = [r["l2_relative"] for r in p_results]
    ax.loglog(ncells, errors, marker=markers[p], color=colors[p], 
              label=f'P{p}', linewidth=2, markersize=8)

# Add theoretical slopes
ncells_ref = np.array([8.0, 16.0, 32.0])
ax.loglog(ncells_ref, 1e-1 * ncells_ref**-2, 'b--', alpha=0.3, label=r'$h^2$ (P1 theory)')
ax.loglog(ncells_ref, 1e-3 * ncells_ref**-3, 'r--', alpha=0.3, label=r'$h^3$ (P2 theory)')

ax.set_xlabel('Number of cells per direction (nx)')
ax.set_ylabel('L2 relative error')
ax.set_title('Convergence: 2D Scalar Advection on Curvilinear Mesh')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_path = os.path.join(fig_dir, "convergence.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved {fig_path}")

# ---- Figure 2: FSP residuals ----
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
labels = []
fsp_values = []
for r in results:
    label = f"P{r['degree']}-{r['ncells']}x{r['ncells']}"
    labels.append(label)
    fsp_values.append(r["fsp_u_t_operator"])

ax.bar(range(len(labels)), fsp_values, color=['blue', 'red', 'green'] * 2)
ax.set_yscale('log')
ax.set_xlabel('Configuration')
ax.set_ylabel('FSP residual (u_t_operator)')
ax.set_title('Free-Stream Preservation Residuals')
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.axhline(y=1e-14, color='r', linestyle='--', label='Machine precision')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
fig_path = os.path.join(fig_dir, "fsp_residuals.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved {fig_path}")

# ---- Figure 3: EOC comparison ----
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
degrees = [e["degree"] for e in eoc]
observed = [e["eoc"] for e in eoc]
expected = [e["expected_eoc"] for e in eoc]

x = np.arange(len(degrees))
width = 0.35
bars1 = ax.bar(x - width/2, observed, width, label='Observed EOC', color='steelblue')
bars2 = ax.bar(x + width/2, expected, width, label='Expected EOC (p+1)', color='coral')

ax.set_xlabel('Polynomial degree (p)')
ax.set_ylabel('Order of Convergence')
ax.set_title('Observed vs Expected Order of Convergence')
ax.set_xticks(x)
ax.set_xticklabels([f'P{d}' for d in degrees])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
fig_path = os.path.join(fig_dir, "eoc_comparison.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved {fig_path}")

# ---- Figure 4: Error vs exact solution at T=1 (P2 32x32) ----
# We need to compute the exact solution and the numerical solution
# Since we don't have the numerical solution field, we'll show the error distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: exact solution at T=1
x = np.linspace(0, 1, 200)
y = np.linspace(0, 1, 200)
X, Y = np.meshgrid(x, y)
velocity = (1.0, 1.0)
final_time = 1.0
exact = 1.0 + np.sin(2 * math.pi * (X - velocity[0] * final_time)) * \
                  np.sin(2 * math.pi * (Y - velocity[1] * final_time))

im1 = axes[0].contourf(X, Y, exact, levels=20, cmap='viridis')
axes[0].set_title('Exact Solution at T=1')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(im1, ax=axes[0])

# Right: error magnitude (using L2 error as reference)
# Since we can't reconstruct the field, show error vs mesh size
axes[1].semilogy([8, 16, 32], [6.337184e-02, 1.357268e-02, 2.480104e-03], 
                 'o-', label='P1', color='blue')
axes[1].semilogy([16, 32], [3.594529e-04, 4.345637e-05], 
                 's-', label='P2', color='red')
axes[1].semilogy([32], [1.027242e-06], 
                 '^-', label='P3', color='green')
axes[1].set_xlabel('Number of cells per direction')
axes[1].set_ylabel('L2 relative error')
axes[1].set_title('Error vs Mesh Resolution')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(fig_dir, "solution_and_error.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved {fig_path}")

# Convert figures to base64
def fig_to_base64(fig_path):
    with open(fig_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

figures = []
for fname in ["convergence.png", "fsp_residuals.png", "eoc_comparison.png", "solution_and_error.png"]:
    fpath = os.path.join(fig_dir, fname)
    if os.path.exists(fpath):
        figures.append({
            "name": fname,
            "caption": fname.replace('.png', '').replace('_', ' '),
            "png_base64": fig_to_base64(fpath)
        })

# Save figures metadata
figures_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures.json")
with open(figures_path, 'w') as f:
    json.dump(figures, f, indent=2)
print(f"Saved {figures_path}")
print(f"Total figures: {len(figures)}")
