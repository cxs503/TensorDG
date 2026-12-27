#!/usr/bin/env python3
"""Generate figures for DG-NS-COUETTE-PLANAR-2D benchmark report."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load results
results_path = 'benchmarks/DG-NS-COUETTE-PLANAR-2D/results.json'
with open(results_path, 'r') as f:
    results = json.load(f)

y = np.array(results['y'])
u = np.array(results['u'])
u_exact = np.array(results['u_exact'])

# Plot 1: Velocity profile
plt.figure(figsize=(8, 6))
plt.plot(y, u, 'b-o', label='Numerical (DG P2)', markersize=4)
plt.plot(y, u_exact, 'r--', label='Exact (u = y/H)', linewidth=2)
plt.xlabel('y / H')
plt.ylabel('u / U')
plt.title('2D Plane Couette Flow: Velocity Profile')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_velocity_profile.png', dpi=150)
plt.close()

# Plot 2: Error profile
plt.figure(figsize=(8, 6))
error = u - u_exact
plt.plot(y, error, 'g-', label='Error (u_num - u_exact)')
plt.axhline(0, color='k', linestyle='-', linewidth=0.5)
plt.xlabel('y / H')
plt.ylabel('Error')
plt.title('2D Plane Couette Flow: Velocity Error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_error_profile.png', dpi=150)
plt.close()

print("Figures generated successfully.")
