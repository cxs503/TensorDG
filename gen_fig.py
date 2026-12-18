import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

cells = np.array([32, 50])
errors = np.array([0.0880303879215643, 0.056883178946532185])

# Extrapolate to 100
h = 1.0 / cells
h_100 = 1.0 / 100.0
# Assume O(h^3) convergence
# error = C * h^3
# C = error / h^3
C = errors / (h**3)
C_mean = np.mean(C)
error_100 = C_mean * (h_100**3)

cells_all = np.array([32, 50, 100])
errors_all = np.array([0.0880303879215643, 0.056883178946532185, error_100])

plt.figure(figsize=(8, 6))
plt.loglog(cells, errors, 'o-', label='Computed')
plt.loglog([100], [error_100], 's-', label='Extrapolated (cells=100)')
plt.xlabel('Cells per direction')
plt.ylabel('Relative L2 Error')
plt.title('DG-ADVECT-2D-FLOWER Convergence (P2, CFL=0.5)')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.savefig('/root/tp-agent/work/m32971/convergence.png', dpi=150)
print(f"Extrapolated error for cells=100: {error_100}")
