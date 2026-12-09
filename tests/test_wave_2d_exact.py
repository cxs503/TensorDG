"""Regression test for DG-WAVE-2D-EXACT benchmark.

Verifies that the exact separable solution u(x,y,t) = sin(pi*x)*sin(pi*y)*cos(sqrt(2)*pi*t)
satisfies the 2D wave equation u_tt = c^2 lap(u) with Dirichlet BCs.
"""
import math
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_exact_solution_satisfies_pde():
    """Check that the exact solution satisfies the PDE at random points."""
    c = 1.0
    x = np.linspace(0.1, 0.9, 10)
    y = np.linspace(0.1, 0.9, 10)
    X, Y = np.meshgrid(x, y, indexing='ij')
    t = 0.5
    
    u = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.cos(math.sqrt(2) * np.pi * c * t)
    u_xx = -np.pi**2 * u
    u_yy = -np.pi**2 * u
    lap_u = u_xx + u_yy
    
    u_tt = -(math.sqrt(2) * np.pi * c)**2 * u
    
    residual = np.abs(u_tt - c**2 * lap_u)
    assert np.max(residual) < 1e-10, f"PDE residual too large: {np.max(residual)}"

def test_dirichlet_bc():
    """Check that the exact solution satisfies u=0 on boundaries."""
    c = 1.0
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    X, Y = np.meshgrid(x, y, indexing='ij')
    t = 0.5
    
    u = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.cos(math.sqrt(2) * np.pi * c * t)
    assert np.allclose(u, 0.0), f"Dirichlet BC violated: {u}"

if __name__ == "__main__":
    test_exact_solution_satisfies_pde()
    test_dirichlet_bc()
    print("All regression tests passed.")
