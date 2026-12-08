#!/usr/bin/env python3
"""Run DG-TG-NS-2D-RE100 benchmark and compute L2 errors."""
import sys
import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add TensorDG to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'tensordg'))

from tensordg.ns_dg_2d import solve_taylor_green_dg_2d, taylor_green_exact
from tensordg.euler_dg_2d import cell_fields

def main():
    # Parameters
    ncells = (32, 32)
    degree = 2
    final_time = 0.1
    amplitude = 0.1
    wavenumber = 1.0  # For domain [0, 2*pi]^2
    mu = 0.006283185307179586  # Re=100, L=2*pi, U=0.1 => nu = U*L/Re = 0.1*2*pi/100
    pressure = 1.0
    temperature = 1.0
    domain = ((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi))
    
    # Run solver
    print("Running solver...")
    x, y, coeff, metadata = solve_taylor_green_dg_2d(
        ncells=ncells,
        degree=degree,
        final_time=final_time,
        amplitude=amplitude,
        wavenumber=wavenumber,
        mu=mu,
        pressure=pressure,
        temperature=temperature,
        domain=domain,
        device='cpu',
        dtype=torch.float64,
    )
    
    # Evaluate cell fields
    fields = cell_fields(coeff)
    u_num = fields['velocity_x'].numpy()
    v_num = fields['velocity_y'].numpy()
    p_num = fields['pressure'].numpy()
    
    # Compute exact solution at t=final_time
    X, Y = np.meshgrid(x.numpy(), y.numpy(), indexing='ij')
    exact = taylor_green_exact(
        torch.from_numpy(X), torch.from_numpy(Y), final_time,
        amplitude, wavenumber, mu/pressure, pressure, temperature
    )
    u_ex = exact['velocity_x'].numpy()
    v_ex = exact['velocity_y'].numpy()
    p_ex = exact['pressure'].numpy()
    
    # Compute L2 errors
    def l2_error(num, ex):
        diff = num - ex
        l2_num = np.sqrt(np.sum(diff**2) * (2*np.pi/ncells[0]) * (2*np.pi/ncells[1]))
        l2_ex = np.sqrt(np.sum(ex**2) * (2*np.pi/ncells[0]) * (2*np.pi/ncells[1]))
        return l2_num / l2_ex if l2_ex > 0 else 0.0
    
    err_u = l2_error(u_num, u_ex)
    err_v = l2_error(v_num, v_ex)
    err_p = l2_error(p_num, p_ex)
    
    print(f"L2 Error u: {err_u:.6e}")
    print(f"L2 Error v: {err_v:.6e}")
    print(f"L2 Error p: {err_p:.6e}")
    
    # Save results
    results = {
        "mission_id": "m30706",
        "case": "DG-TG-NS-2D-RE100",
        "params": {
            "ncells": list(ncells),
            "degree": degree,
            "final_time": final_time,
            "amplitude": amplitude,
            "wavenumber": wavenumber,
            "mu": mu,
            "Re": 100.0,
            "domain": [list(domain[0]), list(domain[1])]
        },
        "errors": {
            "L2_error_u": err_u,
            "L2_error_v": err_v,
            "L2_error_p": err_p
        },
        "metadata": {
            "steps": metadata.get('steps', 0),
            "dt": metadata.get('dt', 0)
        }
    }
    
    out_dir = os.path.join(os.path.dirname(__file__), 'benchmarks', 'DG-TG-NS-2D-RE100')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
        
    # Generate plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # u field
    im0 = axes[0].pcolormesh(X, Y, u_num, shading='auto', cmap='RdBu_r')
    axes[0].set_title(f'u (num)')
    fig.colorbar(im0, ax=axes[0])
    
    # v field
    im1 = axes[1].pcolormesh(X, Y, v_num, shading='auto', cmap='RdBu_r')
    axes[1].set_title(f'v (num)')
    fig.colorbar(im1, ax=axes[1])
    
    # p field
    im2 = axes[2].pcolormesh(X, Y, p_num, shading='auto', cmap='RdBu_r')
    axes[2].set_title(f'p (num)')
    fig.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figures', 'tgv_fields.png'))
    plt.close()
    
    # Error plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    im0 = axes[0].pcolormesh(X, Y, u_num - u_ex, shading='auto', cmap='RdBu_r')
    axes[0].set_title(f'u error')
    fig.colorbar(im0, ax=axes[0])
    
    im1 = axes[1].pcolormesh(X, Y, v_num - v_ex, shading='auto', cmap='RdBu_r')
    axes[1].set_title(f'v error')
    fig.colorbar(im1, ax=axes[1])
    
    im2 = axes[2].pcolormesh(X, Y, p_num - p_ex, shading='auto', cmap='RdBu_r')
    axes[2].set_title(f'p error')
    fig.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figures', 'tgv_errors.png'))
    plt.close()
    
    print("Plots saved.")
    print(f"Results saved to {os.path.join(out_dir, 'results.json')}")

if __name__ == '__main__':
    main()
