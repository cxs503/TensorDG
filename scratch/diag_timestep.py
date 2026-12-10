"""Verify: L2 error vs number of time steps for the Gaussian benchmark."""
import numpy as np
import torch
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

ncells, degree, sigma0, final_time = 32, 2, 0.1, 0.1
center = [0.5, 0.5]

def exact_solution(x, y, t):
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2 = sigma0**2 + 2*t
    return (sigma0**2 / sigma2) * torch.exp(-r2 / (2*sigma2))

def initial_temp(x, y):
    return exact_solution(x, y, 0.0)

bc = {"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"}

def l2_error(nsteps):
    times = np.linspace(0.0, final_time, nsteps+1)
    x, y, coeffs = solve_transient_diffusion_2d(
        initial_temperature=initial_temp, times=times, ncells=ncells, degree=degree,
        capacity=1.0, theta=0.5, bc=bc,
    )
    coeff = coeffs[-1]
    hx = hy = 1.0/ncells
    nodes, weights, phi, *_ = _operators(degree, x.device, x.dtype)
    xq = x[:,None,None,None] + 0.5*hx*nodes[None,None,:,None]
    yq = y[None,:,None,None] + 0.5*hy*nodes[None,None,None,:]
    numerical = torch.einsum("xykl,ak,bl->xyab", coeff, phi, phi)
    reference = exact_solution(xq, yq, final_time)
    w2 = weights[None,None,:,None]*weights[None,None,None,:]
    scale = 0.25*hx*hy
    abs_err = float(torch.sqrt(scale*torch.sum(w2*(numerical-reference)**2)).item())
    ref_norm = float(torch.sqrt(scale*torch.sum(w2*reference**2)).item())
    return abs_err/ref_norm

for nsteps in (1, 10, 50, 100, 200, 500):
    err = l2_error(nsteps)
    print(f"nsteps={nsteps:4d} (dt={final_time/nsteps:.5f}): relative L2 error = {err:.6f}")
