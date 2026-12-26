#!/usr/bin/env python3
"""Debug script for DG2DHelix solver."""
import torch
import numpy as np
import math
import sys

sys.path.insert(0, '/root/tp-agent/work/m35479')

from tensordg.advection_helix_2d import _operators, cosine_bell

# Test with constant velocity
nx = 16
ny = 16
degree = 2
dev = torch.device('cpu')
dtype = torch.float64

hx = 2.0 / nx
hy = 2.0 / ny

x = torch.arange(nx, device=dev, dtype=dtype) * hx - 1.0 + 0.5 * hx
y = torch.arange(ny, device=dev, dtype=dtype) * hy - 1.0 + 0.5 * hy

nodes, weights, phi, volume, phi_left, phi_right, dphi = _operators(degree, dev, dtype)
nq = nodes.shape[0]
p = degree + 1

print(f"nodes shape: {nodes.shape}")
print(f"phi shape: {phi.shape}")
print(f"dphi shape: {dphi.shape}")

# Quadrature point coordinates
xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]

print(f"xq shape: {xq.shape}")
print(f"yq shape: {yq.shape}")

# Face coordinates
xf = torch.arange(nx, device=dev, dtype=dtype) * hx - 1.0 + hx
yf = torch.arange(ny, device=dev, dtype=dtype) * hy - 1.0 + hy
XFace = xf[:, None, None]
YFaceNodes = yf[None, :, None]
XFaceNodes = x[:, None, None]
YFace = yf[None, :, None]

print(f"XFace shape: {XFace.shape}")
print(f"YFaceNodes shape: {YFaceNodes.shape}")
print(f"XFaceNodes shape: {XFaceNodes.shape}")
print(f"YFace shape: {YFace.shape}")

# Constant velocity
ax_const = 0.5 * torch.ones_like(xq)
ay_const = 0.25 * torch.ones_like(xq)

# Initial condition: cosine bell at (0, 0)
u0 = cosine_bell(xq, yq, center=(0.0, 0.0), radius=0.15)
print(f"u0 shape: {u0.shape}")

# Project onto modal space
_mode = torch.tensor([2 * k + 1 for k in range(p)], device=dev, dtype=dtype)
norm = torch.outer(_mode, _mode) / 4.0
coeff = torch.einsum("xyqr,q,r,qk,rl->xykl", u0, weights, weights, phi, phi) * norm[None, None]

# Compute mass
mass0 = float(coeff[:, :, 0, 0].sum().item() * hx * hy)
print(f"Mass initial: {mass0}")

# RHS computation
u = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

# Volume terms
ax_u = ax_const * u
ax_u_phi = torch.einsum("xyqr,r,rl->xyql", ax_u, weights, phi)
volx = torch.einsum("xyql,q,qk->xykl", ax_u_phi, weights, dphi)

ay_u = ay_const * u
ay_u_phi = torch.einsum("xyqr,q,qk->xykr", ay_u, weights, phi)
voly = torch.einsum("xykr,r,rl->xykl", ay_u_phi, weights, dphi)

# Flux terms - x faces
tr_r = torch.einsum("xykl,k->xyl", coeff, phi_right)
tr_l = torch.einsum("xykl,k->xyl", coeff, phi_left)
u_left = torch.einsum("xyl,rl->xyr", tr_r, phi)
u_right = torch.roll(torch.einsum("xyl,rl->xyr", tr_l, phi), -1, 0)

# Velocity at x-faces: XFace has shape (nx, 1, 1), YFaceNodes has shape (1, ny, 1)
# ax_const at x-faces: need to evaluate at (xf[i], yq[j, :]) for each i, j
ax_f = ax_const[:, :, 0, 0]  # (nx, ny) - velocity at x-faces (all eta points same for constant vel)
ax_f_expanded = ax_f[:, :, None]  # (nx, ny, 1)
print(f"ax_f shape: {ax_f.shape}")
print(f"ax_f_expanded shape: {ax_f_expanded.shape}")
print(f"u_left shape: {u_left.shape}")

flux_x = torch.where(ax_f_expanded >= 0.0, ax_f_expanded * u_left, ax_f_expanded * u_right)
f_r = torch.einsum("xyr,r,rl->xyl", flux_x, weights, phi)
f_l = torch.roll(f_r, 1, 0)
print(f"f_r shape: {f_r.shape}")

# y faces - need velocity at y-faces
# YFace has shape (1, ny, 1), XFaceNodes has shape (nx, 1, 1)
# ay_const at y-faces: evaluate at (xq[:, :, 0, :], yf[j]) for each i, j
ay_f = ay_const[0, 0, :, 0]  # This is wrong! Should be ay_const[:, :, 0, 0] evaluated at y-faces
# Actually, for constant velocity, ay_f should be the same everywhere
# Let me use the correct indexing
ay_f_correct = ay_const[:, :, 0, 0]  # (nx, ny) - but this is at quadrature points, not faces
# For constant velocity, the face velocity is the same as the quadrature velocity
# So ay_f should be (nx, ny) for each y-face
# But we need ay_f[j] for each y-face j, which is ay_const[:, j, :, :] averaged over xi

# For constant velocity, let's just use ay_const[0, 0, 0, 0]
ay_f_simple = ay_const[0, 0, 0, 0]  # scalar
ay_f_expanded = ay_f_simple * torch.ones(nx, ny, 1, device=dev, dtype=dtype)  # (nx, ny, 1)
print(f"ay_f_simple: {ay_f_simple}")
print(f"ay_f_expanded shape: {ay_f_expanded.shape}")

tr_t = torch.einsum("xykl,l->xyk", coeff, phi_right)
tr_b = torch.einsum("xykl,l->xyk", coeff, phi_left)
u_top = torch.einsum("xyk,qk->xyq", tr_t, phi)
u_bot = torch.roll(torch.einsum("xyk,qk->xyq", tr_b, phi), -1, 1)
print(f"u_top shape: {u_top.shape}")

flux_y = torch.where(ay_f_expanded >= 0.0, ay_f_expanded * u_top, ay_f_expanded * u_bot)
f_t = torch.einsum("xyq,q,qk->xyk", flux_y, weights, phi)
f_b = torch.roll(f_t, 1, 1)

# Assemble RHS
dx = torch.zeros(nx, ny, p, p, device=dev, dtype=dtype)
for k in range(p):
    dx[:, :, k, :] = (volx[:, :, k, :]
                    - phi_right[k] * f_r
                    + phi_left[k] * f_l)

dy = torch.zeros(nx, ny, p, p, device=dev, dtype=dtype)
for l in range(p):
    dy[:, :, :, l] = (voly[:, :, :, l]
                    - phi_right[l] * f_t
                    + phi_left[l] * f_b)

out = torch.zeros_like(coeff)
for k in range(p):
    out[:, :, k, :] += ((2 * k + 1) / hx) * dx[:, :, k, :]
for l in range(p):
    out[:, :, :, l] += ((2 * l + 1) / hy) * dy[:, :, :, l]

# Check RHS norm
rhs_norm = float(torch.sqrt(torch.sum(out ** 2)).item())
print(f"RHS norm: {rhs_norm}")

# For constant u and constant velocity, the RHS should be zero
# Let's check the volume term for constant u
test_u = torch.ones_like(xq)
test_volx = torch.einsum("xyql,q,qk->xykl",
    torch.einsum("xyqr,r,rl->xyql", ax_const * test_u, weights, phi), weights, dphi)
print(f"Test volx (constant u=1) norm: {float(torch.sqrt(torch.sum(test_volx ** 2)).item())}")
print(f"Test volx[0,0]: {test_volx[0, 0]}")
