"""Trace the projection factor: compare modal_moments/local_mass with the true cell-mean."""
import numpy as np
import torch
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc
from tensordg.poisson_2d import _operators

ncells, degree = 32, 2
A, load, grid, meta = assemble_poisson_2d_bc(
    ncells, degree, 20.0,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    forcing=lambda x,y: torch.zeros_like(x), sparse=True,
)
x,y = grid["x"],grid["y"]
hx,hy = grid["hx"],grid["hy"]
modes = degree+1
print(f"hx={hx}, hy={hy}, hx*hy={hx*hy}")

nodes,w,phi,mass,stiffness,pl,pr,dl,dr = _operators(degree,x.device,x.dtype)
nq = len(nodes)
shape = (len(x),len(y),modes,modes)

# Replicate modal_moments.
def modal_moments(values):
    return (hx*hy/4)*torch.einsum("xyqr,q,r,qi,rj->xyij",values,w,w,phi,phi)

# Replicate local_mass.
indices = torch.arange(modes,dtype=x.dtype)
modal_norm = 1/(2*indices+1)
local_mass = hx*hy*modal_norm[:,None]*modal_norm
print(f"local_mass[0,0] = {local_mass[0,0].item()}  (expected hx*hy = {hx*hy})")

# Build values = sin(pi x) sin(pi y) at quadrature points.
xq = x[:,None,None,None]+hx*nodes[None,None,:,None]/2
yq = y[None,:,None,None]+hy*nodes/2
values = torch.sin(torch.pi*xq)*torch.sin(torch.pi*yq)

projected = modal_moments(values)
initial = projected/local_mass

# Analytical cell-mean for cell (8,8).
ix,iy = 8,8
xc = x[ix].item(); yc = y[iy].item()
analytic = (4/np.pi**2)*np.sin(np.pi*xc)*np.sin(np.pi*yc)*np.sin(np.pi*hx/2)*np.sin(np.pi*hy/2)
print(f"\nCell ({ix},{iy}):")
print(f"  projected[0,0] = {projected[ix,iy,0,0].item():.6e}")
print(f"  local_mass[0,0] = {local_mass[0,0].item():.6e}")
print(f"  initial[0,0] = {initial[ix,iy,0,0].item():.6e}")
print(f"  analytic cell-mean = {analytic:.6e}")
print(f"  ratio initial/analytic = {initial[ix,iy,0,0].item()/analytic:.4f}")

# Check: what is (hx*hy/4) * sum(w_q w_r values) for this cell?
raw = (w[:,None]*w[None,:]).ravel() @ values[ix,iy].ravel()
print(f"\n  raw sum(w_q w_r values) = {raw.item():.6e}")
print(f"  (hx*hy/4)*raw = {(hx*hy/4)*raw.item():.6e}")
print(f"  raw/(hx*hy) = {raw.item()/(hx*hy):.6e}  (this is the cell-mean)")
