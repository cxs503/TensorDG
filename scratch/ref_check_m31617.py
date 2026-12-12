"""Independent 4-path verification of R/T reference values (Z2/Z1 = 4)."""
import math
import numpy as np
import torch
from tensordg.elastic_1d_layered import (scattering_coefficients, interface_state,
                                         impedance, wave_speed)

Z1, Z2 = 1.0, 4.0
out = {}

# Path 1: hand algebra
out["hand"] = dict(R=(Z2 - Z1) / (Z1 + Z2), T=2 * Z2 / (Z1 + Z2))

# Path 2: repo closed-form coefficients (rho2=4, E2=4 -> Z2=4, c2=1)
r2, t2 = scattering_coefficients(1.0, 1.0, 4.0, 4.0)
out["repo_closed_form"] = dict(R=r2, T=t2)

# Path 3: repo Riemann solver on a pure right-going incident wave
z1 = impedance(1.0, 1.0); z2 = impedance(4.0, 4.0)
v_l = torch.tensor([-1.0 / z1]); s_l = torch.tensor([1.0])
v_r = torch.tensor([0.0]); s_r = torch.tensor([0.0])
v_star, s_star = interface_state(v_l, s_l, v_r, s_r,
                                 torch.tensor([z1]), torch.tensor([z2]))
refl = float(z1 * v_star) + 1.0   # left side: sigma = inc + refl, v = -inc/z1 + refl/z1
out["riemann_solver"] = dict(R=refl, T=float(s_star))

# Path 4: independent leapfrog FDTD of v_t = sigma_x/rho, sigma_t = E v_x
L, x_i = 4.0, 2.0
dx = 0.0005
x = np.arange(0, L + dx, dx)
rho = np.where(x < x_i, 1.0, 4.0)
E = np.where(x < x_i, 1.0, 4.0)
c = np.sqrt(E / rho)
dt = 0.4 * dx / c.max()
n = int(round(1.4 / dt))
def gauss(xv, center, width):
    return np.exp(-((xv - center) / width) ** 2)
sig = gauss(x, 1.0, 0.05)          # right-going: sigma = -Z v
Z = rho * c
v = -sig / Z
sig_h = sig - 0.5 * dt * np.gradient(v, dx) * E     # sigma at t=-dt/2
v_h = v + 0.5 * dt * np.gradient(sig, dx) / rho     # v at t=+dt/2
for k in range(n):
    v_h = v_h + dt * np.gradient(sig_h, dx) / rho
    v_h[0] = 0.0                                   # fixed end
    sig_h = sig_h + dt * np.gradient(v_h, dx) * E
    sig_h[-1] = 0.0                                # free end
    v, sig_h = v_h, sig_h
# t=1.4: reflected peak at x=2*xi - c1*t - xc = 1.6, transmitted peak at x=2.4
refl_peak = sig_h[np.argmin(np.abs(x - 1.6))]
tra_peak = sig_h[np.argmin(np.abs(x - 2.4))]
out["fdtd_independent"] = dict(R=refl_peak, T=tra_peak, dt=dt, steps=n)

for k, d in out.items():
    print(f"{k:18s} R={d['R']:+.6f}  T={d['T']:.6f}")
print("target: R=0.6 T=1.6")
ok = all(abs(out[k]["R"] - 0.6) < 5e-3 and abs(out[k]["T"] - 1.6) < 5e-3 for k in out)
print("ALL PATHS AGREE WITH 0.6/1.6:", ok)
