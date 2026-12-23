"""2-D acoustic cylinder scattering (Mie scattering) verification.

A plane acoustic wave ``p_inc = A exp(i k (x cos theta_0 + y sin theta_0))``
scatters off a rigid cylinder of radius ``a``.  The total field is
``p = p_inc + p_scatt`` where ``p_scatt`` satisfies the Sommerfeld radiation
condition at infinity.

The exact solution is a Fourier-Bessel series:

.. math::

   p(r, theta, t) = A e^{-i omega t}
     [ sum_{n=-inf}^{inf} i^n (J_n(kr) - (J_n'(ka)/H_n'(ka)) H_n(kr))
       e^{in(theta - theta_0)} ]

For a rigid cylinder, the boundary condition is ``partial p / partial r = 0``
at ``r = a``, which gives the scattering coefficient
``a_n = -J_n'(ka) / H_n'(ka)``.

The scattering cross-section per unit length is

.. math::

   sigma(theta) = lim_{r->inf} r |p_scatt|^2 / |p_inc|^2
                = | sum_{n=-inf}^{inf} a_n e^{in theta} |^2

Total scattering cross-section:

.. math::

   sigma_total = int_0^{2pi} sigma(theta) dtheta
               = 2 pi / k sum_{n=-inf}^{inf} |a_n|^2

References
----------
* Morse, P. M. & Feshbach, H. (1953), *Methods of Theoretical Physics* II,
  chap. 13 (scattering by a cylinder).
* Mei, C. C. (1969), *The Applied Dynamics of Ocean Surface Waves*, chap. 4.
* Cakmak, A. S. et al. (1975), *Elastic wave scattering by a cylindrical
  inclusion*, Geophysics 40, 530.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

__all__ = [
    "cylinder_scattering_exact",
    "cylinder_scattering_cross_section",
    "cylinder_scattering_total_cross_section",
    "cylinder_plane_wave_incident",
    "cylinder_scattering_field",
]


def _bessel_J(n: int, x: float) -> float:
    """Bessel function of the first kind J_n(x)."""
    from scipy.special import jv
    return float(jv(n, x))


def _bessel_J_prime(n: int, x: float) -> float:
    """Derivative of Bessel function J_n'(x)."""
    return 0.5 * (_bessel_J(n - 1, x) - _bessel_J(n + 1, x))


def _bessel_H(n: int, x: float) -> complex:
    """Hankel function of the first kind H_n^(1)(x)."""
    from scipy.special import hankel1
    return complex(hankel1(n, x))


def _bessel_H_prime(n: int, x: float) -> complex:
    """Derivative of Hankel function H_n^(1)'(x)."""
    return 0.5 * (_bessel_H(n - 1, x) - _bessel_H(n + 1, x))


def cylinder_scattering_exact(x: np.ndarray, y: np.ndarray,
                               t: float, radius: float = 0.1,
                               wave_number: float = 10.0,
                               incident_angle: float = 0.0,
                               amplitude: float = 1.0,
                               c: float = 1.0) -> np.ndarray:
    """Exact scattered field at (x, y) for a rigid cylinder.

    Returns ``(p_total, p_scatt)`` as numpy arrays.
    """
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    omega = c * wave_number

    # Incident field
    kx = wave_number * math.cos(incident_angle)
    ky = wave_number * math.sin(incident_angle)
    p_inc = amplitude * np.exp(1j * (kx * x + ky * y - omega * t))

    # Scattered field: Fourier-Bessel series
    ka = wave_number * radius
    n_max = max(int(ka + 4 * math.sqrt(ka)) + 10, 30)

    p_scatt = np.zeros_like(p_inc, dtype=complex)
    for n in range(-n_max, n_max + 1):
        # Scattering coefficient for rigid cylinder: a_n = -J_n'(ka)/H_n'(ka)
        Jn_prime = _bessel_J_prime(n, ka)
        Hn_prime = _bessel_H_prime(n, ka)
        if abs(Hn_prime) < 1e-15:
            a_n = 0.0
        else:
            a_n = -Jn_prime / Hn_prime

        # Hankel function H_n^(1)(kr)
        Hn = _bessel_H(n, wave_number * r)
        phase = 1j * n * (theta - incident_angle)
        p_scatt += 1j ** n * a_n * Hn * np.exp(phase)

    p_total = p_inc + p_scatt
    return np.real(p_total), np.real(p_scatt)


def cylinder_scattering_cross_section(theta: np.ndarray,
                                       radius: float = 0.1,
                                       wave_number: float = 10.0,
                                       c: float = 1.0) -> np.ndarray:
    """Scattering cross-section sigma(theta) vs angle.

    ``theta`` in radians, ``[0, 2*pi]``.
    """
    ka = wave_number * radius
    n_max = max(int(ka + 4 * math.sqrt(ka)) + 10, 30)

    sigma = np.zeros_like(theta)
    for i, th in enumerate(theta):
        amplitude = 0.0
        for n in range(-n_max, n_max + 1):
            Jn_prime = _bessel_J_prime(n, ka)
            Hn_prime = _bessel_H_prime(n, ka)
            if abs(Hn_prime) < 1e-15:
                a_n = 0.0
            else:
                a_n = -Jn_prime / Hn_prime
            amplitude += a_n * np.exp(1j * n * th)
        sigma[i] = abs(amplitude) ** 2

    return sigma


def cylinder_scattering_total_cross_section(radius: float = 0.1,
                                             wave_number: float = 10.0,
                                             c: float = 1.0) -> float:
    """Total scattering cross-section sigma_total."""
    ka = wave_number * radius
    n_max = max(int(ka + 4 * math.sqrt(ka)) + 10, 30)

    sigma_total = 0.0
    for n in range(-n_max, n_max + 1):
        Jn_prime = _bessel_J_prime(n, ka)
        Hn_prime = _bessel_H_prime(n, ka)
        if abs(Hn_prime) < 1e-15:
            a_n = 0.0
        else:
            a_n = -Jn_prime / Hn_prime
        sigma_total += abs(a_n) ** 2

    return 2.0 * math.pi / wave_number * sigma_total


def cylinder_plane_wave_incident(x: np.ndarray, y: np.ndarray,
                                  t: float, wave_number: float = 10.0,
                                  incident_angle: float = 0.0,
                                  amplitude: float = 1.0,
                                  c: float = 1.0) -> np.ndarray:
    """Incident plane wave only (no cylinder)."""
    kx = wave_number * math.cos(incident_angle)
    ky = wave_number * math.sin(incident_angle)
    omega = c * wave_number
    p = amplitude * np.cos(kx * x + ky * y - omega * t)
    return p
