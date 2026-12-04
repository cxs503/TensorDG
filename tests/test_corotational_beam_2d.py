"""Element-level regression tests for the corotational 2-node beam
(``tensordg.corotational_beam_2d``), backing the cross-validation report
``docs/XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON.md``.

These are the properties the XVAL arms rely on:
  * objectivity: a rigid rotation produces no internal force,
  * g = dU/dq (energy consistency of the TL formulation),
  * K_T = dg/dq (exact tangent, symmetric),
  * the LIFE transplant deviates from dU/dq (documented defect, measured),
  * small-deflection tip deflection = PL^3/(3EI),
  * first clamped-free frequency = (1.8751..)^2 sqrt(EI/(rho A L^4)),
  * Newmark: a non-dissipative run keeps the amplitude,
  * mass conservation: total mass = rho A L.
"""

import numpy as np
import pytest

from tensordg.corotational_beam_2d import (
    CorotationalBeam2D,
    euler_bernoulli_frequency,
    straight_beam,
    wrap_angle,
)

CLAMP = [(0, "x"), (0, "y"), (0, "theta")]
A_SECTION = 1.2e5      # A/I = 1.2e5  ->  h/L = 0.01 (slender)


def _beam(n=8, form="consistent", rho=1.0, bc=CLAMP):
    return straight_beam(1.0, n, E=1.0, A=A_SECTION, I=1.0, rho=rho, bc=bc, formulation=form)


def _grad_u(b, q, eps=1e-6):
    eye = np.eye(b.n_dof)
    return np.array(
        [(b.strain_energy(q + eps * eye[i]) - b.strain_energy(q - eps * eye[i])) / (2 * eps)
         for i in range(b.n_dof)]
    )


def _period_from_signal(t, s):
    """Period from upward zero crossings with linear interpolation."""
    zc = []
    for k in range(len(s) - 1):
        if s[k] < 0.0 <= s[k + 1]:
            frac = -s[k] / (s[k + 1] - s[k])
            zc.append(t[k] + frac * (t[k + 1] - t[k]))
    if len(zc) < 3:
        return float("nan"), len(zc)
    return float(np.mean(np.diff(zc))), len(zc)


def test_wrap_angle_range():
    a = np.array([0.0, np.pi, -np.pi, 3 * np.pi / 2, 5 * np.pi])
    w = wrap_angle(a)
    assert np.all(w <= np.pi + 1e-12) and np.all(w > -np.pi - 1e-12)


def test_total_mass_and_geometry():
    b = _beam(n=4)
    assert b.n_elem == 4 and b.n_dof == 15
    assert b.total_mass == pytest.approx(1.0 * A_SECTION * 1.0, rel=1e-12)
    assert np.allclose(b.L0, 0.25)


def test_rigid_body_rotation_gives_zero_internal_force():
    """Objectivity: q = rigid rotation of the initial geometry -> g ~ 0."""
    b = _beam()
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = np.zeros(b.n_dof)
    for i in range(b.n_node):
        q[3 * i: 3 * i + 2] = R @ b.x0[i] - b.x0[i]
        q[3 * i + 2] = th
    assert np.abs(b.internal_forces(q)).max() < 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_internal_force_is_gradient_of_strain_energy(seed):
    """g = dU/dq for the energy-consistent formulation (machine precision)."""
    rng = np.random.default_rng(seed)
    b = _beam()
    q = np.zeros(b.n_dof)
    q[3:] = rng.normal(scale=0.05, size=b.n_dof - 3)
    g = b.internal_forces(q)
    gn = _grad_u(b, q)
    assert np.linalg.norm(g - gn) / np.linalg.norm(g) < 1e-8


def test_tangent_is_exact_derivative_and_symmetric():
    """K_T = dg/dq (central differences) and K_T = K_T^T."""
    rng = np.random.default_rng(3)
    b = _beam()
    q = np.zeros(b.n_dof)
    q[3:] = rng.normal(scale=0.05, size=b.n_dof - 3)
    K = b.tangent_stiffness(q)
    assert np.allclose(K, K.T, atol=1e-10)
    eps = 1e-6
    eye = np.eye(b.n_dof)
    Kn = np.array(
        [(b.internal_forces(q + eps * eye[i]) - b.internal_forces(q - eps * eye[i])) / (2 * eps)
         for i in range(b.n_dof)]).T
    assert np.linalg.norm(K - Kn) / np.linalg.norm(K) < 1e-6


def test_life_transplant_deviates_from_energy_gradient():
    """The LIFE transplant is *not* the gradient of the consistent energy
    (documented defect); the deviation is measured, not hidden."""
    rng = np.random.default_rng(4)
    b = _beam(form="life")
    q = np.zeros(b.n_dof)
    q[3:] = rng.normal(scale=0.05, size=b.n_dof - 3)
    g = b.internal_forces(q)
    gn = _grad_u(b, q)
    # the two formulations differ at the level of the axial/transverse split;
    # this is a *measured* deviation, not a pass/fail on a magic number
    dev = np.linalg.norm(g - gn) / np.linalg.norm(g)
    assert dev > 1e-6  # they are genuinely different


def test_small_deflection_tip_deflection():
    """Cantilever tip load P: tip deflection = PL^3/(3EI) (small load)."""
    b = _beam()
    lam = 0.004
    P = lam * 1.0 / 1.0**2
    q, _ = b.solve_static({b.n_node - 1: (0.0, -P, 0.0)}, n_steps=1)
    dy = b.tip_deflection(q)[1]
    assert dy == pytest.approx(-lam / 3.0, rel=1e-4)


def test_first_clamped_free_frequency():
    """omega_1 = (1.8751..)^2 sqrt(EI/(rho A L^4))."""
    b = _beam(n=32, rho=1.0)
    w = b.mode_frequencies(1)[0]
    ref = (1.8751040687119611) ** 2 * np.sqrt(1.0 / (1.0 * A_SECTION * 1.0**4))
    assert w == pytest.approx(ref, rel=1e-4)


def test_euler_bernoulli_frequency_roots():
    """(kL)^2 = {1.8751, 4.6941, 7.8548, ...} for the clamped-free beam."""
    kl2 = euler_bernoulli_frequency(4)
    ref = np.array([1.8751040687119611, 4.6940911329741746,
                    7.854757438237613, 10.995540734875467]) ** 2
    assert np.allclose(kl2, ref, rtol=1e-6)


def test_newmark_keeps_amplitude():
    """A non-dissipative Newmark run (beta=1/4, gamma=1/2) keeps the
    free-vibration amplitude (no algorithmic damping): the peak-to-peak
    amplitude in the tail of a 5-period record is within 2 % of the head."""
    b = _beam(n=16, rho=1.0)
    w1 = b.mode_frequencies(1)[0]
    T1 = 2 * np.pi / w1
    dt = T1 / 200
    n_periods = 5
    # initial condition: static deflection under a small tip load, released
    q0, _ = b.solve_static({b.n_node - 1: (0.0, -0.004, 0.0)}, n_steps=1)
    res = b.solve_newmark(None, n_steps=int(n_periods * 200), dt=dt,
                          q0=q0, qdot0=np.zeros(b.n_dof))
    tip = res["q_hist"][:, 3 * (b.n_node - 1) + 1]
    head = tip[: int(0.1 * len(tip))]
    tail = tip[int(0.9 * len(tip)):]
    amp_head = 0.5 * (head.max() - head.min())
    amp_tail = 0.5 * (tail.max() - tail.min())
    assert amp_tail == pytest.approx(amp_head, rel=2e-2)


def test_newmark_second_order_time_convergence():
    """Newmark (beta=1/4, gamma=1/2) is second-order: halving dt reduces the
    period error of a free vibration by ~4x (error ~ dt^2)."""
    b = _beam(n=16, rho=1.0)
    w1 = b.mode_frequencies(1)[0]
    T1 = 2 * np.pi / w1
    q0, _ = b.solve_static({b.n_node - 1: (0.0, -0.004, 0.0)}, n_steps=1)

    def period_err(dt):
        n_periods = 5
        res = b.solve_newmark(None, n_steps=int(n_periods * T1 / dt), dt=dt,
                              q0=q0, qdot0=np.zeros(b.n_dof))
        t = res["t"]
        s = res["q_hist"][:, 3 * (b.n_node - 1) + 1]
        T, nzc = _period_from_signal(t, s)
        if not np.isfinite(T):
            return float("nan")
        return abs(T - T1) / T1

    e1 = period_err(T1 / 100)
    e2 = period_err(T1 / 200)
    assert np.isfinite(e1) and np.isfinite(e2)
    assert e2 < 0.35 * e1  # second order: error ~ dt^2 -> 4x reduction


def test_static_elastica_large_deflection():
    """Large-deflection elastica: tip deflection under a tip load with
    P L^2 / EI = 5 converges to the exact elastica (n=32)."""
    from scipy.integrate import quad

    # exact elastica: I0(theta0)^2 / 2 = lam, lam = P L^2 / EI
    def _I0(theta0):
        def integrand(t):
            psi = t * t
            num = 2.0 * t
            den = np.sqrt(max(np.sin(theta0) - np.sin(theta0 - psi), 1e-300))
            return num / den if t > 0.0 else 0.0
        val, _ = quad(integrand, 0.0, np.sqrt(theta0), limit=400, epsabs=1e-13, epsrel=1e-13)
        return val

    def _moments(theta0):
        def mk(fn):
            def integrand(t):
                psi = t * t
                th = theta0 - psi
                den = np.sqrt(max(np.sin(theta0) - np.sin(th), 1e-300))
                return 2.0 * t * fn(th) / den if t > 0.0 else 0.0
            v, _ = quad(integrand, 0.0, np.sqrt(theta0), limit=400, epsabs=1e-13, epsrel=1e-13)
            return v
        return mk(np.cos), mk(np.sin)

    lam = 5.0
    target = np.sqrt(2.0 * lam)
    lo, hi = 1e-9, np.radians(179.9)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _I0(mid) < target:
            lo = mid
        else:
            hi = mid
    theta0 = 0.5 * (lo + hi)
    I0 = _I0(theta0)
    cx, cy = _moments(theta0)
    ref_dy = cy / I0  # y_L / L

    b = _beam(n=32)
    P = lam * 1.0 / 1.0**2
    q, _ = b.solve_static({b.n_node - 1: (0.0, -P, 0.0)}, n_steps=20)
    dy = -b.tip_deflection(q)[1] / 1.0
    assert dy == pytest.approx(ref_dy, rel=1e-3)


def test_integration_caller_static_case():
    """L3 integration caller: ``tensordg.cases.corotational_beam_static``
    (``solve_cantilever_tip_load``) drives the production beam solver
    (``straight_beam`` + ``solve_static``) from the ``tensordg.cases``
    namespace -- the main-solver-side call path the maturity gate greps for.
    """
    from tensordg.cases.corotational_beam_static import solve_cantilever_tip_load

    q, rec, b = solve_cantilever_tip_load(n_elem=8, lam=0.004)
    dy = b.tip_deflection(q)[1] / b.L_ref
    ref_dy = -0.004 / 3.0
    assert dy == pytest.approx(ref_dy, rel=1e-4)
    assert rec.converged
    assert rec.iterations <= 5
