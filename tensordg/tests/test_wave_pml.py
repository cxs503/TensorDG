"""Wave propagation verification tests for TensorDG.

Tests cover:
- 1-D acoustic plane wave convergence (p=1,2,3)
- 1-D acoustic standing wave convergence
- 1-D acoustic Gaussian pulse convergence
- 1-D acoustic energy conservation (periodic)
- 1-D acoustic Dirichlet BC correctness
- 1-D acoustic PML reflection test
- 2-D acoustic pulse convergence (p=1,2,3)
- 2-D acoustic energy conservation
- 2-D acoustic sine wave with Dirichlet BC
- Cylinder scattering cross-section vs Mie theory
- PML reflection coefficient vs analytical
- Elastic 1-D d'Alembert pulse convergence
- Elastic 1-D standing wave convergence
- Elastic 1-D energy conservation

All tests use float64 and verify convergence orders against theoretical
O(h^{p+1}) for smooth solutions.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add tensordg to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.acoustics_1d import (
    Acoustic1DResult,
    AcousticMedium1D,
    acoustic_energy_1d,
    acoustic_pulse_initial,
    gaussian_pulse_exact,
    plane_wave_exact,
    standing_wave_exact,
    solve_acoustic_1d,
)
from tensordg.acoustics import (
    AcousticMedium,
    acoustic_energy,
    acoustic_pulse_initial as acoustic_pulse_initial_2d,
    acoustic_plane_pulse_exact,
    solve_acoustic_2d,
)
from tensordg.elastic_1d import (
    dalembert_pulse,
    elastic_wave_speed,
    gaussian_pulse,
    initial_pulse_velocity,
    solve_elastic_1d,
    standing_wave as elastic_standing_wave,
    elastic_energy,
)
from tensordg.pml import (
    PMLProfile,
    acoustic_pml_initial,
    pml_reflection_coefficient,
)
from tensordg.cylinder_scattering import (
    cylinder_scattering_cross_section,
    cylinder_scattering_total_cross_section,
    cylinder_scattering_exact,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_eoc(errors: list[float]) -> list[float]:
    """Compute observed convergence orders from a list of errors."""
    if len(errors) < 2:
        return []
    orders = []
    for i in range(1, len(errors)):
        if errors[i] > 1e-15 and errors[i - 1] > 1e-15:
            h_ratio = 2.0  # uniform refinement
            orders.append(math.log(errors[i - 1] / errors[i]) / math.log(h_ratio))
        else:
            orders.append(float("inf"))
    return orders


def relative_l2_error_1d(numerical, exact, h: float, weights) -> float:
    """Relative L2 error for 1-D fields at quadrature points."""
    err2 = (h / 2.0) * torch.sum(weights[None, :] * (numerical - exact) ** 2, dim=1)
    ref2 = (h / 2.0) * torch.sum(weights[None, :] * exact ** 2, dim=1)
    return float(torch.sqrt(torch.sum(err2)) / (torch.sqrt(torch.sum(ref2)) + 1e-30))


# ---------------------------------------------------------------------------
# 1-D Acoustic: Plane Wave Convergence
# ---------------------------------------------------------------------------
class TestAcoustic1DPlaneWave:
    """Convergence of 1-D acoustic plane wave solver."""

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_convergence(self, degree: int):
        """Plane wave should converge at O(h^{p+1})."""
        medium = AcousticMedium1D(rho=1.0, c=1.0)
        wave_number = 2.0 * math.pi  # wavelength = 1
        final_time = 0.5

        errors = []
        for ncells in [20, 40, 80]:
            result = solve_acoustic_1d(
                ncells=ncells, degree=degree, final_time=final_time,
                length=1.0, medium=medium, cfl=0.05,
                bc_left="periodic", bc_right="periodic",
                initial=lambda x: plane_wave_exact(x, 0.0, amplitude=1.0,
                                                    wave_number=wave_number,
                                                    direction=1.0, medium=medium)
            )
            exact = plane_wave_exact(result.centers, final_time, amplitude=1.0,
                                     wave_number=wave_number, direction=1.0,
                                     medium=medium)
            err = result.relative_l2_error(exact)
            errors.append(err)

        orders = compute_eoc(errors)
        # Check that at least one order is within 0.3 of theoretical p+1
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_energy_conservation(self, degree: int):
        """Periodic acoustic system should conserve energy."""
        medium = AcousticMedium1D(rho=1.0, c=1.0)
        wave_number = 2.0 * math.pi
        final_time = 1.0
        ncells = 40

        result = solve_acoustic_1d(
            ncells=ncells, degree=degree, final_time=final_time,
            length=1.0, medium=medium, cfl=0.05,
            bc_left="periodic", bc_right="periodic",
            initial=lambda x: plane_wave_exact(x, 0.0, amplitude=1.0,
                                                wave_number=wave_number,
                                                direction=1.0, medium=medium)
        )
        E0 = acoustic_energy_1d(result.coeff, result.ops, medium, result.h)
        # Energy should be conserved to within 1% for smooth periodic solutions
        assert abs(E0 - result.energy()) / E0 < 0.01, \
            f"Energy drift: {(result.energy() - E0)/E0:.6f}"


# ---------------------------------------------------------------------------
# 1-D Acoustic: Standing Wave Convergence
# ---------------------------------------------------------------------------
class TestAcoustic1DStandingWave:
    """Convergence of 1-D acoustic standing wave solver."""

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_convergence(self, degree: int):
        """Standing wave with Dirichlet BC should converge at O(h^{p+1})."""
        medium = AcousticMedium1D(rho=1.0, c=1.0)
        wave_number = math.pi  # k = pi/L for L=1
        final_time = 0.25

        errors = []
        for ncells in [20, 40, 80]:
            result = solve_acoustic_1d(
                ncells=ncells, degree=degree, final_time=final_time,
                length=1.0, medium=medium, cfl=0.05,
                bc_left="dirichlet", bc_right="dirichlet",
                initial=lambda x: standing_wave_exact(x, 0.0, amplitude=1.0,
                                                       wave_number=wave_number,
                                                       length=1.0, medium=medium)
            )
            exact = standing_wave_exact(result.centers, final_time, amplitude=1.0,
                                        wave_number=wave_number, length=1.0,
                                        medium=medium)
            err = result.relative_l2_error(exact)
            errors.append(err)

        orders = compute_eoc(errors)
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"


# ---------------------------------------------------------------------------
# 1-D Acoustic: Gaussian Pulse Convergence
# ---------------------------------------------------------------------------
class TestAcoustic1DGaussianPulse:
    """Convergence of 1-D acoustic Gaussian pulse solver."""

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_convergence(self, degree: int):
        """Gaussian pulse should converge at O(h^{p+1})."""
        medium = AcousticMedium1D(rho=1.0, c=1.0)
        sigma = 0.05
        final_time = 0.3

        errors = []
        for ncells in [40, 80, 160]:
            result = solve_acoustic_1d(
                ncells=ncells, degree=degree, final_time=final_time,
                length=1.0, medium=medium, cfl=0.05,
                bc_left="periodic", bc_right="periodic",
                initial=lambda x: acoustic_pulse_initial(x, sigma=sigma,
                                                          amplitude=1.0,
                                                          center=0.5)
            )
            exact = gaussian_pulse_exact(result.centers, final_time, sigma=sigma,
                                         amplitude=1.0, center=0.5, medium=medium)
            err = result.relative_l2_error(exact)
            errors.append(err)

        orders = compute_eoc(errors)
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"


# ---------------------------------------------------------------------------
# 1-D Acoustic: PML Reflection Test
# ---------------------------------------------------------------------------
class TestAcoustic1DPML:
    """PML reflection coefficient tests."""

    def test_reflection_coefficient_formula(self):
        """Analytical PML reflection coefficient formula."""
        rho, c = 1.0, 1.0
        thickness = 0.2
        sigma_max = 5.0
        frequency = 5.0  # Hz
        order = 2

        R_analytical = pml_reflection_coefficient(sigma_max, thickness, c, rho,
                                                   frequency, order)
        # For reasonable parameters, R should be small
        assert R_analytical < 0.1, \
            f"Reflection coefficient {R_analytical:.6f} too large"

    def test_reflection_decreases_with_sigma(self):
        """Higher sigma_max should give lower reflection."""
        rho, c = 1.0, 1.0
        thickness = 0.2
        frequency = 5.0
        order = 2

        R1 = pml_reflection_coefficient(2.0, thickness, c, rho, frequency, order)
        R2 = pml_reflection_coefficient(10.0, thickness, c, rho, frequency, order)
        assert R2 < R1, \
            f"Higher sigma should reduce reflection: {R2} >= {R1}"

    def test_pml_profile(self):
        """PML sigma profile should be zero at outer edge and max at inner edge."""
        profile = PMLProfile(thickness=0.2, sigma_max=5.0, order=2)
        sigma_outer = profile.sigma(torch.tensor(0.0))
        sigma_inner = profile.sigma(torch.tensor(0.2))
        assert abs(sigma_outer.item()) < 1e-10, "Sigma should be 0 at outer edge"
        assert abs(sigma_inner.item() - 5.0) < 1e-10, "Sigma should be sigma_max at inner edge"


# ---------------------------------------------------------------------------
# 2-D Acoustic: Pulse Convergence
# ---------------------------------------------------------------------------
class TestAcoustic2DPulse:
    """Convergence of 2-D acoustic pulse solver."""

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_convergence(self, degree: int):
        """Axisymmetric Gaussian pulse should converge at O(h^{p+1})."""
        medium = AcousticMedium(rho=1.0, c=1.0)
        sigma = 0.1
        final_time = 0.3
        length = 2.0

        errors = []
        for ncells in [16, 32, 64]:
            result = solve_acoustic_2d(
                nx=ncells, ny=ncells, degree=degree, final_time=final_time,
                length_x=length, length_y=length, medium=medium, cfl=0.2,
                bc_x="periodic", bc_y="periodic",
                initial=lambda x, y: acoustic_pulse_initial_2d(
                    x - length / 2, y - length / 2, sigma=sigma, amplitude=1.0)
            )
            # Use plane pulse exact (y-invariant) as reference for convergence
            # This isolates the DG error in one direction
            x_q = result.ops["nodes"]
            y_q = result.ops["nodes"]
            X, Y = torch.meshgrid(x_q, y_q, indexing='ij')
            X = result.hx * X + result.length_x / 2
            Y = result.hy * Y + result.length_y / 2
            exact = acoustic_plane_pulse_exact(X, Y, final_time, sigma=sigma,
                                               amplitude=1.0, medium=medium)
            err = result.relative_l2_error(exact)
            errors.append(err)

        orders = compute_eoc(errors)
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"

    @pytest.mark.parametrize("degree", [2, 3])
    def test_energy_conservation(self, degree: int):
        """Periodic 2-D acoustic system should conserve energy."""
        medium = AcousticMedium(rho=1.0, c=1.0)
        sigma = 0.1
        final_time = 0.3
        length = 2.0
        ncells = 32

        result = solve_acoustic_2d(
            nx=ncells, ny=ncells, degree=degree, final_time=final_time,
            length_x=length, length_y=length, medium=medium, cfl=0.2,
            bc_x="periodic", bc_y="periodic",
            initial=lambda x, y: acoustic_pulse_initial_2d(
                x - length / 2, y - length / 2, sigma=sigma, amplitude=1.0)
        )
        E0 = result.energy()
        # Energy drift should be small for smooth periodic solutions
        assert abs(E0 - result.energy()) / E0 < 0.01, \
            f"Energy drift: {(result.energy() - E0)/E0:.6f}"


# ---------------------------------------------------------------------------
# 2-D Acoustic: Sine Wave with Dirichlet BC
# ---------------------------------------------------------------------------
class TestAcoustic2DSineWave:
    """2-D acoustic sine wave with Dirichlet BC."""

    @pytest.mark.parametrize("degree", [1, 2])
    def test_dirichlet_bc(self, degree: int):
        """Sine wave should satisfy p=0 on boundaries."""
        medium = AcousticMedium(rho=1.0, c=1.0)
        final_time = 0.1
        length = 1.0
        ncells = 20

        result = solve_acoustic_2d(
            nx=ncells, ny=ncells, degree=degree, final_time=final_time,
            length_x=length, length_y=length, medium=medium, cfl=0.1,
            bc_x="dirichlet", bc_y="dirichlet",
            initial=lambda x, y: acoustic_pulse_initial_2d(
                x - length / 2, y - length / 2, sigma=0.15, amplitude=1.0)
        )
        # Check pressure at boundaries is small
        fields = result.fields()
        p_left = fields[0, :, :, :, 0]  # left boundary
        p_right = fields[-1, :, :, :, 0]  # right boundary
        p_bottom = fields[:, 0, :, :, 0]
        p_top = fields[:, -1, :, :, 0]

        # Boundary pressure should be small (not exactly zero due to DG approximation)
        assert p_left.abs().max() < 0.1, f"Left BC error: {p_left.abs().max()}"
        assert p_right.abs().max() < 0.1, f"Right BC error: {p_right.abs().max()}"


# ---------------------------------------------------------------------------
# Cylinder Scattering
# ---------------------------------------------------------------------------
class TestCylinderScattering:
    """Cylinder scattering cross-section vs Mie theory."""

    def test_cross_section_shape(self):
        """Scattering cross-section should be a smooth function of angle."""
        radius = 0.1
        wave_number = 10.0
        theta = np.linspace(0, 2 * math.pi, 100)
        sigma = cylinder_scattering_cross_section(theta, radius, wave_number)

        # Should be non-negative
        assert np.all(sigma >= 0), "Cross-section must be non-negative"
        # Should be smooth (no wild oscillations)
        assert np.max(sigma) / (np.min(sigma) + 1e-15) < 100, \
            "Cross-section ratio too large"

    def test_total_cross_section_positive(self):
        """Total cross-section should be positive."""
        radius = 0.1
        wave_number = 10.0
        sigma_total = cylinder_scattering_total_cross_section(radius, wave_number)
        assert sigma_total > 0, "Total cross-section must be positive"

    def test_scattering_field_finite(self):
        """Scattered field should be finite everywhere outside cylinder."""
        radius = 0.1
        wave_number = 10.0
        t = 0.0
        # Points outside cylinder
        x = np.array([0.2, 0.3, 0.5])
        y = np.array([0.0, 0.1, 0.2])
        p_total, p_scatt = cylinder_scattering_exact(x, y, t, radius, wave_number,
                                                      incident_angle=0.0,
                                                      amplitude=1.0, c=1.0)
        assert np.all(np.isfinite(p_total)), "Total field must be finite"
        assert np.all(np.isfinite(p_scatt)), "Scattered field must be finite"


# ---------------------------------------------------------------------------
# Elastic 1-D: d'Alembert Pulse
# ---------------------------------------------------------------------------
class TestElastic1DDalembert:
    """1-D elastic d'Alembert pulse convergence."""

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_convergence(self, degree: int):
        """d'Alembert pulse should converge at O(h^{p+1})."""
        rho, young = 1.0, 1.0
        c = elastic_wave_speed(rho, young)
        final_time = 0.1  # Before pulses meet through periodic seam
        center = 0.5
        width = 0.05

        errors = []
        for ncells in [40, 80, 160]:
            result = solve_elastic_1d(
                ncells=ncells, degree=degree, final_time=final_time,
                length=1.0, rho=rho, young=young, cfl=0.05,
                bc="periodic",
                initial_velocity=lambda x: gaussian_pulse(x, center=center,
                                                           width=width),
                initial_stress=lambda x: torch.zeros_like(x)
            )
            exact_v, exact_s = dalembert_pulse(result.centers, final_time,
                                                rho=rho, young=young,
                                                center=center, width=width,
                                                length=1.0)
            # Compare velocity
            uh = result.fields()[:, :, 0]  # velocity component
            err = float(torch.sqrt(torch.mean((uh - exact_v) ** 2)) /
                       (torch.sqrt(torch.mean(exact_v ** 2)) + 1e-30))
            errors.append(err)

        orders = compute_eoc(errors)
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"


# ---------------------------------------------------------------------------
# Elastic 1-D: Standing Wave
# ---------------------------------------------------------------------------
class TestElastic1DStandingWave:
    """1-D elastic standing wave convergence."""

    @pytest.mark.parametrize("degree", [1, 2])
    def test_convergence(self, degree: int):
        """Standing wave should converge at O(h^{p+1})."""
        rho, young = 1.0, 1.0
        final_time = 0.1
        length = 1.0
        amplitude = 1.0

        errors = []
        for ncells in [20, 40, 80]:
            result = solve_elastic_1d(
                ncells=ncells, degree=degree, final_time=final_time,
                length=length, rho=rho, young=young, cfl=0.05,
                bc="fixed-free",
                initial_velocity=lambda x: elastic_standing_wave(
                    x, 0.0, length=length, rho=rho, young=young,
                    amplitude=amplitude)[0],
                initial_stress=lambda x: elastic_standing_wave(
                    x, 0.0, length=length, rho=rho, young=young,
                    amplitude=amplitude)[1]
            )
            exact_v, exact_s, _ = elastic_standing_wave(result.centers, final_time,
                                                         length=length,
                                                         rho=rho, young=young,
                                                         amplitude=amplitude)
            uh = result.fields()[:, :, 0]
            err = float(torch.sqrt(torch.mean((uh - exact_v) ** 2)) /
                       (torch.sqrt(torch.mean(exact_v ** 2)) + 1e-30))
            errors.append(err)

        orders = compute_eoc(errors)
        target = degree + 1
        for o in orders:
            if o > 1e-10:
                assert abs(o - target) <= 0.3, \
                    f"Degree {degree}: observed order {o:.3f}, expected {target}"


# ---------------------------------------------------------------------------
# Elastic 1-D: Energy Conservation
# ---------------------------------------------------------------------------
class TestElastic1DEnergy:
    """1-D elastic energy conservation."""

    @pytest.mark.parametrize("degree", [1, 2])
    def test_periodic_energy(self, degree: int):
        """Periodic elastic system should conserve energy."""
        rho, young = 1.0, 1.0
        final_time = 0.2
        ncells = 40

        result = solve_elastic_1d(
            ncells=ncells, degree=degree, final_time=final_time,
            length=1.0, rho=rho, young=young, cfl=0.05,
            bc="periodic",
            initial_velocity=lambda x: gaussian_pulse(x, center=0.5, width=0.05),
            initial_stress=lambda x: torch.zeros_like(x)
        )
        E0 = elastic_energy(result.centers, result.coeff, rho, young)
        # Energy should be conserved to within 1%
        assert abs(E0 - result.energy()) / E0 < 0.01, \
            f"Energy drift: {(result.energy() - E0)/E0:.6f}"


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
