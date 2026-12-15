import math

import pytest
import torch

from tensordg.advection_diffusion_1d import solve_transient_advection_diffusion_1d


def test_periodic_mode_amplitude_phase_and_mass():
    time = torch.linspace(0, .1, 51, dtype=torch.float64)
    centers, states, _ = solve_transient_advection_diffusion_1d(
        time, lambda x: 1 + torch.cos(2 * math.pi * x), periodic=True, ncells=20,
        degree=2, speed=1., peclet=100.)
    # Reference cell means of the translated and damped Fourier mode.
    exact = 1 + (math.sin(math.pi/20)/(math.pi/20) * math.exp(-.004*math.pi**2)
                 * torch.cos(2*math.pi*(centers-.1)))
    assert (states[-1,:,0] - exact).abs().max() < 1e-4
    assert (states[:,:,0].mean(1)-1).abs().max() < 1e-10


@pytest.mark.parametrize("startup", [False, True])
def test_fixed_equal_boundaries_preserve_a_constant(startup):
    _, states, _ = solve_transient_advection_diffusion_1d(
        [0,.005,.02], 3., left_value=3., right_value=3., rannacher=startup)
    torch.testing.assert_close(states, states[0].expand_as(states), atol=1e-10, rtol=0)
