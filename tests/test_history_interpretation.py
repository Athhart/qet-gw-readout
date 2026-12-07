"""Independent checks of the waveform/curvature interpretation added in this revision.

The original covariances and source-work model are unchanged. These tests check
new representations and the physical interpretation of their fixed-endpoint limit.
"""
import numpy as np
from numpy.testing import assert_allclose
from qetgw import Pulse, Geometry, CrossIntegral, bump, bump_norm, quadrature


def test_compact_strain_area_is_curvature_second_moment():
    x, w = quadrature(420)
    u = x + 3.0  # support 2 < u < 4, unit reference duration
    g, gp, gpp = bump(x)
    curvature = -0.5 * gpp
    area = float(w @ g)
    assert_allclose(w @ curvature, 0.0, atol=3e-11)
    assert_allclose(w @ (u * curvature), 0.0, atol=3e-11)
    assert_allclose(-w @ (u**2 * curvature), area, atol=3e-10)
    assert_allclose(area, bump_norm(), rtol=1e-12)
    # No distinguished time origin: lower moments vanish.
    assert_allclose(-w @ ((u - 1.37)**2 * curvature), area, atol=3e-10)


def test_temporal_kernel_plateau_reproduces_intervening_wave():
    ci = CrossIntegral(Pulse(), Pulse(center=6), Geometry(), n=240)
    s = ci.t - ci.tp
    pref = -ci.g.D**2 * ci.g.antenna / (4 * np.pi**2)
    integrand = (pref * ci.measure * ci.dqA * ci.dqB /
                 ((ci.tp - ci.t) * (ci.g.D**2 - s*s)**2))
    # Every endpoint pair encloses each of these locations in the control gap.
    sampled = []
    for xi in [1.1, 2.0, 3.0, 4.0, 4.9]:
        encloses = (xi > ci.t) & (xi < ci.tp)
        sampled.append(float(np.sum(integrand * encloses)))
    assert_allclose(sampled, ci.burst(area=1.0)['C1'], atol=2e-13)
    # Within a control support the endpoint selection changes the kernel.
    selected = float(np.sum(integrand * ((0.0 > ci.t) & (0.0 < ci.tp))))
    assert abs(selected - sampled[0]) > 1e-7


def test_zero_area_curvature_can_be_nonzero():
    x, weights = quadrature(360)
    # Integrate each compact lobe separately rather than spanning its endpoint.
    u = np.concatenate([2.5 + 0.5*x, 3.5 + 0.5*x])
    w = np.concatenate([0.5*weights, 0.5*weights])
    left = bump(2 * (u - 2.5))
    right = bump(2 * (u - 3.5))
    g = left[0] - right[0]
    curvature = -2 * (left[2] - right[2])
    assert_allclose(w @ g, 0.0, atol=1e-12)
    assert float(w @ curvature**2) > 1.0
    assert_allclose(-w @ (u**2 * curvature), 0.0, atol=2e-8)
