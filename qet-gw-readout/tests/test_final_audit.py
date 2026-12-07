"""Regression tests added during the final mathematical/software audit."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qetgw import Pulse, Geometry, CrossIntegral, kernels, causal_margin


@pytest.mark.parametrize('scale', [1e-6, 1e-3, 1e3, 1e5])
def test_covariance_and_ratio_do_not_depend_on_length_units(scale):
    base = CrossIntegral(Pulse(Omega=1.25), Pulse(Omega=1.25, center=6), Geometry(D=3), n=100)
    scaled = CrossIntegral(Pulse(T=scale, Omega=1.25/scale),
                           Pulse(T=scale, Omega=1.25/scale, center=6*scale),
                           Geometry(D=3*scale), n=100)
    a, b = base.evaluate(2., .3), scaled.evaluate(2./scale, .3)
    assert_allclose(b['C0']*scale**4, a['C0'], rtol=3e-12)
    assert_allclose(b['C1']*scale**4, a['C1'], rtol=3e-12)
    assert_allclose(b['R'], a['R'], rtol=3e-12)
    aa, bb = base.burst(1.2), scaled.burst(1.2*scale)
    assert_allclose(bb['C1']*scale**4, aa['C1'], rtol=3e-12)
    assert_allclose(bb['R'], aa['R'], rtol=3e-12)


def test_full_support_guard_detects_a_null_crossing_missed_by_coarse_nodes():
    # Eight-point Gauss nodes satisfy |t-t'| < 1.93, but the actual support
    # reaches |t-t'|=2 and therefore crosses D=1.98.
    with pytest.raises(ValueError, match='complete control supports'):
        CrossIntegral(Pulse(), Pulse(), Geometry(D=1.98), n=8, enforce_causal=False)


def test_no_burst_between_overlapping_controls():
    ci = CrossIntegral(Pulse(), Pulse(center=.5), Geometry(D=5), n=40, enforce_causal=False)
    with pytest.raises(ValueError, match='Alice to finish'):
        ci.burst()


def test_negative_spatial_radius_is_rejected():
    with pytest.raises(ValueError, match='nonnegative'):
        causal_margin(Pulse(), Pulse(center=6), Geometry(), ell=-.1)


def test_relative_cancellation_guard_retains_absolute_values():
    ci = CrossIntegral(n=40)
    for factor in (1e-25, 1., 1e25):
        ci.c0_abs_sum = factor
        ci.c0 = factor*1e-16
        assert np.isnan(ci.response_ratio(.2*factor))
        ci.c0 = factor*.1
        assert_allclose(ci.response_ratio(.2*factor), 4.)


def test_constant_waveform_and_arbitrary_primitive_offset():
    ci = CrossIntegral(Pulse(Omega=.5), Pulse(T=.8, Omega=.7, center=6), n=180)
    reference = ci.evaluate(0.)
    via_primitive = ci.waveform(lambda u: 2.3*u+17.)
    assert_allclose(via_primitive['C1'], 2.3*reference['C1'], rtol=2e-8, atol=1e-12)


def test_gap_kernel_independent_symbolic_differentiation():
    import sympy as sp
    s, D = sp.symbols('s D', real=True, nonzero=True)
    h = 1/(s*(D**2-s**2)**2)
    # For s<0, |s|^3=-s^3 in the manuscript's closed form.
    target = -2*(D**4-4*D**2*s**2+15*s**4)/(s**3*(D**2-s**2)**4)
    assert sp.simplify(-sp.diff(h,s,2)-target) == 0


def test_retarded_arrival_shift_has_the_same_interval_average():
    D, area, F = 3., 1.2, .8
    # The perturbed null condition is -dt^2+D^2+h0*D^2*F*area/dt=0.
    # Insert dt=D+h0*F*area/2; the residual must be quadratic.
    def residual(h0):
        dt = D+h0*F*area/2
        return -dt*dt+D*D+h0*D*D*F*area/dt
    assert abs(residual(1e-4)/residual(2e-4)-.25) < 2e-5


@pytest.mark.parametrize('omega,phase', [(np.nan,0.), (1.,np.inf)])
def test_nonfinite_wave_parameters_are_rejected(omega,phase):
    with pytest.raises(ValueError, match='finite'):
        kernels(0,6,Geometry(),omega,phase)


def test_work_reporting_preserves_the_covariance_cancellation_guard():
    from qetgw import work_values
    result = work_values(1e-20, 1e-6, Pulse(), Pulse(center=6),
                         EA=.1, c0_abs_sum=1e-3)
    assert np.isnan(result['R'])
    assert np.isfinite(result['W0']) and result['W0'] > 0
    assert np.isfinite(result['W1']) and result['W1'] > 0
