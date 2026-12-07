"""Checks of the selection-rule interpretation promoted in the narrative revision.

The production field/source-work implementation is unchanged. These tests compare
independent waveform primitives with the integrated-area formula and verify that
resolving equal-area shape differences requires nonuniform waveform weighting.
"""
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline

from qetgw import CrossIntegral, Geometry, Pulse, bump


def _primitive(center: float, half_width: float, area: float = 1.0):
    """Antiderivative of a smooth compact pulse with prescribed signed area."""
    x = np.linspace(-1.0, 1.0, 8001)
    cdf = cumulative_simpson(bump(x)[0], x=x, initial=0.0)
    cdf /= cdf[-1]
    interpolator = CubicSpline(x, cdf)

    def evaluate(u):
        v = (np.asarray(u, dtype=float) - center) / half_width
        return area * np.where(
            v <= -1.0, 0.0,
            np.where(v >= 1.0, 1.0, interpolator(np.clip(v, -1.0, 1.0))),
        )

    return evaluate


def test_equal_area_gap_profiles_stay_degenerate_when_controls_change():
    """Retiming/oscillating the controls changes the slope, not area selectivity."""
    settings = [
        (Pulse(), Pulse(center=6.0), Geometry()),
        (Pulse(T=0.7, Omega=1.1), Pulse(T=0.8, Omega=0.9, center=8.0),
         Geometry(D=3.5, psi=0.2)),
    ]
    slopes = []
    for A, B, geometry in settings:
        ci = CrossIntegral(A, B, geometry, n=260)
        # All these supports lie after the whole Alice control and before Bob.
        waveforms = [_primitive(2.5, 0.4), _primitive(3.6, 0.2),
                     _primitive(3.0, 0.7)]
        computed = [ci.waveform(f)['C1'] for f in waveforms]
        predicted = ci.burst(area=1.0)['C1']
        assert_allclose(computed, predicted, rtol=3e-10, atol=2e-13)
        zero_area = lambda u: waveforms[0](u) - waveforms[1](u)
        assert_allclose(ci.waveform(zero_area)['C1'], 0.0, atol=2e-13)
        slopes.append(predicted)
    assert not np.isclose(slopes[0], slopes[1], rtol=1e-3, atol=1e-12)


def test_nonuniform_weight_can_distinguish_equal_area_profiles():
    """Two equal-area shapes overlapping Alice need not give equal projections."""
    waveforms = [_primitive(-0.45, 0.3), _primitive(0.45, 0.3)]
    values = []
    for n in (260, 380):
        ci = CrossIntegral(Pulse(), Pulse(center=6.0), Geometry(), n=n)
        values.append([ci.waveform(f)['C1'] for f in waveforms])
    assert_allclose(values[0], values[1], rtol=2e-8, atol=1e-12)
    assert abs(values[1][0] - values[1][1]) > 1e-5
    # This demonstrates distinguishability of this pair, not waveform tomography.
