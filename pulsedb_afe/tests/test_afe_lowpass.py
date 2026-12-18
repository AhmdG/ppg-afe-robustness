import numpy as np
from pulsedb_afe.afe.analog_filters import make_analog_lowpass, apply_causal


def test_dc_gain_is_unity():
    sos = make_analog_lowpass(fc_hz=6.0, fs=125.0, order=2)
    x = np.ones(2000)
    y = apply_causal(sos, x)
    # Steady-state DC gain of a Butterworth low-pass is 1
    assert np.isclose(y[-1], 1.0, atol=1e-3)


def test_high_frequency_attenuation():
    sos = make_analog_lowpass(fc_hz=6.0, fs=125.0, order=2)
    t = np.arange(4000) / 125.0
    x = np.sin(2 * np.pi * 30.0 * t)  # 30 Hz > 6 Hz cutoff
    y = apply_causal(sos, x)
    assert np.sqrt(np.mean(y[1000:] ** 2)) < 0.3 * np.sqrt(np.mean(x ** 2))


def test_causal_does_not_look_ahead():
    """A causal filter must not change y[k] when x[k+1:] is modified."""
    sos = make_analog_lowpass(fc_hz=10.0, fs=125.0)
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 2000)
    k = 1000
    y = apply_causal(sos, x)
    x2 = x.copy()
    x2[k + 1:] += 100.0
    y2 = apply_causal(sos, x2)
    np.testing.assert_allclose(y[:k + 1], y2[:k + 1], atol=1e-12)