import numpy as np
import pytest
from scipy.signal import sosfreqz
from pulsedb_afe.afe.sampling import simulate_sampling, anti_alias_sos


def test_identity_at_full_rate():
    x = np.random.default_rng(0).normal(size=1250)
    assert np.array_equal(simulate_sampling(x, 125.0), x)
    assert np.array_equal(simulate_sampling(x, None), x)


def test_length_preserved_at_lower_rate():
    for n in (1250, 5 * 1250, 9 * 1250 + 3):
        for fs in (100.0, 62.5, 50.0, 31.25, 25.0):
            assert len(simulate_sampling(np.random.default_rng(0).normal(size=n), fs)) == n


def test_upsampling_rejected():
    with pytest.raises(ValueError):
        simulate_sampling(np.zeros(100), 250.0)
    with pytest.raises(ValueError):
        simulate_sampling(np.zeros(100), 0.0)


def test_no_time_warp_across_context_lengths():
    """Old linspace(0, len-1, n) decimation stretched the time base by ~0.013%: output depended on context length."""
    f = 1.5
    def centre(nseg):
        t = np.arange(nseg * 1250) / 125.0
        y = simulate_sampling(np.sin(2 * np.pi * f * t), 50.0)
        c = nseg // 2
        return y[c * 1250:(c + 1) * 1250], t[c * 1250:(c + 1) * 1250]
    a, ta = centre(5); b, tb = centre(9)
    # compare in absolute time: shift so both windows describe the same phase of the sine
    # centre windows start at multiples of 10 s = integer periods of 1.5 Hz, so phases coincide
    assert np.max(np.abs(a - b)) < 5e-3


def test_sampling_delay_equals_aa_group_delay_only():
    t = np.arange(9 * 1250) / 125.0
    x = np.sin(2 * np.pi * 1.0 * t)
    y = simulate_sampling(x, 50.0)
    c = slice(4 * 1250, 5 * 1250)
    lag = min(range(-4, 5), key=lambda L: np.mean((np.roll(y, -L)[c] - x[c]) ** 2))
    assert 0 <= lag <= 3                              # causal AA delay only (a few ms), no growing drift
    assert np.mean((np.roll(y, -lag)[c] - x[c]) ** 2) < 1e-2


def test_dc_offset_has_no_startup_transient():
    x = np.full(3000, 100.0)
    y = simulate_sampling(x, 50.0)
    assert np.max(np.abs(y - 100.0)) < 1.0            # incl. context edges (zero-padding gave 61)
    assert np.max(np.abs(y[200:-200] - 100.0)) < 0.1  # reconstruction-FIR ripple only


def test_aa_attenuation_is_modest_not_brickwall():
    """Documents the real behaviour: ~-5..-6 dB at fs_target/2 (not 'no aliasing')."""
    for fs in (25.0, 50.0):
        _, h = sosfreqz(anti_alias_sos(fs), worN=[fs / 2], fs=125.0)
        assert -7.0 < 20 * np.log10(abs(h[0])) < -4.0


def test_inband_signal_preserved():
    t = np.arange(9 * 1250) / 125.0
    x = np.sin(2 * np.pi * 2.0 * t)
    y = simulate_sampling(x, 50.0)[4 * 1250:5 * 1250]
    assert np.sqrt(np.mean(y ** 2)) > 0.69             # ~0.707 expected
