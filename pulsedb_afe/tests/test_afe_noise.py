import numpy as np
from pulsedb_afe.afe.noise import (add_white_gaussian, add_white_gaussian_ctx, window_ac_rms, reference_ac_rms,
                                   set_sigma_from_snr, segment_rng, inband_snr_gain_db)
from pulsedb_afe.processing.digital_filter import make_bandpass_sos


def test_sigma_from_snr():
    assert np.isclose(set_sigma_from_snr(1.0, 20.0), 0.1)


def test_measured_snr_matches_requested():
    t = np.arange(1250) / 125.0
    x = 3 + np.sin(2 * np.pi * 1.2 * t)
    sigma = set_sigma_from_snr(window_ac_rms(x), 20.0)
    noise = add_white_gaussian(x, sigma, np.random.default_rng(0)) - x
    snr = 20 * np.log10(window_ac_rms(x) / np.sqrt(np.mean(noise ** 2)))
    assert abs(snr - 20.0) < 0.5


def test_zero_sigma_is_exact_and_seeded():
    x = np.random.default_rng(1).normal(size=100)
    assert np.array_equal(add_white_gaussian(x, 0.0, np.random.default_rng(0)), x)
    a = add_white_gaussian(x, 1.0, np.random.default_rng(3)); b = add_white_gaussian(x, 1.0, np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_segment_rng_independent_and_reproducible():
    assert segment_rng(0, 1, 2).normal() == segment_rng(0, 1, 2).normal()
    assert segment_rng(0, 1, 2).normal() != segment_rng(0, 1, 3).normal()
    assert segment_rng(0, 1, 2).normal() != segment_rng(1, 1, 2).normal()


def test_ctx_noise_is_zero_mean_with_requested_sigma():
    n = add_white_gaussian_ctx(np.zeros(9 * 1250), slice(4 * 1250, 5 * 1250), 2.0, np.random.default_rng(0))
    assert abs(n.mean()) < 0.05 and abs(n.std() - 2.0) < 0.05


def test_reference_rms_aggregate_and_band():
    t = np.arange(1250) / 125.0
    w = 50 + np.sin(2 * np.pi * 1.0 * t) + 20 * np.sin(2 * np.pi * 0.05 * t)   # strong drift
    broad = reference_ac_rms([w]); band = reference_ac_rms([w], sos=make_bandpass_sos(125.0))
    assert band < broad                      # drift excluded from the pulsatile reference
    assert reference_ac_rms([]) == 0.0


def test_inband_gain_about_9db():
    assert 9.0 < inband_snr_gain_db() < 9.5
