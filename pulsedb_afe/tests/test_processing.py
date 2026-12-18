import numpy as np
from scipy.signal import cheby2, sosfiltfilt
from pulsedb_afe.processing.minmax import minmax
from pulsedb_afe.processing.digital_filter import make_bandpass_sos, apply_with_context


def test_minmax_basic_and_degenerate():
    assert np.allclose(minmax([1, 2, 3]), [0, 0.5, 1])
    assert minmax([5, 5, 5]) is None
    assert minmax([1, np.nan, 3]) is None
    assert minmax([1, np.inf, 3]) is None
    assert minmax([0.0, 1e-13]) is None
    assert minmax([0.0, 1e-13], eps=1e-15) is not None


def test_bandpass_matches_frozen_contract():
    ref = cheby2(4, 20, [0.5, 8], btype="bandpass", fs=125, output="sos")
    assert np.array_equal(make_bandpass_sos(125.0), ref)


def test_apply_with_context_equals_filter_then_slice():
    x = np.random.default_rng(0).normal(size=9 * 1250); sl = slice(4 * 1250, 5 * 1250)
    sos = make_bandpass_sos(125.0)
    assert np.array_equal(apply_with_context(sos, x, sl), sosfiltfilt(sos, x)[sl])


def test_context_matters_state_continuity():
    x = np.random.default_rng(0).normal(size=9 * 1250) + 40; sl = slice(4 * 1250, 5 * 1250)
    sos = make_bandpass_sos(125.0)
    alone = sosfiltfilt(sos, x[sl])
    assert np.max(np.abs(alone - apply_with_context(sos, x, sl))) > 1e-3
