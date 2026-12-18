import numpy as np
import pytest
from pulsedb_afe.afe.reference import SubjectReference
from pulsedb_afe.afe.virtual_afe import AFEConfig, VirtualAFE


def _wins(seed=0, n=6):
    rng = np.random.default_rng(seed)
    t = np.arange(1250) / 125.0
    return [40 + 5 * np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 0.2, 1250) for _ in range(n)]


def test_reference_values_and_validation():
    ref = SubjectReference.from_windows(_wins())
    assert 39 < ref.mean_level < 41 and 3 < ref.ac_rms < 4 and 4.5 < ref.ac_peak < 6
    assert ref.q_lo < ref.mean_level < ref.q_hi
    with pytest.raises(ValueError): SubjectReference.from_windows([])
    with pytest.raises(ValueError): SubjectReference.from_windows([np.ones(100)])
    with pytest.raises(ValueError): SubjectReference.from_windows([np.array([1.0, np.nan, 3.0])])


def test_noise_sigma_modes():
    w = _wins(); ref = SubjectReference.from_windows(w)
    assert np.isclose(ref.noise_sigma(20.0), ref.ac_rms / 10)
    seg = ref.noise_sigma(20.0, "segment", w[0]); assert 0.3 < seg < 0.4
    with pytest.raises(ValueError): ref.noise_sigma(20.0, "segment")
    with pytest.raises(ValueError): ref.noise_sigma(20.0, "bogus")


def test_clip_limits_and_clipped_fraction_grow_as_level_drops():
    w = _wins(); ref = SubjectReference.from_windows(w)
    fr = []
    for lv in (1.0, 0.8, 0.6):
        lo, hi = ref.clip_limits(lv)
        assert np.isclose(lo + hi, 2 * ref.mean_level)
        x = np.concatenate(w); fr.append(np.mean((x < lo) | (x > hi)))
    assert fr[0] < 0.01 and fr[0] < fr[1] < fr[2]


def test_quant_range_covers_clean_signal_and_levels_scale_with_bits():
    w = _wins(); ref = SubjectReference.from_windows(w)
    v_fs, off = ref.quant_range()
    afe = lambda b: VirtualAFE(AFEConfig(quantization_bits=b, quantization_v_fs=v_fs, quantization_offset=off))
    ctx = np.concatenate(w); sl = slice(0, 1250)
    e8 = np.abs(afe(8)(ctx, sl) - ctx[sl]).max(); e4 = np.abs(afe(4)(ctx, sl) - ctx[sl]).max()
    assert e4 > e8 and e8 < v_fs / 2 ** 8 * 1.01 + 1.0   # 1.0: percentile-saturated extremes
