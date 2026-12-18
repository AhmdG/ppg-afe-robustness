import numpy as np
import pytest
from pulsedb_afe.afe.virtual_afe import AFEConfig, VirtualAFE


def _ctx(n=9 * 1250, seed=0):
    return 40 + np.random.default_rng(seed).normal(size=n)


SL = slice(4 * 1250, 5 * 1250)


def test_identity_afe_is_bit_identical():
    ctx = _ctx()
    afe = VirtualAFE(AFEConfig())
    assert afe.is_identity
    assert np.array_equal(afe(ctx, SL), ctx[SL])
    assert np.array_equal(afe.process_context(ctx, SL), ctx)


def test_process_context_returns_full_length_and_copy():
    ctx = _ctx(); out = VirtualAFE(AFEConfig()).process_context(ctx, SL)
    out[0] = -1
    assert ctx[0] != -1 and out.shape == ctx.shape


@pytest.mark.parametrize("kw", [dict(analog_lp_hz=6.0), dict(analog_hp_hz=0.5), dict(noise_sigma=0.1),
                                dict(fs_target=50.0), dict(quantization_bits=8, quantization_v_fs=1.0),
                                dict(clip_v_min=-1.0, clip_v_max=1.0)])
def test_identity_flag_false_when_any_stage_enabled(kw):
    assert not VirtualAFE(AFEConfig(**kw)).is_identity


@pytest.mark.parametrize("kw", [dict(quantization_bits=8), dict(quantization_v_fs=1.0), dict(clip_v_min=0.0),
                                dict(clip_v_min=1.0, clip_v_max=0.0), dict(fs_target=250.0), dict(fs_target=0.0),
                                dict(noise_sigma=-1.0), dict(analog_lp_hz=100.0), dict(analog_order=0),
                                dict(clip_position="x"), dict(quantization_bits=0, quantization_v_fs=1.0)])
def test_invalid_configs_raise(kw):
    with pytest.raises(ValueError):
        VirtualAFE(AFEConfig(**kw))


def test_fs_target_equal_nominal_is_identity():
    assert VirtualAFE(AFEConfig(fs_target=125.0)).is_identity


def test_stage_order_noise_before_quantization_and_clip_last():
    ctx = np.zeros(3 * 1250); sl = slice(1250, 2 * 1250)
    cfg = AFEConfig(noise_sigma=0.5, quantization_bits=4, quantization_v_fs=2.0,
                    clip_v_min=-0.3, clip_v_max=0.3)
    y = VirtualAFE(cfg).process_context(ctx, sl, seed_key=(1, 1))
    assert y.max() <= 0.3 + 1e-12 and y.min() >= -0.3 - 1e-12
    assert np.unique(y).size > 1          # noise reached the output through the ADC


def test_pre_adc_clip_happens_before_quantization():
    ctx = np.full(3 * 1250, 5.0); sl = slice(1250, 2 * 1250)
    cfg = AFEConfig(quantization_bits=8, quantization_v_fs=20.0, clip_v_min=-1.0, clip_v_max=1.0, clip_position="pre_adc")
    y = VirtualAFE(cfg).process_context(ctx, sl)
    step = 20.0 / 256
    assert np.allclose(y, np.round(1.0 / step) * step)      # clipped to 1.0, THEN quantized


def test_noise_requires_explicit_stream():
    with pytest.raises(ValueError):
        VirtualAFE(AFEConfig(noise_sigma=0.1)).process_context(_ctx(), SL)


def test_noise_differs_between_segments_and_is_reproducible():
    afe = VirtualAFE(AFEConfig(noise_sigma=1.0, noise_seed=7))
    a, b = _ctx(seed=1), _ctx(seed=2)
    na = afe(a, SL, seed_key=(5, 10)) - a[SL]
    nb = afe(b, SL, seed_key=(5, 11)) - b[SL]
    assert not np.allclose(na, nb)
    assert np.array_equal(na, afe(a, SL, seed_key=(5, 10)) - a[SL])
    nc = VirtualAFE(AFEConfig(noise_sigma=1.0, noise_seed=8))(a, SL, seed_key=(5, 10)) - a[SL]
    assert not np.allclose(na, nc)                           # new realization -> new noise


def test_centre_noise_independent_of_context_length():
    afe = VirtualAFE(AFEConfig(noise_sigma=1.0))
    x9 = np.zeros(9 * 1250); x3 = np.zeros(3 * 1250)
    n9 = afe(x9, slice(4 * 1250, 5 * 1250), seed_key=(1, 2))
    n3 = afe(x3, slice(1250, 2 * 1250), seed_key=(1, 2))
    assert np.array_equal(n9, n3)


def test_analog_end_to_end_lowpass():
    t = np.arange(9 * 1250) / 125.0
    ctx = np.sin(2 * np.pi * 30 * t) + np.sin(2 * np.pi * 1 * t)
    y = VirtualAFE(AFEConfig(analog_lp_hz=6.0))(ctx, SL)
    assert y.shape == (1250,)
    spec = np.abs(np.fft.rfft(y)); f = np.fft.rfftfreq(1250, 1 / 125.0)
    assert f[spec.argmax()] < 6.0
