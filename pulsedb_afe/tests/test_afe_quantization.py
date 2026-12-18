import numpy as np
import pytest
from pulsedb_afe.afe.quantization import quantize, choose_v_fs, choose_range


def test_exactly_2_pow_n_levels():
    for n in (1, 3, 8):
        q = quantize(np.linspace(-10, 10, 200001), n, 1.0)
        assert len(np.unique(q)) == 2 ** n


def test_step_and_rounding():
    step = 1.0 / 2 ** 4
    assert np.isclose(quantize(np.array([step * 2.4]), 4, 1.0)[0], 2 * step)


def test_saturation_range_is_asymmetric_like_real_adc():
    v = 1.0; n = 8; step = v / 2 ** n
    q = quantize(np.array([2 * v, -2 * v]), n, v)
    assert np.isclose(q[0], v / 2 - step) and np.isclose(q[1], -v / 2)


def test_offset_moves_midscale():
    q = quantize(np.array([40.0, 100.0, -100.0]), 8, 10.0, v_offset=40.0)
    assert q[0] == 40.0 and np.isclose(q[1], 45 - 10 / 256) and np.isclose(q[2], 35.0)


def test_choose_v_fs_utilization_semantics():
    clean = [np.array([-1.0, 1.0])]
    for u in (0.5, 0.8, 1.0):
        v = choose_v_fs(clean, u, headroom=1.0)
        assert np.isclose(1.0 / (v / 2), u)                  # peak / (V_FS/2) == utilization
    # u = 1: peak sits at the +edge (one LSB clipping), nothing is lost to a 2x error
    v = choose_v_fs(clean, 1.0); q = quantize(np.array([0.9]), 12, v)
    assert abs(q[0] - 0.9) < v / 2 ** 12


def test_choose_range_covers_offset_signal():
    clean = [np.array([20.0, 67.0]), np.array([30.0, 50.0])]
    v, off = choose_range(clean, 1.0, 1.0)
    assert np.isclose(v, 47.0) and np.isclose(off, 43.5)
    v2, _ = choose_range(clean, 0.5, 1.25)
    assert np.isclose(v2, 47.0 * 1.25 / 0.5)


def test_invalid_args():
    with pytest.raises(ValueError): choose_v_fs([np.ones(2)], 0.0)
    with pytest.raises(ValueError): choose_v_fs([np.ones(2)], 0.5, headroom=0.9)
    with pytest.raises(ValueError): choose_range([np.ones(2)], 0.5)
    with pytest.raises(ValueError): quantize(np.ones(2), 0, 1.0)
