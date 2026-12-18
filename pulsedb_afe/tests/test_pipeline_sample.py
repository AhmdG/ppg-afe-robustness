"""Real-data check of the torch-free pipeline on ONE subject file.
Set PULSEDB_SAMPLE_MAT=/path/to/p999968.mat (or place it in $PULSEDB_DIR/PulseDB_Vital_selected)."""
import os
from pathlib import Path
import numpy as np
import pytest
from pulsedb_afe.afe.virtual_afe import AFEConfig, VirtualAFE
from pulsedb_afe.data.subject_mat import SubjectMat
from pulsedb_afe.processing.digital_filter import make_bandpass_sos
from pulsedb_afe.processing.minmax import minmax
from pulsedb_afe.processing.pipeline import PipelineParams, build_context, reconstruct

_p = os.environ.get("PULSEDB_SAMPLE_MAT")
SAMPLE = Path(_p) if _p else None
pytestmark = pytest.mark.skipif(SAMPLE is None or not SAMPLE.is_file(), reason="sample .mat not provided")
P = PipelineParams()


def _eligible(mat, limit=None):
    out = []
    for i in range(mat.n):
        b = build_context(mat, i, P)
        if b is not None:
            out.append((i, b))
        if limit and len(out) >= limit:
            break
    return out


def test_ports_reproduce_stored_fields():
    sos = make_bandpass_sos(P.fs)
    with SubjectMat(SAMPLE) as mat:
        el = _eligible(mat)
        assert len(el) > 0
        for i, (ctx, sl, nl, nr) in el:
            assert nl >= 1 and nr >= 1 and len(ctx) == (nl + nr + 1) * 1250
            assert np.array_equal(ctx[sl], mat.get(i, "PPG_Record"))
            gt = mat.get(i, "PPG_F")
            assert np.sqrt(np.mean((reconstruct(ctx, sl, sos, P) - gt) ** 2)) < 1e-3
        # stored bridge PPG_Record_F -> minmax -> PPG_F (all segments, eligible or not)
        for i in range(mat.n):
            b = minmax(mat.get(i, "PPG_Record_F"))
            if b is not None:
                assert np.sqrt(np.mean((b - mat.get(i, "PPG_F")) ** 2)) < 1e-15


def test_identity_afe_reproduces_reference_input_bit_for_bit():
    sos = make_bandpass_sos(P.fs); afe = VirtualAFE(AFEConfig())
    with SubjectMat(SAMPLE) as mat:
        for i, (ctx, sl, _, _) in _eligible(mat, 25):
            assert np.array_equal(reconstruct(ctx, sl, sos, P), reconstruct(ctx, sl, sos, P, afe=afe))


def test_cache_is_read_only():
    with SubjectMat(SAMPLE) as mat:
        a = mat.get(0, "PPG_Record")
        with pytest.raises(ValueError):
            a[0] = 0.0


def test_degraded_inputs_stay_valid_and_are_degraded():
    sos = make_bandpass_sos(P.fs)
    with SubjectMat(SAMPLE) as mat:
        el = _eligible(mat, 5)
        raws = [c[sl] for _, (c, sl, _, _) in el]
        lo = min(r.min() for r in raws); hi = max(r.max() for r in raws)
        cfgs = [AFEConfig(analog_lp_hz=4.0), AFEConfig(fs_target=25.0),
                AFEConfig(quantization_bits=6, quantization_v_fs=(hi - lo) * 1.1, quantization_offset=(hi + lo) / 2)]
        for cfg in cfgs:
            afe = VirtualAFE(cfg)
            for i, (ctx, sl, _, _) in el:
                ref = reconstruct(ctx, sl, sos, P)
                out = reconstruct(ctx, sl, sos, P, afe=afe)
                assert out is not None and out.shape == (1250,) and np.isfinite(out).all()
                assert 0 < np.sqrt(np.mean((out - ref) ** 2)) < 0.5


def test_noise_realizations_differ_per_segment():
    sos = make_bandpass_sos(P.fs); afe = VirtualAFE(AFEConfig(noise_sigma=1.0))
    with SubjectMat(SAMPLE) as mat:
        (i0, (c0, s0, _, _)), (i1, (c1, s1, _, _)) = _eligible(mat, 2)
        n0 = afe.process_context(c0, s0, seed_key=(68, i0))[s0] - c0[s0]
        n1 = afe.process_context(c1, s1, seed_key=(68, i1))[s1] - c1[s1]
        assert not np.allclose(n0, n1)
