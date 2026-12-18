"""process_subject on a SYNTHETIC subject (no .mat, no torch): S6 floor, seed modes, reference sink, determinism."""
import copy, zlib
from pathlib import Path
import numpy as np, pandas as pd, pytest, yaml
from pulsedb_afe.experiments.design import build_conditions
from pulsedb_afe.experiments.sweep import COLS, REF_COLS, process_subject, subject_id
from pulsedb_afe.processing.digital_filter import make_bandpass_sos
from pulsedb_afe.processing.pipeline import PipelineParams

STUDY = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "study.yaml"))
STUDY["calibration"]["max_query_segments_per_subject"] = 6
P = PipelineParams(); SOS = make_bandpass_sos(P.fs)
PRED = {"SBP": lambda a: 100 + 80 * a.mean(1) + 40 * a.std(1), "DBP": lambda a: 60 + 40 * a.mean(1)}


class FakeMat:
    """Contiguous 10-s segments: T[0] of segment k+1 = T[-1] of k + 1/fs, so add_context chains them."""
    def __init__(self, n, seed=0):
        rng = np.random.default_rng(seed); self.n = n; self.fields = {"PPG_Record", "T"}
        t = np.arange(1250) / 125.0
        self.x = [50 + 5 * np.sin(2 * np.pi * 1.2 * (t + 10 * k)) + 0.5 * np.sin(2 * np.pi * 0.1 * (t + 10 * k)) + rng.normal(0, .2, 1250) for k in range(n)]
        self.t = [10.0 * k + t for k in range(n)]
    def get(self, i, f): return self.x[i] if f == "PPG_Record" else self.t[i]


def items(n): return [{"idx": i, "SBP_true": 110.0 + 5 * np.sin(i), "DBP_true": 70.0 + 3 * np.cos(i)} for i in range(1, n + 1)]      # idx 0 and n+1 have no neighbour on one side -> not eligible


def names():
    lo = hi = None
    for i in range(10000):
        n = f"s{i:05d}"; c = zlib.crc32(n.encode())
        if c < 2**31 and lo is None: lo = n
        if c >= 2**31 and hi is None: hi = n
        if lo and hi: return lo, hi


CONDS = build_conditions(STUDY, ("snr_db", "bits"))


def run(name, study, n=14):
    sink = []
    rows, st = process_subject(FakeMat(n + 2), name, items(n), CONDS, PRED, P, SOS, study, ref_sink=sink)
    return pd.DataFrame(rows, columns=COLS), st, sink


def test_runs_deterministically_and_has_expected_rows():
    lo, _ = names()
    a, st, sink = run(lo, STUDY); b, _, _ = run(lo, STUDY)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == (1 + 1 + 6) * sum(c.n_reps for c in CONDS) and (a.role == "cal").sum() == sum(c.n_reps for c in CONDS)
    assert a.SBP_hat.notna().all()


def test_reference_sink_row():
    lo, _ = names()
    _, _, sink = run(lo, STUDY)
    assert len(sink) == 1 and list(sink[0]) == REF_COLS and sink[0]["subject"] == lo and sink[0]["n_windows"] == 14
    assert sink[0]["ac_rms_broadband"] > 0 and sink[0]["ac_rms_inband"] > 0


def test_seed_mode_changes_noise_only_for_crc_above_2_31():
    lo, hi = names()
    legacy, spec = copy.deepcopy(STUDY), copy.deepcopy(STUDY)
    legacy["afe"]["seed_mode"], spec["afe"]["seed_mode"] = "legacy_masked", "spec_literal"
    for name, same in ((lo, True), (hi, False)):
        a, _, _ = run(name, legacy); b, _, _ = run(name, spec)
        snr = lambda d: d[d.param == "snr_db"].SBP_hat.to_numpy()
        nonnoise = lambda d: d[d.param != "snr_db"].SBP_hat.to_numpy()
        assert np.array_equal(nonnoise(a), nonnoise(b))                     # deterministic stages untouched
        assert np.array_equal(snr(a), snr(b)) is same, name
    assert subject_id(hi, "spec_literal") != subject_id(hi) == zlib.crc32(hi.encode()) & 0x7FFFFFFF   # default = legacy


def test_default_without_seed_mode_key_equals_legacy():
    lo, hi = names()
    old = copy.deepcopy(STUDY); old["afe"].pop("seed_mode")
    for name in (lo, hi):
        a, _, _ = run(name, old); b, _, _ = run(name, STUDY)
        pd.testing.assert_frame_equal(a, b)


def test_s6_floor_drops_small_subjects_only():
    lo, _ = names()
    s6 = copy.deepcopy(STUDY); s6["eligibility"] = {"min_eligible_segments_per_subject": 10}
    rows, st, _ = run(lo, s6, n=9)
    assert rows.empty and st["subject_below_min_eligible"] == 1
    rows, st, _ = run(lo, s6, n=14)
    assert len(rows) and "subject_below_min_eligible" not in st
    rows, st, _ = run(lo, STUDY, n=9)                                        # floor 0 = Phase-1 behaviour
    assert len(rows) and "subject_below_min_eligible" not in st


def test_s3_first_vs_even_changes_queries_not_clean_calibration():
    lo, _ = names()
    s3 = copy.deepcopy(STUDY); s3["calibration"]["query_selection"] = "first"
    a, _, _ = run(lo, STUDY, n=30); b, _, _ = run(lo, s3, n=30)
    q = lambda d: set(d[(d.cid == "clean") & (d.role == "query")].segment_index)
    assert q(a) != q(b) and len(q(a)) == len(q(b)) == 6
    assert set(a[a.role == "cal"].segment_index) == set(b[b.role == "cal"].segment_index)


def test_s4_second_order_changes_only_filter_conditions():
    lo, _ = names()
    s4 = copy.deepcopy(STUDY); s4["afe"]["filter_order"] = 2
    conds = build_conditions(STUDY, ("lpf_hz", "snr_db"))
    ra, _ = process_subject(FakeMat(16), lo, items(14), conds, PRED, P, SOS, STUDY)
    rb, _ = process_subject(FakeMat(16), lo, items(14), conds, PRED, P, SOS, s4)
    a, b = pd.DataFrame(ra, columns=COLS), pd.DataFrame(rb, columns=COLS)
    same = lambda p: np.array_equal(a[a.param == p].SBP_hat, b[b.param == p].SBP_hat)
    assert same("clean") and same("snr_db") and not same("lpf_hz")
