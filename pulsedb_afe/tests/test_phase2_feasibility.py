"""Phase-2 data-feasibility tool on SYNTHETIC PulseDB-style v7.3 files (no real data, no models)."""
import json
from pathlib import Path
import h5py, numpy as np, pandas as pd, pytest
from pulsedb_afe.processing.digital_filter import make_bandpass_sos
from pulsedb_afe.processing.pipeline import PipelineParams, build_context, reconstruct
from pulsedb_afe.processing.minmax import minmax
from pulsedb_afe.tools import phase2_data_feasibility as F

P = PipelineParams(); SOS = make_bandpass_sos(P.fs)
TT = np.arange(1250) / 125.0


class Mem:
    def __init__(self, raws, ts):
        self.raws, self.ts, self.n = raws, ts, len(raws); self.fields = {"PPG_Record", "T"}
    def get(self, i, f): return self.raws[i] if f == "PPG_Record" else self.ts[i]


def _refs_file(f, group, fields, n_shape):
    g = f.create_group(group); refs = f.require_group("#refs#")
    for name, arrs in fields.items():
        ds = g.create_dataset(name, (1, len(arrs)), dtype=h5py.ref_dtype)
        for i, a in enumerate(arrs):
            r = refs.create_dataset(f"{group}_{name}_{i}", data=np.asarray(a, float).reshape(-1, 1)); ds[0, i] = r.ref


def write_subject(path, n, break_at=None, nan_label=(), nan_ppg=(), seed=0, exclude=()):
    rng = np.random.default_rng(seed)
    raws = [50 + 5 * np.sin(2 * np.pi * 1.2 * (TT + 10 * k)) + rng.normal(0, .2, 1250) for k in range(n)]
    for k in nan_ppg:
        raws[k] = raws[k].copy(); raws[k][10] = np.nan
    ts = [10.0 * k + TT + (100.0 if (break_at is not None and k >= break_at) else 0.0) for k in range(n)]
    mem = Mem(raws, ts); ppgf = []
    for k in range(n):
        c = build_context(mem, k, P)
        y = reconstruct(c[0], c[1], SOS, P) if c is not None else None
        ppgf.append(y if y is not None else np.linspace(0, 1, 1250))
    sbp = [110.0 + k for k in range(n)]; dbp = [70.0 + k / 2 for k in range(n)]
    for k in nan_label:
        sbp[k] = np.nan
    with h5py.File(path, "w") as f:
        _refs_file(f, "Subj_Wins", {"PPG_Record": raws, "T": ts, "PPG_F": ppgf, "SegSBP": [[v] for v in sbp], "SegDBP": [[v] for v in dbp],
                                         "IncludeFlag": [[0.0 if k in exclude else 1.0] for k in range(n)]}, n)
    return sbp, dbp, ppgf


def write_info(path, rows):
    with h5py.File(path, "w") as f:
        g = f.create_group("Info"); refs = f.require_group("#refs#")
        nd = g.create_dataset("Subj_Name", (1, len(rows)), dtype=h5py.ref_dtype); idd = g.create_dataset("Subj_SegIDX", (1, len(rows)), dtype=h5py.ref_dtype)
        for i, (n, ix) in enumerate(rows):
            nd[0, i] = refs.create_dataset(f"n{i}", data=np.array([ord(c) for c in n], np.uint16).reshape(-1, 1)).ref
            idd[0, i] = refs.create_dataset(f"i{i}", data=np.array([[float(ix)]])).ref


def write_subset(path, names, sbp=None, dbp=None, ppg=None):
    N = len(names)
    with h5py.File(path, "w") as f:
        g = f.create_group("Subset"); refs = f.require_group("#refs#")
        ds = g.create_dataset("Subject", (1, N), dtype=h5py.ref_dtype)
        for i, n in enumerate(names):
            ds[0, i] = refs.create_dataset(f"s{i}", data=np.array([ord(c) for c in n], np.uint16).reshape(-1, 1)).ref
        g.create_dataset("SBP", data=np.asarray(sbp if sbp is not None else np.zeros(N), float).reshape(1, N))
        g.create_dataset("DBP", data=np.asarray(dbp if dbp is not None else np.zeros(N), float).reshape(1, N))
        sig = np.zeros((1250, 3, N))
        if ppg is not None:
            sig[:, 1, :] = np.asarray(ppg).T
        g.create_dataset("Signals", data=sig)


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "pulsedb"; (root / "Segment_Files/PulseDB_Vital").mkdir(parents=True); (root / "Supplementary_Info_Files").mkdir()
    seg = root / "Segment_Files/PulseDB_Vital"
    s1 = write_subject(seg / "p000900.mat", 30, break_at=15, nan_label=(20,), seed=1, exclude=(3, 4))
    s2 = write_subject(seg / "p000901.mat", 20, seed=2)
    info = [("p000900_1", 3), ("p000900_1", 6), ("p000900_1", 9), ("p000901_1", 4), ("p000901_1", 10), ("p000902_1", 2), ("p000902_1", 7)]
    write_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat", info)
    sbp, dbp, ppg = [], [], []
    for n, ix in info:
        if n == "p000900_1": src = s1
        elif n == "p000901_1": src = s2
        else: src = None
        if src: sbp.append(src[0][ix - 1]); dbp.append(src[1][ix - 1]); ppg.append(src[2][ix - 1])
        else: sbp.append(120.0); dbp.append(80.0); ppg.append(np.zeros(1250))
    write_subset(tmp_path / "aami_test.mat", [n for n, _ in info], sbp, dbp, ppg)
    write_subset(tmp_path / "aami_cal.mat", ["p000900_1"] * 4 + ["p000901_1"] * 3 + ["p000902_1"] * 5)
    write_subset(tmp_path / "train.mat", [f"p{i:06d}_1" for i in range(1, 30)] * 2)
    write_subset(tmp_path / "calfree.mat", [f"p{i:06d}_1" for i in range(100, 108)] * 3)
    return tmp_path, root


def args(tmp, root, out, *extra):
    return ["--pulsedb-root", str(root), "--aami-test-mat", str(tmp / "aami_test.mat"), "--aami-cal-mat", str(tmp / "aami_cal.mat"),
            "--train-mat", str(tmp / "train.mat"), "--calfree-mat", str(tmp / "calfree.mat"), "--out-dir", str(tmp / out), *extra]


def test_scan_subject_context_counts_gaps_and_nan_chain():
    n = 12
    raws = [50 + np.sin(TT + k) for k in range(n)]; raws[6] = raws[6].copy(); raws[6][3] = np.nan
    ts = [10.0 * k + TT for k in range(n)]
    class M(Mem):
        def __init__(s):
            super().__init__(raws, ts); s.fields = {"PPG_Record", "T", "SegSBP", "SegDBP"}
        def get(s, i, f):
            return np.array([100.0]) if f in ("SegSBP", "SegDBP") else super().get(i, f)
    s = F.scan_subject(M(), P)
    assert s["nl"].tolist() == [0, 1, 2, 3, 4, 4, 0, 4, 4, 4, 4, 4]       # window 6 invalid (NaN) -> 0; others as add_context
    assert s["nr"].tolist() == [4, 4, 4, 4, 4, 4, 0, 4, 3, 2, 1, 0]
    assert bool(s["valid"][6]) is False and s["context"].sum() == 9
    assert np.flatnonzero(s["context"] & s["chain_finite"]).tolist() == [1]  # every other chain contains the NaN window


def test_break_in_time_stops_the_chain():
    ts = [10.0 * k + TT + (100.0 if k >= 5 else 0.0) for k in range(10)]
    s = F.scan_subject(Mem([50 + np.sin(TT + k) for k in range(10)], ts) if False else _MemL(ts), P)
    assert s["nr"][4] == 0 and s["nl"][5] == 0 and not s["context"][4] and not s["context"][5] and s["context"][3] and s["context"][6]


class _MemL(Mem):
    def __init__(self, ts):
        super().__init__([50 + np.sin(TT + k) for k in range(len(ts))], ts); self.fields = {"PPG_Record", "T"}


def test_info_reader_roundtrip_and_validation(tmp_path):
    rows = [("p000900_1", 3), ("p000901_1", 10)]
    write_info(tmp_path / "i.mat", rows)
    assert F.read_info(tmp_path / "i.mat") == rows
    with h5py.File(tmp_path / "bad.mat", "w") as f:
        g = f.create_group("Info"); g.create_dataset("Subj_Name", data=np.zeros((1, 1)))      # no Subj_SegIDX
    with pytest.raises(ValueError, match="expected one group"):
        F.read_info(tmp_path / "bad.mat")


def test_incomplete_data_reports_blockers_and_counts(world):
    tmp, root = world
    # make p000901 a training person -> not independent; p000902 file is missing
    write_subset(tmp / "train.mat", [f"p{i:06d}_1" for i in range(1, 30)] * 2 + ["p000901_1"])
    rc = F.main(args(tmp, root, "out1"))
    out = tmp / "out1"
    assert rc == 2
    ov = pd.read_csv(out / "phase2_subject_overlap.csv").set_index("person_id")
    assert ov.loc["p000901", "in_training"] and not ov.loc["p000901", "independent"] and ov.loc["p000900", "independent"] and not ov.in_phase1_144.any()
    assert ov.loc["p000900", "n_rows_info"] == 3 and ov.loc["p000902", "n_rows_aami_cal_subset"] == 5
    el = pd.read_csv(out / "phase2_subject_eligibility.csv").set_index("person_id")
    assert el.loc["p000900", "n_raw_windows"] == 30 and el.loc["p000900", "B_context_label_eligible"] == 25      # 1..13 and 16..28, minus NaN label at 20
    assert el.loc["p000900", "n_include_flag"] == 28 and el.loc["p000900", "B_flagged_context_label_eligible"] == 23   # windows 3,4 not included by PulseDB
    assert el.loc["p000901", "B_flagged_context_label_eligible"] == 18 and el.loc["p000900", "B_flagged_queries_available"] == 21
    assert el.loc["p000900", "A_selected"] == 3 and el.loc["p000900", "A_context_label_eligible"] == 3 and el.loc["p000900", "A_recon_pass"] == 3
    assert el.loc["p000901", "B_context_label_eligible"] == 18 and el.loc["p000901", "A_context_label_eligible"] == 2
    assert not el.loc["p000902", "file_present"]
    assert el.loc["p000900", "B_queries_available"] == 23 and el.loc["p000901", "B_queries_available"] == 16
    miss = (out / "phase2_missing_files.txt").read_text()
    assert "p000902.mat" in miss and "VitalDB_AAMI_Cal_Info.mat" in miss and "OPTIONAL" in miss and "p000900.mat" not in miss
    assert (out / "phase2_download_filenames.txt").read_text().split() == ["p000902.mat"]
    s = json.loads((out / "phase2_feasibility.json").read_text())
    m = s["mapping_verification"]
    assert m["checked"] == 5 and m["sbp_equal"] == 5 and m["dbp_equal"] == 5 and m["ppg_equal"] == 5 and s["alignment"]["positional"]
    rep = (out / "phase2_data_feasibility_report.md").read_text()
    assert "NOT FEASIBLE YET" in rep and "not independent" in rep.lower() and "No model inference" in rep.replace("No model inference,", "No model inference") or "NOT FEASIBLE" in rep
    assert "A selected (666)" in rep and "B all PulseDB-included windows" in rep and "C AAMI_Cal" not in rep


def test_complete_independent_data_is_feasible_and_cohorts_stay_separate(world):
    tmp, root = world
    write_subject(root / "Segment_Files/PulseDB_Vital/p000902.mat", 12, seed=3)
    # p000902 rows in Subset must then match its labels: rebuild test subset
    info = F.read_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat")
    cal_rows = [("p000900_1", 2), ("p000900_1", 12), ("p000901_1", 5)]
    write_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Cal_Info.mat", cal_rows)
    sub = {}
    for n in ("p000900", "p000901", "p000902"):
        with F.SubjectMat(root / f"Segment_Files/PulseDB_Vital/{n}.mat") as m:
            sub[n] = ([float(m.get(k, "SegSBP")[0]) for k in range(m.n)], [float(m.get(k, "SegDBP")[0]) for k in range(m.n)], [m.get(k, "PPG_F") for k in range(m.n)])
    write_subset(tmp / "aami_test.mat", [n for n, _ in info], [sub[n[:7]][0][i - 1] for n, i in info], [sub[n[:7]][1][i - 1] for n, i in info],
                 [sub[n[:7]][2][i - 1] for n, i in info])
    rc = F.main(args(tmp, root, "out2", "--recon", "all"))
    assert rc == 0
    out = tmp / "out2"
    s = json.loads((out / "phase2_feasibility.json").read_text()); assert s["blockers"] == [] and s["n_independent"] == 3
    assert s["mapping_verification"]["checked"] == 7 and s["mapping_verification"]["ppg_equal"] == 7
    el = pd.read_csv(out / "phase2_subject_eligibility.csv").set_index("person_id")
    assert el.loc["p000900", "B_recon_pass"] == el.loc["p000900", "B_recon_verified"] == 23              # stored PPG_F built by the same chain
    assert el.loc["p000900", "C_selected"] == 3 - 1 and el.loc["p000900", "C_context_label_eligible"] == 2   # window 1 (idx 2) and 11 (idx 12): both eligible
    assert el.loc["p000901", "C_context_label_eligible"] == 1
    rep = (out / "phase2_data_feasibility_report.md").read_text()
    assert "No blocker found" in rep.split("## 2")[0] and "NOT FEASIBLE" not in rep and "C AAMI_Cal-selected" in rep
    # report never merges cohorts: A total 7 selected, B total = sum of all eligible windows
    assert int(el.A_context_label_eligible.sum()) < int(el.B_flagged_context_label_eligible.sum()) <= int(el.B_context_label_eligible.sum())
    assert F.main(args(tmp, root, "out2")) == 3                                                           # no overwrite


def test_missing_info_file_is_a_blocker_and_no_waveform_matching(world):
    tmp, root = world
    (root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat").unlink()
    rc = F.main(args(tmp, root, "out3"))
    s = json.loads((tmp / "out3" / "phase2_feasibility.json").read_text())
    assert rc == 2 and any("Info file not available" in b for b in s["blockers"]) and s["mapping_verification"]["checked"] == 0
    assert "VitalDB_AAMI_Test_Info.mat | REQUIRED" in (tmp / "out3" / "phase2_missing_files.txt").read_text()
    assert "waveform matching is deliberately NOT implemented" in (tmp / "out3" / "phase2_data_feasibility_report.md").read_text().replace("(Waveform", "(waveform")


def test_misaligned_info_and_subset_is_a_blocker(world):
    tmp, root = world
    names = ["p000901_1", "p000901_1", "p000900_1", "p000900_1", "p000900_1", "p000902_1", "p000902_1"]      # Subset not sorted, not Info order
    write_subset(tmp / "aami_test.mat", names)
    F.main(args(tmp, root, "out4"))
    s = json.loads((tmp / "out4" / "phase2_feasibility.json").read_text())
    assert s["alignment"]["usable"] is False and any("cannot be aligned" in b for b in s["blockers"])


def test_reversed_within_person_order_is_caught_by_the_mapping_check(world):
    tmp, root = world
    info = F.read_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat")
    write_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat", info[::-1])
    F.main(args(tmp, root, "out4b"))
    s = json.loads((tmp / "out4b" / "phase2_feasibility.json").read_text())
    m = s["mapping_verification"]
    assert s["alignment"]["usable"] is True and not s["alignment"]["positional"] and m["checked"] == 5 and m["sbp_equal"] < m["checked"]
    assert any("mapping NOT validated" in b for b in s["blockers"])


def test_wrong_mapping_is_detected_by_label_check(world):
    tmp, root = world
    info = F.read_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat")
    info[0] = (info[0][0], info[0][1] + 1)                                # off-by-one index in the Info file
    write_info(root / "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat", info)
    F.main(args(tmp, root, "out5"))
    m = json.loads((tmp / "out5" / "phase2_feasibility.json").read_text())["mapping_verification"]
    assert m["checked"] == 5 and m["sbp_equal"] == 4 and m["ppg_equal"] == 4 and m["ppg_corr_min"] < 0.99999
    assert any("mapping NOT validated" in b for b in json.loads((tmp / "out5" / "phase2_feasibility.json").read_text())["blockers"])


def test_search_dir_finds_files_elsewhere(world, tmp_path_factory):
    tmp, root = world
    other = tmp_path_factory.mktemp("elsewhere") / "deep" / "er"; other.mkdir(parents=True)
    write_subject(other / "p000902.mat", 12, seed=3)
    F.main(args(tmp, root, "out6", "--search-dir", str(other.parent.parent)))
    el = pd.read_csv(tmp / "out6" / "phase2_subject_eligibility.csv").set_index("person_id")
    assert el.loc["p000902", "file_present"] and el.loc["p000902", "n_raw_windows"] == 12
