"""p2_reporting on synthetic data only: the synthetic execution chain of test_p2_execute (N_target = 3), and synthetic
PulseDB subset files (Subset/Subject cell arrays) for the lineage gate."""
import json, os

import numpy as np

import test_p2_execute as TE
import p2_reporting as RP
import p2_execute as E
import p2_analyze as AN

T = TE.T


def write_subset(path, names):
    import h5py
    with h5py.File(path, "x") as f:
        g = f.create_group("Subset")
        refs = f.create_group("#refs#")
        ds = g.create_dataset("Subject", shape=(len(names), 1), dtype=h5py.ref_dtype)
        for i, n in enumerate(names):
            d = refs.create_dataset(f"s{i}", data=np.array([[ord(c)] for c in n], dtype=np.uint16))
            ds[i, 0] = d.ref


def chain(tmp_path, monkeypatch):
    w = TE.world(tmp_path, monkeypatch)
    assert E.main(TE.eargv("run", w), predictor_factory=TE.fake_factory) == 0
    r = TE.folders(w, "p2_exec_run_")[-1]
    assert E.main(["assemble", "--p2screen-dir", os.path.join(TE.I2, "p2screen"), "--last-run", r, "--cohort-record", w["cohort"],
                   "--completion-record", w["completion"], "--out-root", w["exec_out"]]) == 0
    asm = TE.folders(w, "p2_exec_assembled_")[-1]
    assert AN.main(["--assembled", asm, "--protocol", w["protocol"], "--pkg-root", T.PKG, "--p2screen-dir", os.path.join(TE.I2, "p2screen"),
                    "--out-root", w["exec_out"]]) == 0
    an = TE.folders(w, "p2_analysis_")[-1]
    monkeypatch.setitem(RP.EXPECTED, "assembled_manifest_sha256", T.sha(os.path.join(asm, "run_manifest.json")))
    monkeypatch.setitem(RP.EXPECTED, "analysis_manifest_sha256", T.sha(os.path.join(an, "run_manifest.json")))
    monkeypatch.setitem(RP.EXPECTED, "selected_cohort_sha256", T.sha(os.path.join(w["cohort"], "selected_cohort.txt")))
    monkeypatch.setattr(RP, "N_COHORT", 3)
    return w, asm, an


def test_inband_reading_and_lineage(tmp_path, monkeypatch, capsys):
    w, asm, an = chain(tmp_path, monkeypatch)
    spy = T.Spy(monkeypatch)
    rc = RP.main(["inband-reading", "--assembled", asm, "--analysis", an, "--pkg-root", T.PKG, "--p2screen-dir",
                  os.path.join(TE.I2, "p2screen"), "--out-root", w["exec_out"]])
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo(); TE._repatch(w, monkeypatch)
    monkeypatch.setattr(RP, "N_COHORT", 3)
    monkeypatch.setitem(RP.EXPECTED, "selected_cohort_sha256", T.sha(os.path.join(w["cohort"], "selected_cohort.txt")))
    assert rc == 0 and touched == set()
    out = TE.folders(w, "p2_reporting_inband_reading_")[-1]
    import pandas as pd
    snr = pd.read_csv(os.path.join(out, "inband_snr.csv"))
    assert list(snr.level) == [40, 30, 25, 20, 15, 10, 5] and (snr.n_subjects == 3).all()
    assert (snr.inband_snr_db_median > snr.level).all()                 # in-band SNR above SNR_added (~9 dB band gain)
    hf = pd.read_csv(os.path.join(out, "reading_flags_hypothesis_cells.csv"))
    assert len(hf) == 12 and set(hf.reading_rule) <= {"review", "no_flag"}
    e0 = json.load(open(os.path.join(out, "e0_gate.json")))
    assert set(e0) >= {"SBP", "DBP"} and "improvement_over_constant_pct" in e0["SBP"]
    assert T.S.verify(out) == 0
    # lineage: disjoint subsets -> pass; a cohort person (with a record suffix) in Train -> fail
    cohort = open(os.path.join(w["cohort"], "selected_cohort.txt")).read().split()
    sd = tmp_path / "subsets_ok"; sd.mkdir()
    write_subset(str(sd / "VitalDB_Train_Subset.mat"), ["p100001_1", "p100002_1", "p100002_1"])
    write_subset(str(sd / "VitalDB_CalFree_Test_Subset.mat"), ["p200001_1"])
    write_subset(str(sd / "VitalDB_AAMI_Test_Subset.mat"), ["p300001_1"])
    monkeypatch.setattr(RP, "SUBSET_PINS", {})
    args = ["lineage", "--cohort-record", w["cohort"], "--pkg-root", T.PKG, "--p2screen-dir", os.path.join(TE.I2, "p2screen"),
            "--out-root", w["exec_out"]]
    capsys.readouterr()
    assert RP.main(args + ["--subset-dir", str(sd)]) == 0
    console = capsys.readouterr().out
    assert not any(c in console for c in cohort)                        # no identifiers on the console
    lo = TE.folders(w, "p2_reporting_lineage_")[-1]
    lj = json.load(open(os.path.join(lo, "lineage.json")))
    assert lj["G0"]["G0_item1_pass"] and lj["G0"]["G0_item2_pass"] and lj["all_subsets_disjoint"]
    assert lj["G0"]["relation_to_CalFree_test_subset"] == "other" and T.S.verify(lo) == 0
    sd2 = tmp_path / "subsets_hit"; sd2.mkdir()
    write_subset(str(sd2 / "VitalDB_Train_Subset.mat"), ["p100001_1", cohort[1].upper() + "_2"])
    write_subset(str(sd2 / "VitalDB_CalFree_Test_Subset.mat"), ["p200001_1"])
    assert RP.main(args + ["--subset-dir", str(sd2)]) == 2
    lj = json.load(open(os.path.join(TE.folders(w, "p2_reporting_lineage_")[-1], "lineage.json")))
    assert not lj["G0"]["G0_item1_pass"] and lj["subsets"]["VitalDB_Train_Subset.mat"]["cohort_persons_in_subset"] == 1
    # a pinned anchor hash that does not match is refused
    monkeypatch.setattr(RP, "SUBSET_PINS", {"VitalDB_Train_Subset.mat": "0" * 64})
    assert RP.main(args + ["--subset-dir", str(sd)]) == 2
