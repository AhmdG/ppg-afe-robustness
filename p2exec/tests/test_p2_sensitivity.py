"""p2_sensitivity on synthetic data only (synthetic world with N_target = 3, fake predictors)."""
import json, os

import test_p2_execute as TE
import test_p2_reporting as TR
import p2_sensitivity as PS

T = TE.T


def sargv(cmd, w, **over):
    a = TE.eargv(cmd if cmd != "run" else "dry-run", w)
    a[0] = cmd
    a = [x for x in a]
    a[a.index("--out-root") + 1] = w["sens_out"]
    if cmd == "run":
        a += ["--freeze-note", w["sens_note"]]
    for k, v in over.items():
        a += [k, v]
    return a


def test_sensitivity_dry_run_partial_continue_compare(tmp_path, monkeypatch):
    w, asm, an = TR.chain(tmp_path, monkeypatch)
    monkeypatch.setitem(PS.EXPECTED, "assembled_manifest_sha256", T.sha(os.path.join(asm, "run_manifest.json")))
    monkeypatch.setitem(PS.EXPECTED, "analysis_manifest_sha256", T.sha(os.path.join(an, "run_manifest.json")))
    w["sens_out"] = os.path.join(str(tmp_path), "runs_p2_sensitivity"); os.makedirs(w["sens_out"])
    note = os.path.join(str(tmp_path), "P2_SENSITIVITY_FREEZE.md")
    open(note, "x").write("sensitivity freeze " + T.sha(os.path.join(os.path.dirname(PS.__file__), "p2_sensitivity.py")) + "\n")
    w["sens_note"] = note
    cohort = open(os.path.join(w["cohort"], "selected_cohort.txt")).read().split()
    cpaths = {os.path.realpath(os.path.join(w["recordings_dir"], s + ".mat")) for s in cohort}
    # dry run: nothing opened; every Sk produces its expected rows
    spy = T.Spy(monkeypatch)
    rc = PS.main(sargv("dry-run", w), predictor_factory=TE.fake_factory)
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo(); TE._repatch(w, monkeypatch)
    monkeypatch.setitem(PS.EXPECTED, "assembled_manifest_sha256", T.sha(os.path.join(asm, "run_manifest.json")))
    monkeypatch.setitem(PS.EXPECTED, "analysis_manifest_sha256", T.sha(os.path.join(an, "run_manifest.json")))
    assert rc == 0 and touched == set()
    d0 = sorted(d for d in os.listdir(w["sens_out"]) if d.startswith("p2_sens_dryrun_"))[-1]
    m0 = json.load(open(os.path.join(w["sens_out"], d0, "run_manifest.json")))
    assert m0["checks"]["synthetic_subject"]["rows"] == PS.EXPECTED_ROWS
    # partial run (1 subject), each recording opened once for all five Sk
    rc = PS.main(sargv("run", w, **{"--max-subjects": "1"}), predictor_factory=TE.fake_factory)
    assert rc == 3
    runs = lambda: sorted(os.path.join(w["sens_out"], d) for d in os.listdir(w["sens_out"]) if d.startswith("p2_sens_run_"))
    r1 = runs()[-1]
    m1 = json.load(open(os.path.join(r1, "run_manifest.json")))
    assert m1["recordings_opened"] == 1 and len(os.listdir(os.path.join(r1, "subjects"))) == 5
    # a run ignoring the chain is refused; continuing completes
    assert PS.main(sargv("run", w), predictor_factory=TE.fake_factory) == 2
    assert PS.main(sargv("run", w, **{"--continue-from": r1}), predictor_factory=TE.fake_factory) == 0
    r2 = [d for d in runs() if json.load(open(os.path.join(d, "run_manifest.json")))["outcome"] == "COMPLETE"][-1]
    # compare against the locked main run
    rc = PS.main(["compare", "--protocol", w["protocol"], "--p2plan-dir", T.P2PLAN, "--p2screen-dir", os.path.join(TE.I2, "p2screen"),
                  "--pkg-root", T.PKG, "--cohort-record", w["cohort"], "--completion-record", w["completion"], "--last-run", r2,
                  "--assembled", asm, "--analysis", an, "--out-root", w["sens_out"]])
    assert rc == 0
    cdir = sorted(os.path.join(w["sens_out"], d) for d in os.listdir(w["sens_out"]) if d.startswith("p2_sens_compare_"))[-1]
    cm = json.load(open(os.path.join(cdir, "run_manifest.json")))
    assert cm["clean_reproducibility_ok"] is True and set(cm["verdicts"]) == set(PS.SIDS_ALL)
    rep = json.load(open(os.path.join(cdir, "clean_reproducibility.json")))
    assert all(rep[s]["max_abs_diff_SBP"] == 0 and rep[s]["common_clean_windows"] > 0 for s in PS.SIDS_ALL)
    summ = json.load(open(os.path.join(cdir, "sensitivity_summary.json")))
    assert all(r["study_check"]["ok"] and r["study_check"]["same_checkpoints"] for r in summ["sensitivities"])
    assert os.path.isfile(os.path.join(cdir, "query_overlap.csv"))
    assert PS.main(["verify", "--p2screen-dir", os.path.join(TE.I2, "p2screen"), "--run-dir", cdir]) == 0
