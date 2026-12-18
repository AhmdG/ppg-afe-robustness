"""Tests for the P2 screening runner. Synthetic data only: every identifier, waveform, label and allocation list here is
invented in pytest's tmp_path. The real frozen protocol is read as a TEXT TEMPLATE only (its allocation hashes are
replaced by synthetic ones); no real recording, reserve list or screening order is touched."""
import builtins, hashlib, importlib.util, json, os, shutil, sys, types
import datetime as _dt

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
P2SCREEN = os.path.dirname(HERE)
I2 = os.path.dirname(P2SCREEN)
P2PLAN = os.environ.get("P2SCREEN_P2PLAN", os.path.join(I2, "p2plan"))
PKG = os.environ.get("P2SCREEN_PKG", os.path.join(I2, "pulsedb_afe"))
REAL_PROTOCOL = os.environ.get("P2SCREEN_PROTOCOL", os.path.join(I2, "runs", "p2_freeze", "p2_protocol_FROZEN.yaml"))

sys.path.insert(0, P2SCREEN)
sys.path.insert(0, os.path.dirname(PKG))
import p2_screen as S          # noqa: E402
import p2_screen_synth as Y    # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load(os.path.join(P2PLAN, "p2_allocate.py"), "_t_p2_allocate")
CODE = S.Code(P2PLAN, PKG)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------ world fixtures
def exp1_record(path):
    fa = {rel: sha(os.path.join(PKG, rel)) for rel in ("data/subject_mat.py", "data/add_context.py", "processing/pipeline.py",
                                                       "processing/digital_filter.py", "processing/minmax.py")}
    with open(path, "x") as f:
        json.dump({"frozen_algorithm_files": fa, "protocol_sha256": "synthetic"}, f)
    return path


def make_world(tmp, specs=None):
    w = Y.build_world(os.path.join(tmp, "world"), REAL_PROTOCOL, A, batch1_specs=specs)
    w["exp1"] = exp1_record(os.path.join(tmp, "world", "PROTOCOL_FROZEN.json"))
    w["out"] = os.path.join(tmp, "runs_p2_screening")
    os.makedirs(w["out"])
    return w


def patch_expected(monkeypatch, w):
    monkeypatch.setitem(S.EXPECTED, "protocol_sha256", w["protocol_sha256"])
    monkeypatch.setitem(S.EXPECTED, "freeze_record_sha256", w["freeze_record_sha256"])
    for k, v in w["hashes"].items():
        monkeypatch.setitem(S.EXPECTED, k, v)


def argv(cmd, w, batch=1, **over):
    d = {"--batch": str(batch), "--protocol": w["protocol"], "--freeze-sha256": w["protocol_sha256"], "--freeze-record": w["freeze_record"],
         "--allocation-dir": w["allocation_dir"], "--exp1-frozen": w["exp1"], "--p2plan-dir": P2PLAN, "--pkg-root": PKG,
         "--recordings-dir": w["recordings_dir"], "--out-root": w["out"]}
    d.update(over)
    out = [cmd]
    for k, v in d.items():
        out += [k, v]
    return out


class Spy:
    """Records every path opened via builtins.open, h5py.File, h5py.is_hdf5."""

    def __init__(self, monkeypatch):
        import h5py
        self.paths = []
        real_open, real_file, real_is = builtins.open, h5py.File, h5py.is_hdf5
        spy = self

        def o(f, *a, **k):
            if isinstance(f, (str, os.PathLike)):
                spy.paths.append(os.path.realpath(str(f)))
            return real_open(f, *a, **k)

        class F(real_file):
            def __init__(self, name, *a, **k):
                if isinstance(name, (str, os.PathLike)):
                    spy.paths.append(os.path.realpath(str(name)))
                super().__init__(name, *a, **k)

        def i(name):
            spy.paths.append(os.path.realpath(str(name)))
            return real_is(name)

        monkeypatch.setattr(builtins, "open", o)
        monkeypatch.setattr(h5py, "File", F)
        monkeypatch.setattr(h5py, "is_hdf5", i)

    def under(self, d):
        d = os.path.realpath(d)
        return {p for p in self.paths if p.startswith(d + os.sep)}


def only_run_dir(out):
    ds = sorted(os.listdir(out))
    return [os.path.join(out, d) for d in ds]


def read_csv(p):
    import csv
    return list(csv.DictReader(open(p)))


@pytest.fixture(scope="module")
def clean_world(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("clean"))
    return make_world(tmp, specs={j: dict(n_windows=56) for j in range(50)})


# ------------------------------------------------------------------------------------------------ subject-level rules
def _one(tmp, **kw):
    path = os.path.join(str(tmp), "p900001.mat")
    Y.write_subject_h5(path, Y.make_subject("p900001", **kw))
    return S.screen_file(path, CODE, 52)


@pytest.mark.parametrize("kw,status,n", [
    (dict(n_windows=54), "ELIGIBLE", 52),
    (dict(n_windows=53), "INELIGIBLE_FEWER_THAN_MIN_WINDOWS", 51),
    (dict(n_windows=60, nan_signal=(30,)), "INELIGIBLE_FEWER_THAN_MIN_WINDOWS", 49),  # 57 with context; 26-29, 31-34 chain not finite
    (dict(n_windows=60, nan_label=(5, 6)), "ELIGIBLE", 56),          # finite-label mask only
    (dict(n_windows=60, corrupt_ppgf=(40,)), "ELIGIBLE", 57),        # RMSE > 1e-3
    (dict(n_windows=60, gaps_before=(20, 40)), "ELIGIBLE", 54),      # three chains: 18 + 18 + 18
])
def test_window_eligibility_matches_the_package_contract(tmp_path, kw, status, n):
    r = _one(tmp_path, **kw)
    assert r["status"] == status and r["n_eligible_windows"] == n


def test_includeflag_is_audit_only(tmp_path):
    r = _one(tmp_path, n_windows=60, include_flag=[0.0] * 60)
    assert r["status"] == "ELIGIBLE" and r["n_eligible_windows"] == 58 and r["n_include_flag"] == 0 and r["n_eligible_with_include_flag"] == 0


def test_d12_case_rule(tmp_path):
    for k, (cids, want) in enumerate([(["c102"] * 30 + ["c103"] * 30, "EXCLUDE_MULTIPLE_CASES"),
                                      (["c1"] * 59 + [""], "UNRESOLVED_CASE_IDENTITY"),
                                      (["c1"] * 59 + ["case7"], "UNRESOLVED_CASE_IDENTITY")]):
        d = tmp_path / str(k)
        d.mkdir()
        r = _one(d, n_windows=60, case_ids=cids)
        assert r["status"] == want and "n_eligible_windows" not in r      # no window counting / pooling for these
    d = tmp_path / "nocase"
    d.mkdir()
    assert _one(d, n_windows=60, drop_fields=("CaseID",))["status"] == "UNRESOLVED_CASE_IDENTITY"


def test_identity_rules(tmp_path):
    for k, (sid, want) in enumerate([("p999999", "UNRESOLVED_IDENTITY_MISMATCH"), ("p900001_1", "ELIGIBLE"), ("P900001", "ELIGIBLE")]):
        d = tmp_path / str(k)
        d.mkdir()
        r = _one(d, n_windows=60, subjectid=sid)
        assert r["status"] == want and r["subjectid_in_file"] == sid


def test_format_and_file_problems_are_unresolved_states(tmp_path):
    (tmp_path / "a").mkdir()
    assert _one(tmp_path / "a", n_windows=60, drop_fields=("SegDBP",))["status"] == "UNRESOLVED_FORMAT"
    assert S.screen_file(str(tmp_path / "p900002.mat"), CODE, 52)["status"] == "UNRESOLVED_FILE_MISSING"
    g = tmp_path / "p900003.mat"
    g.write_bytes(b"garbage")
    r = S.screen_file(str(g), CODE, 52)
    assert r["status"] == "UNRESOLVED_FILE_UNREADABLE" and r["file_sha256"] == hashlib.sha256(b"garbage").hexdigest()
    for st in ("UNRESOLVED_FORMAT", "UNRESOLVED_FILE_MISSING", "UNRESOLVED_FILE_UNREADABLE", "UNRESOLVED_IDENTITY_MISMATCH",
               "UNRESOLVED_CASE_IDENTITY", "UNRESOLVED_TECHNICAL"):
        assert st in CODE.p2_rules.UNRESOLVED_STATES and S.eligibility_state(st, CODE.p2_rules) == "UNRESOLVED"
    assert S.eligibility_state("EXCLUDE_MULTIPLE_CASES", CODE.p2_rules) == "INELIGIBLE"


def test_field_guard_refuses_unlisted_fields():
    class M:
        n, fields = 1, {"ABP_Raw", "T"}
        def get(self, i, f): return np.zeros(3)
    g = S.FieldGuard(M())
    g.get(0, "T")
    with pytest.raises(PermissionError):
        g.get(0, "ABP_Raw")


def test_code_pins_refuse_modified_guard(tmp_path):
    d = tmp_path / "p2plan"
    shutil.copytree(P2PLAN, d)
    with open(d / "p2_guard.py", "a") as f:
        f.write("\n# tampered\n")
    with pytest.raises(S.Refused):
        S.Code(str(d), PKG)


# ------------------------------------------------------------------------------------------------ end to end
def test_dry_run_reads_no_recording(clean_world, monkeypatch):
    w = clean_world
    patch_expected(monkeypatch, w)
    spy = Spy(monkeypatch)
    rc = S.main(argv("dry-run", w))
    monkeypatch.undo()
    assert rc == 0
    assert spy.under(w["recordings_dir"]) == set()
    run = [d for d in only_run_dir(w["out"]) if "_dryrun_" in d][-1]
    m = json.load(open(os.path.join(run, "run_manifest.json")))
    assert m["outcome"] == "DRY_RUN_OK" and m["recordings_opened"] == 0 and m["counts"]["gate_paths_issued"] == 50
    rows = read_csv(os.path.join(run, "subject_plan.csv"))
    assert len(rows) == 50 and all(r["status"] == "NOT_ASSESSED" and r["file_present"] == "True" for r in rows)
    assert [r["subject_id"] for r in rows] == w["batches"][0]
    assert S.verify(run) == 0


def test_screen_batch1_end_to_end(clean_world, monkeypatch):
    w = clean_world
    patch_expected(monkeypatch, w)
    spy = Spy(monkeypatch)
    rc = S.main(argv("screen", w))
    monkeypatch.undo()
    assert rc == 0
    batch1 = {os.path.realpath(os.path.join(w["recordings_dir"], s + ".mat")) for s in w["batches"][0]}
    touched = spy.under(w["recordings_dir"])
    assert touched == batch1                                         # never a reserve, pilot or later-batch file
    run = [d for d in only_run_dir(w["out"]) if "_screen_" in d][-1]
    m = json.load(open(os.path.join(run, "run_manifest.json")))
    assert m["outcome"] == "COMPLETED_BATCH" and m["exit_code"] == 0 and m["recordings_opened"] == 50
    rows = read_csv(os.path.join(run, "subject_status.csv"))
    assert [r["subject_id"] for r in rows] == w["batches"][0]        # one status per subject, in screening order
    assert all(r["status"] == "ELIGIBLE" and r["n_eligible_windows"] == "54" and r["allocation_state"] == "SELECTED" for r in rows)
    assert [int(r["screening_position"]) for r in rows] == list(range(1, 51))
    assert all(r["file_sha256"] == sha(os.path.join(w["recordings_dir"], r["subject_id"] + ".mat")) for r in rows)
    # label values never leave the recording
    for n in os.listdir(run):
        txt = open(os.path.join(run, n), encoding="utf-8").read()
        assert "987.654" not in txt and "876.543" not in txt
    # manifest, checksums, audit chain
    assert set(os.listdir(run)) == {"audit_log.jsonl", "subject_status.csv", "run_manifest.json", "SHA256SUMS.txt"}
    assert S.verify(run) == 0
    lines = [json.loads(l) for l in open(os.path.join(run, "audit_log.jsonl"))]
    assert all(set(l) == set(S.AUDIT_FIELDS) for l in lines) and all(l["protocol_sha256"] == w["protocol_sha256"] for l in lines)
    assert sum(l["action"] == "SCREENED" for l in lines) == 50
    assert m["checks"]["self_check"] and all(v["ok"] for v in m["checks"]["self_check"].values())


def test_second_screen_of_the_same_batch_is_refused(clean_world, monkeypatch):
    w = clean_world
    if not any("_screen_" in d for d in os.listdir(w["out"])):
        pytest.skip("depends on test_screen_batch1_end_to_end")
    patch_expected(monkeypatch, w)
    spy = Spy(monkeypatch)
    rc = S.main(argv("screen", w))
    monkeypatch.undo()
    assert rc == 2 and spy.under(w["recordings_dir"]) == set()
    m = json.load(open(os.path.join(sorted(d for d in only_run_dir(w["out"]) if "_screen_" in d)[-1], "run_manifest.json")))
    assert m["outcome"] == "REFUSED_PREFLIGHT" and "already screened" in m["stop_detail"] and m["recordings_opened"] == 0


def test_mixed_batch_two_unresolved_completes(tmp_path, monkeypatch):
    specs = {j: dict(n_windows=56) for j in range(50)}
    specs[3] = dict(n_windows=56, case_ids=["c1"] * 28 + ["c2"] * 28)        # excluded, exempt from the limit
    specs[4] = dict(n_windows=56, case_ids=["c7"] * 28 + ["c8"] * 28)
    specs[5] = dict(n_windows=56, case_ids=["c9"] * 28 + ["c10"] * 28)
    specs[10] = dict(n_windows=40)                                          # 38 eligible windows -> ineligible
    specs[20] = dict(missing=True)                                          # unresolved 1
    specs[30] = dict(n_windows=56, subjectid="p000001")                     # unresolved 2
    w = make_world(str(tmp_path), specs)
    patch_expected(monkeypatch, w)
    rc = S.main(argv("screen", w))
    assert rc == 0
    run = only_run_dir(w["out"])[-1]
    rows = read_csv(os.path.join(run, "subject_status.csv"))
    st = [r["status"] for r in rows]
    assert st.count("EXCLUDE_MULTIPLE_CASES") == 3 and st[10] == "INELIGIBLE_FEWER_THAN_MIN_WINDOWS"
    assert st[20] == "UNRESOLVED_FILE_MISSING" and st[30] == "UNRESOLVED_IDENTITY_MISMATCH" and st.count("ELIGIBLE") == 44
    assert rows[3]["allocation_state"] == "EXCLUDED" and rows[20]["allocation_state"] == "SCREENING_POOL"
    m = json.load(open(os.path.join(run, "run_manifest.json")))
    assert m["outcome"] == "COMPLETED_BATCH" and m["recordings_opened"] == 49 and m["counts"]["n_selected"] == 44


def test_third_unresolved_stops_the_batch_immediately(tmp_path, monkeypatch):
    specs = {j: dict(n_windows=56) for j in range(50)}
    specs[4] = dict(missing=True)
    specs[8] = dict(garbage=True)
    specs[19] = dict(n_windows=56, case_ids=["c1"] * 55 + ["x"])
    w = make_world(str(tmp_path), specs)
    patch_expected(monkeypatch, w)
    spy = Spy(monkeypatch)
    rc = S.main(argv("screen", w))
    monkeypatch.undo()
    assert rc == 11
    run = only_run_dir(w["out"])[-1]
    rows = read_csv(os.path.join(run, "subject_status.csv"))
    assert len(rows) == 50 and all(r["status"] == "NOT_ASSESSED" for r in rows[20:])
    assert rows[19]["status"] == "UNRESOLVED_CASE_IDENTITY"
    later = {os.path.realpath(os.path.join(w["recordings_dir"], s + ".mat")) for s in w["batches"][0][20:]}
    assert not (spy.under(w["recordings_dir"]) & later)                    # nothing after the stop was opened
    m = json.load(open(os.path.join(run, "run_manifest.json")))
    assert m["outcome"] == "STOP_UNRESOLVED_LIMIT" and "3 of 50" in m["stop_detail"] and m["recordings_opened"] == 19
    assert S.verify(run) == 0


def test_n_target_and_unreachable_stops(tmp_path, monkeypatch):
    w = make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(50)})
    order, reserve = w["screening"], w["reserve"]
    gate = CODE.p2_guard.RecordingGate(w["protocol"], w["protocol_sha256"], reserve, w["pilots"], order, w["batches"][0], w["recordings_dir"])
    rules = dict(S.FROZEN_RULES, N_target=5)
    log = S.AuditLog(str(tmp_path / "log.jsonl"), "x", "y")
    rows, outcome, detail, n = S.screen_batch(gate, w["batches"][0], 1, 1, CODE, rules, log, positions_after_batch=830)
    assert outcome == "STOP_N_TARGET_REACHED" and n == 5 and sum(r["allocation_state"] == "SELECTED" for r in rows) == 5
    assert all(r["status"] == "NOT_ASSESSED" for r in rows[5:])
    gate2 = CODE.p2_guard.RecordingGate(w["protocol"], w["protocol_sha256"], reserve, w["pilots"], order, w["batches"][0][:3], w["recordings_dir"])
    rules = dict(S.FROZEN_RULES, N_target=10)
    rows, outcome, detail, n = S.screen_batch(gate2, w["batches"][0][:3], 1, 1, CODE, rules, log, positions_after_batch=2)
    assert outcome == "STOP_TARGET_UNREACHABLE"
    log.close()
    with pytest.raises(CODE.p2_guard.AuthorizationError):
        S.screen_batch(gate2, [reserve[0]], 1, 1, CODE, rules, S.AuditLog(str(tmp_path / "l2.jsonl"), "x", "y"))


# ------------------------------------------------------------------------------------------------ refusals (nothing opened)
@pytest.fixture
def refusal_world(tmp_path):
    return make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(3)})


def _refused(w, monkeypatch, args, patch=True):
    if patch:
        patch_expected(monkeypatch, w)
    spy = Spy(monkeypatch)
    rc = S.main(args)
    monkeypatch.undo()
    assert rc == 2 and spy.under(w["recordings_dir"]) == set()
    runs = only_run_dir(w["out"])
    if runs:
        m = json.load(open(os.path.join(runs[-1], "run_manifest.json")))
        assert m["outcome"] == "REFUSED_PREFLIGHT" and m["recordings_opened"] == 0 and S.verify(runs[-1]) == 0
        return m


def test_refuses_without_the_frozen_hash(refusal_world, monkeypatch):
    m = _refused(refusal_world, monkeypatch, argv("screen", refusal_world), patch=False)       # real 964f... expected
    assert "protocol SHA-256" in m["stop_detail"]


def test_refuses_unfrozen_protocol(refusal_world, monkeypatch, tmp_path):
    w = refusal_world
    txt = open(w["protocol"]).read().replace("status: FROZEN", "status: FREEZE_CANDIDATE_NOT_FROZEN")
    p = tmp_path / "draft.yaml"
    p.write_text(txt)
    h = sha(str(p))
    monkeypatch.setitem(S.EXPECTED, "protocol_sha256", h)
    patch_expected_but = dict(w, protocol_sha256=h)
    for k, v in w["hashes"].items():
        monkeypatch.setitem(S.EXPECTED, k, v)
    monkeypatch.setitem(S.EXPECTED, "freeze_record_sha256", w["freeze_record_sha256"])
    m = _refused(w, monkeypatch, argv("screen", patch_expected_but, **{"--protocol": str(p), "--freeze-sha256": h}), patch=False)
    assert "not FROZEN" in m["stop_detail"]


def test_refuses_tampered_screening_order(refusal_world, monkeypatch):
    w = refusal_world
    p = os.path.join(w["allocation_dir"], "screening_order.txt")
    ids = open(p).read().split()
    ids[0], ids[1] = ids[1], ids[0]
    os.remove(p)
    open(p, "x").write("\n".join(ids) + "\n")
    m = _refused(w, monkeypatch, argv("screen", w))
    assert "screening_order.txt" in m["stop_detail"]


def test_refuses_phase1_folder_name(refusal_world, monkeypatch, tmp_path):
    w = refusal_world
    bad = tmp_path / "PulseDB_Vital_selected"
    bad.mkdir()
    m = _refused(w, monkeypatch, argv("screen", w, **{"--recordings-dir": str(bad)}))
    assert "PulseDB_Vital_phase2_candidates_1385" in m["stop_detail"]


def test_refuses_foreign_identity_in_folder(refusal_world, monkeypatch):
    w = refusal_world
    open(os.path.join(w["recordings_dir"], "p123456.mat"), "xb").write(b"x")
    m = _refused(w, monkeypatch, argv("screen", w))
    assert "outside the frozen candidate pool" in m["stop_detail"]


def test_refuses_other_numpy(refusal_world, monkeypatch):
    patch_expected(monkeypatch, refusal_world)
    monkeypatch.setattr(np, "__version__", "1.26.4")
    m = _refused(refusal_world, monkeypatch, argv("screen", refusal_world), patch=False)
    assert "numpy" in m["stop_detail"]


def test_refuses_exp1_record_mismatch(refusal_world, monkeypatch):
    w = refusal_world
    d = json.load(open(w["exp1"]))
    d["frozen_algorithm_files"]["data/add_context.py"] = "0" * 64
    os.remove(w["exp1"])
    json.dump(d, open(w["exp1"], "x"))
    m = _refused(w, monkeypatch, argv("screen", w))
    assert "Exp1" in m["stop_detail"]


def test_refuses_batches_other_than_1_without_creating_anything(refusal_world, monkeypatch):
    patch_expected(monkeypatch, refusal_world)
    assert S.main(argv("screen", refusal_world, batch=2)) == 2
    assert os.listdir(refusal_world["out"]) == []


def test_never_overwrites_a_run_folder(refusal_world, monkeypatch):
    w = refusal_world
    patch_expected(monkeypatch, w)
    fixed = _dt.datetime(2026, 11, 19, 12, 0, 0, tzinfo=_dt.timezone.utc)

    class FDT(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed
    monkeypatch.setattr(S, "dt", types.SimpleNamespace(datetime=FDT, timezone=_dt.timezone))
    monkeypatch.setattr(S.secrets, "token_hex", lambda n: "deadbeef")
    assert S.main(argv("dry-run", w)) == 0
    run = only_run_dir(w["out"])[0]
    before = {n: sha(os.path.join(run, n)) for n in os.listdir(run)}
    with pytest.raises(FileExistsError):
        S.main(argv("dry-run", w))
    assert {n: sha(os.path.join(run, n)) for n in os.listdir(run)} == before


def test_verify_detects_tampering(refusal_world, monkeypatch):
    w = refusal_world
    patch_expected(monkeypatch, w)
    assert S.main(argv("dry-run", w)) == 0
    run = only_run_dir(w["out"])[-1]
    p = os.path.join(run, "audit_log.jsonl")
    lines = open(p).read().splitlines()
    lines[1] = lines[1].replace('"ok"', '"OK"')
    os.chmod(p, 0o644)
    os.remove(p)
    open(p, "x").write("\n".join(lines) + "\n")
    assert S.verify(run) == 2
    assert S.verify_audit_chain(p)[0] is False


def test_atime_check_confirms_only_batch_files_were_read(tmp_path, monkeypatch, capsys):
    specs = {j: dict(n_windows=56) for j in range(50)}
    specs[7] = dict(missing=True)
    w = make_world(str(tmp_path), specs)
    old = 1700000000.0                                                     # 2023: every file "not read since"
    for n in os.listdir(w["recordings_dir"]):
        p = os.path.join(w["recordings_dir"], n)
        os.utime(p, (old, os.stat(p).st_mtime))
    patch_expected(monkeypatch, w)
    assert S.main(argv("screen", w)) == 0
    run = only_run_dir(w["out"])[-1]
    capsys.readouterr()
    rc = S.atime_check(run, w["recordings_dir"])
    out = json.loads(capsys.readouterr().out.split("ATIME")[0])
    if out["files_with_access_time_since_run_start"] == 0:
        pytest.skip("filesystem does not update access times (noatime)")
    assert rc == 0 and out["files_read_by_this_run_per_status_csv"] == 49 and out["of_which_NOT_read_by_this_run"] == 0
    with open(os.path.join(w["recordings_dir"], w["reserve"][0] + ".mat"), "rb") as f:   # simulate a stray read
        f.read()
    assert S.atime_check(run, w["recordings_dir"]) == 2
